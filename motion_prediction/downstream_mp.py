#!/usr/bin/env python3
"""
Evaluate 3D motion forecasting with MPJPE (MotionBERT Protocol #1).

Methods (eval only):
  mb_repeat_out — repeat-pad last visible 2D to full clip, oracle lift, repeat last 3D pose
  mb_repeat_in  — repeat-pad last visible 2D to full clip, oracle lift at every frame
  gt_repeat          — repeat last visible GT 3D frame (frame t_past-1) for all future frames
  foresight      — DSTFormer+Foresight on partial 2D, lift predicted embeddings
  gt_simple      — siMLPe on GT 3D history
  oracle_simple  — siMLPe on oracle lift of past-only 2D (first t_past frames, separate pass)

MPJPE is reported vs ground-truth 3D and vs oracle 3D (full-sequence DSTFormer lift).

Eval protocol: t_past = input_size - max(horizons); observe_ratio=1.0; last max_horizon
2D frames repeat-padded; foresight uses last foresight_args.seq_len frames with same tail pad.

Run from repo root, e.g.:
  python motion_prediction/downstream_mp.py -cp motion_prediction/mp_eval_h36m_l243.yaml
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import glob
import os
import pickle
import sys
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "MotionBERT" / "lib" / "model"))

from dataset import get_foresight_validation_set
from motion_prediction.simlpe_utils import SimlPe17, get_dct_matrix
from motion_prediction.motionbert_mpjpe import H36MMotionBERTEval, try_load_motionbert_eval
from model.DSTFormer import DSTformer, DSTformerForesight
from model.oracle_embedding_3d_head import load_oracle_embedding_3d_head
from tools.training_utils import (
    _autocast_ctx,
    _resolve_amp_settings,
    remove_backbone_prefix,
    remove_module_prefix,
)
from loss import mpjpe as mpjpe_numpy  # MotionBERT Protocol #1


def read_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_config_overwrites(cfg: dict, overwrites: list[str]) -> None:
    if not overwrites:
        return
    for overwrite_arg in overwrites:
        key, value = overwrite_arg.split("=", 1)
        if "," in value:
            parts = [v.strip() for v in value.split(",")]
            casted = []
            for v in parts:
                if v.lower() == "true":
                    casted.append(True)
                elif v.lower() == "false":
                    casted.append(False)
                elif "." in v:
                    casted.append(float(v))
                elif v.isdigit():
                    casted.append(int(v))
                else:
                    casted.append(v)
            value = casted
        elif value.lower() == "false":
            value = False
        elif value.lower() == "true":
            value = True
        elif value.lower() == "null" or value.lower() == "none":
            value = None
        elif "." in value and value.replace(".", "", 1).isdigit():
            value = float(value)
        elif value.isdigit():
            value = int(value)

        if "/" in key:
            parts = key.split("/")
            cur = cfg
            for p in parts[:-1]:
                cur = cur[p]
            cur[parts[-1]] = value
        else:
            cfg[key] = value


def load_oracle_backbone_state_dict_flat(ckpt_path: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_pos" in ckpt:
        return remove_module_prefix(ckpt["model_pos"])
    if "model" in ckpt:
        return remove_backbone_prefix(remove_module_prefix(ckpt["model"]))
    raise KeyError(f"Expected model_pos or model in {ckpt_path}")


def load_lift_head_from_ckpt(ckpt_path: str, dim_rep: int) -> nn.Module:
    sd = load_oracle_backbone_state_dict_flat(ckpt_path)
    head = load_oracle_embedding_3d_head(sd, dim_rep)
    if head is None:
        raise ValueError(f"No head.weight/head.bias in {ckpt_path}")
    return head


def load_foresight_module(foresight: nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = remove_module_prefix(ckpt["model"])
    foresight.load_state_dict(state_dict, strict=True)


def read_gt3d_from_pkl(file_path: str) -> np.ndarray:
    with open(file_path, "rb") as f:
        motion = pickle.load(f)
    return np.asarray(motion["data_label"], dtype=np.float32)  # (T, 17, 3)


@torch.no_grad()
def simlpe_rollout(
    model: SimlPe17,
    history_3d: np.ndarray,
    t_past: int,
    t_in: int,
    max_horizon: int,
    step: int,
    device: torch.device,
    deriv_input: bool = True,
    deriv_output: bool = True,
) -> np.ndarray:
    start = t_past - t_in
    assert start >= 0, f"t_past={t_past} must be >= t_in={t_in}"
    inp = history_3d[start:t_past].reshape(1, t_in, -1)
    motion = torch.from_numpy(inp).float().to(device)
    dct_m, idct_m = get_dct_matrix(t_in)
    dct_t = torch.tensor(dct_m, dtype=torch.float32, device=device).unsqueeze(0)
    idct_t = torch.tensor(idct_m, dtype=torch.float32, device=device).unsqueeze(0)

    outputs: list[torch.Tensor] = []
    remaining = max_horizon
    while remaining > 0:
        cur_step = min(step, remaining)
        if deriv_input:
            x = torch.matmul(dct_t, motion)
        else:
            x = motion
        out = model(x)
        out = torch.matmul(idct_t, out)[:, :cur_step, :]
        if deriv_output:
            out = out + motion[:, -1:, :].expand(-1, cur_step, -1)
        outputs.append(out)
        motion = torch.cat([motion[:, cur_step:], out], dim=1)
        remaining -= cur_step

    pred = torch.cat(outputs, dim=1)[:, :max_horizon, :]
    j = history_3d.shape[1]
    return pred.reshape(max_horizon, j, 3).cpu().numpy()


def stitch_simlpe_sequence(base_3d: np.ndarray, pred_future: np.ndarray, t_past: int) -> np.ndarray:
    out = base_3d.copy()
    n = min(len(pred_future), len(out) - t_past)
    if n > 0:
        out[t_past : t_past + n] = pred_future[:n]
    return out


def stitch_simlpe_full(
    past_3d: np.ndarray,
    pred_future: np.ndarray,
    t_past: int,
    total_len: int,
) -> np.ndarray:
    """Past oracle/GT 3D (length t_past) + predicted future -> full-length clip."""
    j = past_3d.shape[1]
    out = np.zeros((total_len, j, 3), dtype=np.float32)
    n_past = min(t_past, past_3d.shape[0], total_len)
    out[:n_past] = past_3d[:n_past]
    n = min(len(pred_future), max(0, total_len - t_past))
    if n > 0:
        out[t_past : t_past + n] = pred_future[:n]
    return out


def ctvm_prefix(data_ctvm: np.ndarray, n_frames: int) -> np.ndarray:
    """(C, T, V, M): keep only the first n_frames along time."""
    return np.asarray(data_ctvm[:, :n_frames, :, :], copy=True)


def simlpe_input_slice(seq_tj3: np.ndarray, t_past: int, t_in: int) -> np.ndarray:
    start = t_past - t_in
    assert start >= 0
    return seq_tj3[start:t_past].reshape(t_in, -1).astype(np.float32)


def simlpe_target_slice(seq_tj3: np.ndarray, t_past: int, t_out: int) -> np.ndarray:
    return seq_tj3[t_past : t_past + t_out].reshape(t_out, -1).astype(np.float32)


@torch.no_grad()
def lift_oracle_xyz_batch(
    oracle: DSTformer,
    head: nn.Module,
    data_ctvm: torch.Tensor,
    device: torch.device,
    amp_settings: dict,
) -> np.ndarray:
    """data_ctvm (B, C, T, V, M) -> (B*M, T, J, 3) lifted 3D."""
    repr_t = dstformer_repr(oracle, data_ctvm, replace_mask=None, device=device, amp_settings=amp_settings)
    return lift_to_3d(head, repr_t)


def apply_repeat_tail_ctvm(data_ctvm: np.ndarray, n_past: int) -> np.ndarray:
    """(C, T, V, M): keep frames [0, n_past), repeat frame n_past-1 on the tail."""
    out = np.array(data_ctvm, copy=True)
    t = out.shape[1]
    if n_past < t:
        out[:, n_past:, :, :] = out[:, n_past - 1 : n_past, :, :]
    return out


def build_foresight_window(
    data_ctvm: np.ndarray, fs_seq_len: int, max_horizon: int
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """
    Last fs_seq_len frames of the clip; past length fs_seq_len - max_horizon;
    tail (last max_horizon frames) repeat-padded with the last observed frame.
    Returns window (C, fs_seq_len, V, M), replace_mask (fs_seq_len,), win_start, t_past.
    """
    t_full = data_ctvm.shape[1]
    assert fs_seq_len <= t_full
    assert fs_seq_len >= max_horizon + 10, (
        f"foresight seq_len={fs_seq_len} must be >= max_horizon+10 ({max_horizon + 10})"
    )
    win_start = t_full - fs_seq_len
    win = np.array(data_ctvm[:, win_start:, :, :], copy=True)
    t_past = fs_seq_len - max_horizon
    win = apply_repeat_tail_ctvm(win, t_past)
    replace_mask = np.zeros((fs_seq_len,), dtype=bool)
    replace_mask[t_past:] = True
    return win, replace_mask, win_start, t_past


def eval_t_past(cfg: dict) -> int:
    """Past length: horizons anchored at the last clip frame."""
    return int(cfg["input_size"]) - max(cfg["horizons"])


def scatter_window_to_full(
    full_t: int, win_start: int, window_xyz: np.ndarray, full_buf: np.ndarray, vi: int
) -> None:
    """Write (T_win, J, 3) lifted poses into full_buf[vi, win_start:win_start+T_win]."""
    n = min(window_xyz.shape[0], full_t - win_start)
    full_buf[vi, win_start : win_start + n] = window_xyz[:n]


def ctvm_to_input_2d(data_ctvm: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(data_ctvm[:2, :, :, 0].transpose(1, 2, 0))


def save_clip_npz(path: Path, **arrays) -> None:
    out = {}
    for k, v in arrays.items():
        if v is None:
            continue
        if k in ("clip_idx", "t_past", "t_in"):
            out[k] = np.int32(v)
        elif k == "source_path":
            out[k] = np.array(str(v))
        else:
            out[k] = v
    np.savez(path, **out)


@torch.no_grad()
def dstformer_repr(
    backbone: DSTformer,
    data_ctvm: torch.Tensor,
    replace_mask: torch.Tensor | None,
    device: torch.device,
    amp_settings: dict,
) -> torch.Tensor:
    """data_ctvm: (B, C, T, V, M) -> (B*M, T, J, D)"""
    data = einops.rearrange(data_ctvm.float(), "B C T V M -> (B M) T V C")
    with _autocast_ctx(amp_settings):
        y, _ = backbone(
            data.to(device),
            return_intermediates=True,
            interm_layers_config={},
            replace_mask=replace_mask,
        )
    return y


@torch.no_grad()
def foresight_repr_from_data(
    foresight: DSTformerForesight,
    data: torch.Tensor,
    replace_mask: torch.Tensor,
    device: torch.device,
    amp_settings: dict,
) -> torch.Tensor:
    """Foresight forward; jt/js/... are unused by DSTformerForesight."""
    dummy = torch.zeros(1, device=device)
    with _autocast_ctx(amp_settings):
        out = foresight(
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            data.float().to(device),
            replace_mask.to(device).bool(),
            is_training=False,
        )
    return out[0]


def lift_to_3d(head: nn.Module, repr_tjd: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        xyz = head(repr_tjd.float()).cpu().numpy()
    return xyz


def frame_index(t_past: int, horizon: int) -> int:
    """0-indexed target frame for `horizon` steps after last observed frame."""
    return t_past - 1 + horizon


def mpjpe_pose_mm(
    pred_j3: np.ndarray,
    ref_j3: np.ndarray,
    clip_idx: int,
    frame: int,
    ref: str,
    mb_eval: H36MMotionBERTEval | None,
    *,
    data_label_gt_ref: bool = False,
    pred_absolute: bool = False,
) -> float:
    """Single-frame MPJPE in mm (MotionBERT protocol when mb_eval is set).

    ``pred_absolute`` must be True when ``pred_j3`` comes from a source trained/
    evaluated on the raw H36M ``data_label`` (``joint3d_image``) field — i.e. a
    real, non-zero root position — rather than a rootrel-trained model's output
    (oracle lift, mb_repeat_out, foresight, oracle-lift-based siMLPe). Currently that's
    ``gt_simple``'s siMLPe predictions. Forcing such a pose's normalized root to
    zero before denormalizing (the default MotionBERT protocol step, valid for
    rootrel-trained model outputs) introduces a spurious constant offset instead
    of the real root-relative pose. Same reasoning applies to the GT reference
    when ``data_label_gt_ref`` is set (that reference is also raw ``data_label``).
    """
    if mb_eval is not None:
        ref_key = "gt_3d" if ref == "gt" else "oracle_3d"
        return mb_eval.mpjpe_pose_mm(
            pred_j3,
            clip_idx,
            frame,
            ref_key=ref_key,
            ref_j3=ref_j3 if (ref == "oracle" or data_label_gt_ref) else None,
            pred_zero_root=False if pred_absolute else None,
            ref_zero_root=False if data_label_gt_ref else None,
        )
    pred = pred_j3 - pred_j3[0:1]
    ref_rr = ref_j3 - ref_j3[0:1]
    return float(mpjpe_numpy(pred[None], ref_rr[None])[0])


def mpjpe_frame_mm(
    pred_full: np.ndarray,
    ref_full: np.ndarray,
    clip_idx: int,
    frame: int,
    ref: str,
    mb_eval: H36MMotionBERTEval | None,
    *,
    pred_absolute: bool = False,
) -> float:
    """Single-frame MPJPE from full sequences (uses poses at ``frame`` only)."""
    return mpjpe_pose_mm(
        pred_full[frame], ref_full[frame], clip_idx, frame, ref, mb_eval, pred_absolute=pred_absolute
    )


def mpjpe_clip_mean_mm(
    pred_full: np.ndarray,
    ref_full: np.ndarray,
    clip_idx: int,
    ref: str,
    mb_eval: H36MMotionBERTEval | None,
) -> float:
    if mb_eval is not None:
        return mb_eval.mpjpe_mean_mm(
            pred_full,
            clip_idx,
            ref=ref,
            ref_norm=ref_full if ref == "oracle" else None,
        )
    pred = pred_full - pred_full[:, 0:1, :]
    gt = ref_full - ref_full[:, 0:1, :]
    return float(mpjpe_numpy(pred, gt).mean())


def accumulate_mpjpe(
    stats: dict,
    method: str,
    ref: str,
    horizon: int,
    t_past: int,
    pred_j3: np.ndarray,
    ref_j3: np.ndarray,
    clip_idx: int,
    mb_eval: H36MMotionBERTEval | None,
) -> None:
    fi = frame_index(t_past, horizon)
    # gt_simple is trained/evaluated on the raw data_label (joint3d_image) field,
    # which carries a real absolute root position rather than the rootrel-trained
    # (root forced to 0 in normalized space) convention used by oracle-derived
    # methods. See mpjpe_pose_mm docstring.
    pred_absolute = method in ("gt_simple", "gt_repeat")
    data_label_gt_ref = method in ("gt_simple", "gt_repeat") and ref == "gt"
    err = mpjpe_pose_mm(
        pred_j3,
        ref_j3,
        clip_idx,
        fi,
        ref,
        mb_eval,
        data_label_gt_ref=data_label_gt_ref,
        pred_absolute=pred_absolute,
    )
    stats[method][ref][horizon]["sum"] += err
    stats[method][ref][horizon]["n"] += 1


def init_stats(methods: list[str], horizons: list[int]) -> dict:
    stats = {}
    for m in list(methods) + ["oracle_lift"]:
        stats[m] = {"gt": {h: {"sum": 0.0, "n": 0} for h in horizons}}
        if m != "oracle_lift":
            stats[m]["oracle"] = {h: {"sum": 0.0, "n": 0} for h in horizons}
    return stats


def print_results(
    stats: dict,
    horizons: list[int],
    fps: int,
    oracle_vs_gt_all: dict | None = None,
    *,
    mb_eval: H36MMotionBERTEval | None = None,
    log_path: Path | None = None,
    config_payload: dict | None = None,
) -> None:
    unit = "mm, MotionBERT Protocol #1" if mb_eval is not None else "norm units (root-rel; no motion3d pkl)"
    header = "method".ljust(16) + "ref".ljust(8) + "".join(
        f"{h}f/{int(1000*h/fps)}ms".rjust(14) for h in horizons
    )
    lines = [
        f"=== MPJPE ({unit}) ===",
        header,
        "-" * len(header),
    ]
    for method, refs in stats.items():
        for ref, by_h in refs.items():
            if by_h[horizons[0]]["n"] == 0:
                continue
            row = method.ljust(16) + ref.ljust(8)
            for h in horizons:
                d = by_h[h]
                val = d["sum"] / max(d["n"], 1)
                row += f"{val:12.2f}  "
            lines.append(row)
    if oracle_vs_gt_all and oracle_vs_gt_all.get("n", 0) > 0:
        val = oracle_vs_gt_all["sum"] / oracle_vs_gt_all["n"]
        lines.extend(["", f"Oracle lift vs GT (mean over all frames): {val:.2f} mm"])

    print()
    for line in lines:
        print(line)

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        payload_lines = []
        if config_payload is not None:
            payload_lines.extend(
                [
                    "# Motion prediction evaluation log",
                    f"timestamp: {datetime.now().isoformat(timespec='seconds')}",
                    "",
                    "## Config",
                    yaml.safe_dump(config_payload, sort_keys=False).rstrip(),
                    "",
                    "## Results",
                ]
            )
        payload_lines.extend(lines)
        with log_path.open("w", encoding="utf-8") as f:
            f.write("\n".join(payload_lines) + "\n")
        print(f"Saved evaluation log to {log_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="3D motion forecasting MPJPE evaluation")
    ap.add_argument("-cp", "--config_path", type=str, required=True)
    ap.add_argument("--oracle_backbone_ckpt", type=str, default=None)
    ap.add_argument(
        "--oracle_lift_ckpt",
        type=str,
        default=None,
        help="Checkpoint for oracle/mb_repeat 3D lift head (default: oracle_backbone_ckpt)",
    )
    ap.add_argument(
        "--foresight_lift_ckpt",
        type=str,
        default=None,
        help="Checkpoint for foresight 3D lift head (default: oracle_backbone_ckpt)",
    )
    ap.add_argument("--foresight_ckpt", type=str, default=None)
    ap.add_argument("--simlpe_gt_ckpt", type=str, default=None)
    ap.add_argument("--simlpe_oracle_ckpt", type=str, default=None)
    ap.add_argument("--save_dir", type=str, default=None, help="Save per-clip npz for visualization")
    ap.add_argument("--num_save", type=int, default=8, help="Max clips to save when --save_dir is set")
    ap.add_argument("--save_seed", type=int, default=0)
    ap.add_argument("-O", action="append", default=[])
    args = ap.parse_args()

    cfg = read_yaml(args.config_path)
    apply_config_overwrites(cfg, args.O)

    oracle_ckpt = args.oracle_backbone_ckpt or cfg.get("oracle_backbone_ckpt")
    oracle_lift_ckpt = (
        args.oracle_lift_ckpt
        or cfg.get("oracle_lift_ckpt")
        or oracle_ckpt
    )
    foresight_lift_ckpt = (
        args.foresight_lift_ckpt
        or cfg.get("foresight_lift_ckpt")
        or oracle_ckpt
    )
    foresight_ckpt = args.foresight_ckpt or cfg.get("foresight_ckpt")
    simlpe_gt_ckpt = args.simlpe_gt_ckpt or cfg.get("simlpe_gt_ckpt")
    simlpe_oracle_ckpt = args.simlpe_oracle_ckpt or cfg.get("simlpe_oracle_ckpt")

    horizons = list(cfg["horizons"])
    t_in = int(cfg["simlpe_t_in"])
    num_joints = int(cfg["num_joints"])
    input_size = int(cfg["input_size"])
    fps = int(cfg.get("fps", 50))
    max_horizon = max(horizons)
    t_past = eval_t_past(cfg)
    fs_seq_len = int(cfg["foresight_args"]["seq_len"])
    methods = list(
        cfg.get(
            "methods",
            ["mb_repeat_out", "mb_repeat_in", "gt_repeat", "foresight", "gt_simple", "oracle_simple"],
        )
    )

    print(
        f"Eval protocol: t_past={t_past} (input_size={input_size}, max_horizon={max_horizon}) | "
        f"foresight seq_len={fs_seq_len} | observe_ratio=1.0 | tail repeat-pad last {max_horizon} frames"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_settings = _resolve_amp_settings()
    encoder_args = cfg["encoder_args"]

    # Oracle backbone + separate 3D lift heads (oracle vs foresight)
    dim_rep = int(encoder_args["dim_rep"])
    oracle_sd = load_oracle_backbone_state_dict_flat(oracle_ckpt)
    oracle = DSTformer(**encoder_args).to(device)
    oracle.load_state_dict(oracle_sd, strict=False)
    oracle.eval()
    oracle_lift_head = load_lift_head_from_ckpt(oracle_lift_ckpt, dim_rep).to(device).eval()
    foresight_lift_head = load_lift_head_from_ckpt(foresight_lift_ckpt, dim_rep).to(device).eval()
    print(f"Oracle lift head: {oracle_lift_ckpt}")
    print(f"Foresight lift head: {foresight_lift_ckpt}")

    foresight = None
    need_foresight = "foresight" in methods or bool(args.save_dir)
    if need_foresight:
        if not foresight_ckpt:
            print("Skipping foresight: no foresight_ckpt provided")
            methods = [m for m in methods if m != "foresight"]
        else:
            bb_masks = bool(cfg.get("bb_learnable_future_masks", False))
            fs_encoder_args = copy.deepcopy(encoder_args)
            fs_encoder_args["maxlen"] = fs_seq_len
            foresight = DSTformerForesight(
                backbone=DSTformer(**fs_encoder_args, bb_learnable_future_masks=bb_masks),
                modality=cfg["modality"],
                **cfg["foresight_args"],
            ).to(device)
            load_foresight_module(foresight, foresight_ckpt)
            foresight.eval()
    elif "foresight" in methods:
        methods = [m for m in methods if m != "foresight"]

    simlpe_gt = simlpe_oracle = None
    simlpe_args = cfg.get("simlpe_args", {})
    dim = num_joints * 3
    need_simlpe_gt = "gt_simple" in methods or (args.save_dir and simlpe_gt_ckpt)
    need_simlpe_oracle = "oracle_simple" in methods or (args.save_dir and simlpe_oracle_ckpt)
    if need_simlpe_gt:
        if not simlpe_gt_ckpt:
            print("Skipping gt_simple: no simlpe_gt_ckpt provided")
            methods = [m for m in methods if m != "gt_simple"]
        else:
            simlpe_gt = SimlPe17(t_in, dim, simlpe_args.get("num_layers", 48)).to(device)
            simlpe_gt.load_state_dict(torch.load(simlpe_gt_ckpt, map_location=device), strict=True)
            simlpe_gt.eval()
    elif "gt_simple" in methods:
        methods = [m for m in methods if m != "gt_simple"]
    if need_simlpe_oracle:
        if not simlpe_oracle_ckpt:
            print("Skipping oracle_simple: no simlpe_oracle_ckpt provided")
            methods = [m for m in methods if m != "oracle_simple"]
        else:
            simlpe_oracle = SimlPe17(t_in, dim, simlpe_args.get("num_layers", 48)).to(device)
            simlpe_oracle.load_state_dict(
                torch.load(simlpe_oracle_ckpt, map_location=device), strict=True
            )
            simlpe_oracle.eval()
    elif "oracle_simple" in methods:
        methods = [m for m in methods if m != "oracle_simple"]

    ds_cfg = copy.deepcopy(cfg["eval_dataset"])
    ds_cfg["test_feeder_args"]["observe_ratio"] = 1.0
    dataset = get_foresight_validation_set(ds_cfg)
    if hasattr(dataset, "datasets"):
        file_list = dataset.datasets[0].file_list
    else:
        file_list = dataset.file_list

    loader = DataLoader(
        dataset,
        batch_size=int(cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=int(cfg.get("num_workers", 4)),
        pin_memory=device.type == "cuda",
    )

    stats = init_stats(methods, horizons)
    oracle_vs_gt_all = {"sum": 0.0, "n": 0}
    eval_split = str(ds_cfg["test_feeder_args"]["split"])
    mb_eval = try_load_motionbert_eval(cfg, input_size, split=eval_split)
    file_idx = 0
    save_dir = Path(args.save_dir) if args.save_dir else None
    log_dir = save_dir if save_dir is not None else Path(args.config_path).resolve().parent
    log_path = log_dir / f"mp_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    saved = 0
    save_cap = int(args.num_save)
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        print(f"Saving up to {save_cap} clips under {save_dir}")

    for batch in loader:
        label = batch[15]
        bsz = label.shape[0]
        data_org = batch[13]  # (B, C, T, V, M) full 2D sequence

        # Oracle: full 2D -> repr -> 3D
        oracle_repr = dstformer_repr(oracle, data_org, replace_mask=None, device=device, amp_settings=amp_settings)
        oracle_xyz = lift_to_3d(oracle_lift_head, oracle_repr)  # (B*M, T, J, 3)
        bm = oracle_repr.shape[0]

        # Repeat-pad last visible 2D (frame t_past-1) to full clip length, then oracle lift.
        # mb_repeat_out tiles the last lifted 3D pose; mb_repeat_in uses per-frame lift.
        need_repeat_2d = (
            "mb_repeat_out" in methods
            or "mb_repeat_in" in methods
            or bool(args.save_dir)
        )
        partial_xyz = None
        if need_repeat_2d:
            partial_list = []
            for b in range(bsz):
                org_np = data_org[b].detach().float().cpu().numpy()
                partial_list.append(
                    torch.from_numpy(apply_repeat_tail_ctvm(org_np, t_past)).unsqueeze(0)
                )
            data_partial = torch.cat(partial_list, dim=0).to(data_org.device)
            partial_repr = dstformer_repr(
                oracle, data_partial, replace_mask=None, device=device, amp_settings=amp_settings
            )
            partial_xyz = lift_to_3d(oracle_lift_head, partial_repr)

        oracle_past_xyz = None
        if need_simlpe_oracle:
            past_list = []
            for b in range(bsz):
                org_np = data_org[b].detach().float().cpu().numpy()
                past_list.append(torch.from_numpy(ctvm_prefix(org_np, t_past)).unsqueeze(0))
            data_past = torch.cat(past_list, dim=0).to(data_org.device)
            oracle_past_xyz = lift_oracle_xyz_batch(
                oracle, oracle_lift_head, data_past, device, amp_settings
            )

        foresight_xyz_full = None
        if foresight is not None:
            t_full = int(data_org.shape[2])
            fs_wins, fs_masks, win_starts = [], [], []
            for b in range(bsz):
                org_np = data_org[b].detach().float().cpu().numpy()
                win, mask, w0, _ = build_foresight_window(org_np, fs_seq_len, max_horizon)
                fs_wins.append(torch.from_numpy(win))
                fs_masks.append(torch.from_numpy(mask))
                win_starts.append(w0)
            fs_data = torch.stack(fs_wins, dim=0).to(device)
            fs_mask = torch.stack(fs_masks, dim=0).to(device)
            fs_repr = foresight_repr_from_data(
                foresight, fs_data, fs_mask, device, amp_settings
            )
            fs_xyz_win = lift_to_3d(foresight_lift_head, fs_repr)
            foresight_xyz_full = np.zeros(
                (fs_xyz_win.shape[0], t_full, num_joints, 3), dtype=np.float32
            )
            m_views = fs_xyz_win.shape[0] // bsz
            for b in range(bsz):
                for m in range(m_views):
                    vi = b * m_views + m
                    scatter_window_to_full(
                        t_full, win_starts[b], fs_xyz_win[vi], foresight_xyz_full, vi
                    )

        for b in range(bsz):
            gt3d = read_gt3d_from_pkl(file_list[file_idx + b])
            data_org_np = data_org[b].detach().float().cpu().numpy()
            input_2d = ctvm_to_input_2d(data_org_np)
            m_views = bm // bsz
            for m in range(m_views):
                vi = b * m_views + m
                ora = oracle_xyz[vi]
                gt = gt3d
                mb_repeat_last_in_3d = partial_xyz[vi] if partial_xyz is not None else None
                last_3d = mb_repeat_last_in_3d[t_past - 1] if mb_repeat_last_in_3d is not None else None
                clip_idx = file_idx + b

                refs = {"gt": gt, "oracle": ora}

                oracle_vs_gt_all["sum"] += mpjpe_clip_mean_mm(ora, gt, clip_idx, "gt", mb_eval)
                oracle_vs_gt_all["n"] += 1
                for h in horizons:
                    fi = frame_index(t_past, h)
                    accumulate_mpjpe(
                        stats, "oracle_lift", "gt", h, t_past, ora[fi], gt[fi], clip_idx, mb_eval
                    )

                simlpe_gt_full = simlpe_oracle_full = None
                simlpe_kw = dict(
                    deriv_input=simlpe_args.get("deriv_input", True),
                    deriv_output=simlpe_args.get("deriv_output", True),
                )
                n_future_viz = len(gt) - t_past
                if simlpe_gt is not None:
                    n_gt = max(max_horizon, n_future_viz) if save_dir is not None else max_horizon
                    pred_gt = simlpe_rollout(
                        simlpe_gt,
                        gt,
                        t_past,
                        t_in,
                        n_gt,
                        int(cfg.get("simlpe_train_target_length", 10)),
                        device,
                        **simlpe_kw,
                    )
                    if save_dir is not None:
                        simlpe_gt_full = stitch_simlpe_sequence(gt, pred_gt, t_past)
                if simlpe_oracle is not None:
                    ora_past = oracle_past_xyz[vi]
                    n_or = max(max_horizon, n_future_viz) if save_dir is not None else max_horizon
                    pred_or = simlpe_rollout(
                        simlpe_oracle,
                        ora_past,
                        t_past,
                        t_in,
                        n_or,
                        int(cfg.get("simlpe_train_target_length", 10)),
                        device,
                        **simlpe_kw,
                    )
                    if save_dir is not None:
                        simlpe_oracle_full = stitch_simlpe_full(
                            ora_past, pred_or, t_past, len(gt)
                        )

                mb_repeat_last_out_3d = (
                    np.tile(last_3d[None, :, :], (ora.shape[0], 1, 1)).astype(np.float32)
                    if last_3d is not None
                    else None
                )
                gt_repeat_3d = np.tile(
                    gt[t_past - 1 : t_past], (ora.shape[0], 1, 1)
                ).astype(np.float32)

                if save_dir is not None and saved < save_cap and m == 0:
                    save_clip_npz(
                        save_dir / f"clip_{clip_idx:05d}.npz",
                        clip_idx=clip_idx,
                        source_path=file_list[clip_idx],
                        t_past=t_past,
                        t_in=t_in,
                        input_2d=input_2d,
                        gt_3d=gt,
                        oracle_3d=ora,
                        mb_repeat_last_out_3d=mb_repeat_last_out_3d,
                        mb_repeat_last_in_3d=mb_repeat_last_in_3d,
                        gt_repeat_3d=gt_repeat_3d,
                        foresight_3d=foresight_xyz_full[vi] if foresight_xyz_full is not None else None,
                        simlpe_gt_3d=simlpe_gt_full,
                        simlpe_oracle_3d=simlpe_oracle_full,
                    )
                    saved += 1

                if "mb_repeat_out" in methods and mb_repeat_last_out_3d is not None:
                    for h in horizons:
                        fi = frame_index(t_past, h)
                        for ref_name, ref_arr in refs.items():
                            accumulate_mpjpe(
                                stats,
                                "mb_repeat_out",
                                ref_name,
                                h,
                                t_past,
                                mb_repeat_last_out_3d[fi],
                                ref_arr[fi],
                                clip_idx,
                                mb_eval,
                            )

                if "mb_repeat_in" in methods and mb_repeat_last_in_3d is not None:
                    for h in horizons:
                        fi = frame_index(t_past, h)
                        for ref_name, ref_arr in refs.items():
                            accumulate_mpjpe(
                                stats,
                                "mb_repeat_in",
                                ref_name,
                                h,
                                t_past,
                                mb_repeat_last_in_3d[fi],
                                ref_arr[fi],
                                clip_idx,
                                mb_eval,
                            )

                if "gt_repeat" in methods:
                    for h in horizons:
                        fi = frame_index(t_past, h)
                        for ref_name, ref_arr in refs.items():
                            accumulate_mpjpe(
                                stats,
                                "gt_repeat",
                                ref_name,
                                h,
                                t_past,
                                gt_repeat_3d[fi],
                                ref_arr[fi],
                                clip_idx,
                                mb_eval,
                            )

                if foresight_xyz_full is not None and "foresight" in methods:
                    for h in horizons:
                        fi = frame_index(t_past, h)
                        for ref_name, ref_arr in refs.items():
                            accumulate_mpjpe(
                                stats,
                                "foresight",
                                ref_name,
                                h,
                                t_past,
                                foresight_xyz_full[vi, fi],
                                ref_arr[fi],
                                clip_idx,
                                mb_eval,
                            )

                if simlpe_gt is not None and "gt_simple" in methods:
                    for h in horizons:
                        fi = frame_index(t_past, h)
                        for ref_name, ref_arr in refs.items():
                            accumulate_mpjpe(
                                stats,
                                "gt_simple",
                                ref_name,
                                h,
                                t_past,
                                pred_gt[h - 1],
                                ref_arr[fi],
                                clip_idx,
                                mb_eval,
                            )

                if simlpe_oracle is not None and "oracle_simple" in methods:
                    for h in horizons:
                        fi = frame_index(t_past, h)
                        for ref_name, ref_arr in refs.items():
                            accumulate_mpjpe(
                                stats,
                                "oracle_simple",
                                ref_name,
                                h,
                                t_past,
                                pred_or[h - 1],
                                ref_arr[fi],
                                clip_idx,
                                mb_eval,
                            )

        file_idx += bsz

    resolved_config = copy.deepcopy(cfg)
    resolved_config["_runtime"] = {
        "config_path": str(Path(args.config_path).resolve()),
        "overwrites": list(args.O),
        "save_dir": str(save_dir.resolve()) if save_dir is not None else None,
        "num_save": save_cap,
        "save_seed": int(args.save_seed),
        "device": str(device),
        "t_past": t_past,
        "max_horizon": max_horizon,
        "methods_resolved": methods,
        "oracle_backbone_ckpt": oracle_ckpt,
        "oracle_lift_ckpt": oracle_lift_ckpt,
        "foresight_lift_ckpt": foresight_lift_ckpt,
        "foresight_ckpt": foresight_ckpt,
        "simlpe_gt_ckpt": simlpe_gt_ckpt,
        "simlpe_oracle_ckpt": simlpe_oracle_ckpt,
    }
    print_results(
        stats,
        horizons,
        fps,
        oracle_vs_gt_all,
        mb_eval=mb_eval,
        log_path=log_path,
        config_payload=resolved_config,
    )
    print(f"\nEvaluated {file_idx} clips | t_past={t_past} | horizons={horizons} frames @ {fps} fps")
    if save_dir is not None:
        print(f"Saved {saved} clip npz files to {save_dir}")


if __name__ == "__main__":
    main()
