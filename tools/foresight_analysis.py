#!/usr/bin/env python3
"""
Debug DSTFormer foresight: compare foresight predictions vs oracle backbone embeddings
on random subsets of train/val data. Each skeleton view (M in the batch) is treated as
its own sample (no averaging over views). Per-joint PCA on dim_rep (3 components), then
save PNGs with time on the horizontal axis and joints stacked vertically. For each
view-row, foresight and oracle RGB maps share one min–max scale (all joints, times,
and channels) so they are directly comparable. Output stem `idx#####_m#_...`.

Also writes `idx#####_m#_summary.png`: tall figure (five H36M-wired 2D pose panels per
column, same width as PCA below; frames int(T·0.2·k), k=0..4). If the oracle checkpoint
contains ``head.weight``/``head.bias`` (Linear ``dim_rep``→3), a second row under each
column shows 3D-from-embedding reconstructions (xy plot, depth as joint color), from
foresight, oracle, and baseline oracle embeddings respectively. Then PCA + vline at the
past/future split (``Tpast`` from ``replace_mask``), per-step L1 heatmap + J×1 strip for pred vs oracle, then the same pair for
oracle vs baseline (repeat-input oracle),
split-fit 10-component time-mean PCA heatmaps, their
foresight−oracle difference heatmap, per-joint mean L1 bar). Joint y-axes use
`name — idx`. NTU class names from `tests/inspect_datasets.py`.

Optional ``--maxpooling``: use temporal max instead of mean for split-fit PCA on
time-aggregated embeddings, the J×1 strip, the time-aggregated PCA heatmaps, and
the per-joint bar (max over time of per-frame L1).

Optional ``--sample-ids``: comma-separated val-split dataset indices (``idx#####`` in
filenames/titles). Bypasses ``--partial-load`` and good/bad filtering; exports those
clips directly (both skeleton views per clip).

Optional ``--replace-past`` is deprecated (ignored): the feeder supplies ``replace_mask`` / observe ratio.

Run from the repository root, e.g.:
  python tools/foresight_analysis.py \\
    -cp configs/foresight/ntu60_2d_xsub_foresight_dstformer48.yaml \\
    --foresight_ckpt path/to/best_foresight_checkpoint_....pth \\
    --oracle_backbone_ckpt path/to/motionbert_oracle.pth \\
    --out_dir runs/foresight_analysis/debug1
"""
from __future__ import annotations

import argparse
import copy
from typing import Callable
import os
import random
from pathlib import Path

import einops
import numpy as np
import torch
import torch.nn as nn
import yaml
from matplotlib import pyplot as plt
from matplotlib.gridspec import GridSpecFromSubplotSpec
from torch.utils.data import ConcatDataset, DataLoader, Subset

import sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.append(here)
sys.path.append(os.path.join(here, ".."))
from dataset import get_foresight_training_set, get_foresight_validation_set
from model.DSTFormer import DSTformer, DSTformerForesight, DownstreamFromRepr
from model.oracle_embedding_3d_head import load_oracle_embedding_3d_head
from tools.training_utils import (
    _autocast_ctx,
    _resolve_amp_settings,
    remove_backbone_prefix,
    remove_module_prefix,
)
from typing import Sequence, Tuple
# from tests.inspect_datasets import H36M_BONES_1INDEXED, LABELS as NTU_ACTION_LABELS
H36M_BONES_1INDEXED: Sequence[Tuple[int, int]] = (
    # H36M 17 joints (1-indexed here):
    # 1 root,
    # 2 rhip, 3 rkne, 4 rank,
    # 5 lhip, 6 lkne, 7 lank,
    # 8 belly, 9 neck, 10 nose, 11 head,
    # 12 lsho, 13 lelb, 14 lwri,
    # 15 rsho, 16 relb, 17 rwri
    (1, 2),
    (2, 3),
    (3, 4),
    (1, 5),
    (5, 6),
    (6, 7),
    (1, 8),
    (8, 9),
    (9, 10),
    (10, 11),
    (9, 12),
    (12, 13),
    (13, 14),
    (9, 15),
    (15, 16),
    (16, 17),
)


NTU_ACTION_LABELS = {
    1: "drink water.",
    2: "eat meal/snack.",
    3: "brushing teeth.",
    4: "brushing hair.",
    5: "drop.",
    6: "pickup.",
    7: "throw.",
    8: "sitting down.",
    9: "standing up (from sitting position).",
    10: "clapping.",
    11: "reading.",
    12: "writing.",
    13: "tear up paper.",
    14: "wear jacket.",
    15: "take off jacket.",
    16: "wear a shoe.",
    17: "take off a shoe.",
    18: "wear on glasses.",
    19: "take off glasses.",
    20: "put on a hat/cap.",
    21: "take off a hat/cap.",
    22: "cheer up.",
    23: "hand waving.",
    24: "kicking something.",
    25: "reach into pocket.",
    26: "hopping (one foot jumping).",
    27: "jump up.",
    28: "make a phone call/answer phone.",
    29: "playing with phone/tablet.",
    30: "typing on a keyboard.",
    31: "pointing to something with finger.",
    32: "taking a selfie.",
    33: "check time (from watch).",
    34: "rub two hands together.",
    35: "nod head/bow.",
    36: "shake head.",
    37: "wipe face.",
    38: "salute.",
    39: "put the palms together.",
    40: "cross hands in front (say stop).",
    41: "sneeze/cough.",
    42: "staggering.",
    43: "falling.",
    44: "touch head (headache).",
    45: "touch chest (stomachache/heart pain).",
    46: "touch back (backache).",
    47: "touch neck (neckache).",
    48: "nausea or vomiting condition.",
    49: "use a fan (with hand or paper)/feeling warm.",
    50: "punching/slapping other person.",
    51: "kicking other person.",
    52: "pushing other person.",
    53: "pat on back of other person.",
    54: "point finger at the other person.",
    55: "hugging other person.",
    56: "giving something to other person.",
    57: "touch other person's pocket.",
    58: "handshaking.",
    59: "walking towards each other.",
    60: "walking apart from each other.",
    61: "put on headphone.",
    62: "take off headphone.",
    63: "shoot at the basket.",
    64: "bounce ball.",
    65: "tennis bat swing.",
    66: "juggling table tennis balls.",
    67: "hush (quite).",
    68: "flick hair.",
    69: "thumb up.",
    70: "thumb down.",
    71: "make ok sign.",
    72: "make victory sign.",
    73: "staple book.",
    74: "counting money.",
    75: "cutting nails.",
    76: "cutting paper (using scissors).",
    77: "snapping fingers.",
    78: "open bottle.",
    79: "sniff (smell).",
    80: "squat down.",
    81: "toss a coin.",
    82: "fold paper.",
    83: "ball up paper.",
    84: "play magic cube.",
    85: "apply cream on face.",
    86: "apply cream on hand back.",
    87: "put on bag.",
    88: "take off bag.",
    89: "put something into a bag.",
    90: "take something out of a bag.",
    91: "open a box.",
    92: "move heavy objects.",
    93: "shake fist.",
    94: "throw up cap/hat.",
    95: "hands up (both hands).",
    96: "cross arms.",
    97: "arm circles.",
    98: "arm swings.",
    99: "running on the spot.",
    100: "butt kicks (kick backward).",
    101: "cross toe touch.",
    102: "side kick.",
    103: "yawn.",
    104: "stretch oneself.",
    105: "blow nose.",
    106: "hit other person with something.",
    107: "wield knife towards other person.",
    108: "knock over other person (hit with body).",
    109: "grab other persons stuff.",
    110: "shoot at other person with a gun.",
    111: "step on foot.",
    112: "high-five.",
    113: "cheers and drink.",
    114: "carry something with other person.",
    115: "take a photo of other person.",
    116: "follow other person.",
    117: "whisper in other persons ear.",
    118: "exchange things with other person.",
    119: "support somebody with hand.",
    120: "finger-guessing game (playing rock-paper-scissors).",
}

# H36M 17-joint topology (1-indexed in inspect_datasets → 0-index here), matches MotionBERT order.
H36M_BONES_0IDX = tuple((a - 1, b - 1) for a, b in H36M_BONES_1INDEXED)

# Summary figure export resolution (standalone PCA PNGs follow array size in pixels).
SUMMARY_FIGURE_DPI = 300

# Same order as H36M_BONES_1INDEXED comments in tests/inspect_datasets.py (0-based).
JOINTS_NAMES = {
    0: "root",
    1: "rhip",
    2: "rkne",
    3: "rank",
    4: "lhip",
    5: "lkne",
    6: "lank",
    7: "belly",
    8: "neck",
    9: "nose",
    10: "head",
    11: "lsho",
    12: "lelb",
    13: "lwri",
    14: "rsho",
    15: "relb",
    16: "rwri",
}

def read_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_config_overwrites(cfg: dict, overwrites: list[str]) -> None:
    """Apply ``-O key=value`` overrides (same rules as ``tools/parser_foresight.py``)."""
    if not overwrites:
        return
    print("Got overwrite arguments:", overwrites)
    for overwrite_arg in overwrites:
        key, value = overwrite_arg.split("=", 1)
        if "," in value:
            value_list = []
            for v in value.split(","):
                v = v.strip()
                if "." in v:
                    value_list.append(float(v))
                elif v.isdigit():
                    value_list.append(int(v))
                elif v.lower() == "true":
                    value_list.append(True)
                elif v.lower() == "false":
                    value_list.append(False)
                else:
                    value_list.append(str(v))
            value = value_list
            cast_value_to_type = list
        elif value.lower() == "false":
            value = False
            cast_value_to_type = bool
        elif value.lower() == "true":
            value = True
            cast_value_to_type = bool
        else:
            cast_value_to_type = None

        if "/" in key and len(key.split("/")) == 2:
            key, subkey = key.split("/")
            assert key in cfg and subkey in cfg[key], f"Key {key}/{subkey} not found in config"
            casted_value = (
                cast_value_to_type(value)
                if cast_value_to_type is not None
                else type(cfg[key][subkey])(value)
            )
            print(f"Overwriting {key}/{subkey} with {casted_value} (original: {cfg[key][subkey]})")
            cfg[key][subkey] = casted_value
        elif "/" in key and len(key.split("/")) == 3:
            key, subkey, subsubkey = key.split("/")
            assert (
                key in cfg and subkey in cfg[key] and subsubkey in cfg[key][subkey]
            ), f"Key {key}/{subkey}/{subsubkey} not found in config"
            casted_value = (
                cast_value_to_type(value)
                if cast_value_to_type is not None
                else type(cfg[key][subkey][subsubkey])(value)
            )
            print(
                f"Overwriting {key}/{subkey}/{subsubkey} with {casted_value} "
                f"(original: {cfg[key][subkey][subsubkey]})"
            )
            cfg[key][subkey][subsubkey] = casted_value
        elif "/" in key and len(key.split("/")) > 3:
            raise ValueError(f"Invalid key: {key} maximum 2 '/' allowed")
        else:
            assert key in cfg, f"Key {key} not found in config"
            casted_value = (
                cast_value_to_type(value) if cast_value_to_type is not None else type(cfg[key])(value)
            )
            print(f"Overwriting {key} with {casted_value} (original: {cfg[key]})")
            cfg[key] = casted_value


def normalize_foresight_feeder_observe_ratios_inplace(cfg: dict) -> None:
    """
    Match ``pretrain_foresight.py``: feeder ``observe_ratio`` is either a float or a
    dict ``{min, max}``; convert the latter to ``(min, max)`` and set ``training`` on
    the feeder args so val uses the deterministic sweep over ratios.
    """
    for dataset_config in cfg.get("foresight_train_datasets", []):
        if type(dataset_config["train_feeder_args"]["observe_ratio"]) == float:
            continue
        train_observe_ratio_min = dataset_config["train_feeder_args"]["observe_ratio"]["min"]
        train_observe_ratio_max = dataset_config["train_feeder_args"]["observe_ratio"]["max"]
        dataset_config["train_feeder_args"]["observe_ratio"] = (
            train_observe_ratio_min,
            train_observe_ratio_max,
        )
        dataset_config["train_feeder_args"]["training"] = True

    for dataset_config in cfg.get("foresight_val_datasets", []):
        if type(dataset_config["test_feeder_args"]["observe_ratio"]) == float:
            continue
        test_observe_ratio_min = dataset_config["test_feeder_args"]["observe_ratio"]["min"]
        test_observe_ratio_max = dataset_config["test_feeder_args"]["observe_ratio"]["max"]
        dataset_config["test_feeder_args"]["observe_ratio"] = (
            test_observe_ratio_min,
            test_observe_ratio_max,
        )
        dataset_config["test_feeder_args"]["training"] = False


def load_oracle_backbone_state_dict_flat(ckpt_path: str) -> dict:
    """Same tensor key convention as ``load_dstformer_oracle`` (prefix-stripped backbone)."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_pos" in ckpt:
        return remove_module_prefix(ckpt["model_pos"])
    if "model" in ckpt:
        state_dict = remove_module_prefix(ckpt["model"])
        return remove_backbone_prefix(state_dict)
    raise KeyError(f"Expected model_pos or model in checkpoint, got keys: {list(ckpt.keys())}")


def load_dstformer_oracle(oracle: nn.Module, ckpt_path: str) -> None:
    state_dict = load_oracle_backbone_state_dict_flat(ckpt_path)
    msg = oracle.load_state_dict(state_dict, strict=False)
    assert all("head" in k for k in msg.unexpected_keys), msg.unexpected_keys
    assert len(msg.missing_keys) == 0, msg.missing_keys


def load_foresight_module(foresight: nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "model" in ckpt, f"Checkpoint must contain 'model' key, got {list(ckpt.keys())}"
    state_dict = remove_module_prefix(ckpt["model"])
    msg = foresight.load_state_dict(state_dict, strict=True)
    assert not msg.missing_keys and not msg.unexpected_keys, (msg.missing_keys, msg.unexpected_keys)


def _pick_state_dict_from_ckpt(ckpt: dict) -> dict:
    """
    Heuristic: return the most likely model state dict for a classifier head checkpoint.
    Supports checkpoint layouts used in `downstream_ear.py` and some foresight checkpoints.
    """
    for k in ("testing_head", "model", "state_dict", "model_pos"):
        v = ckpt.get(k)
        if isinstance(v, dict):
            return v
    # Already a flat state_dict?
    if all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        return ckpt
    raise KeyError(f"Could not find a state_dict-like key in checkpoint: {list(ckpt.keys())}")


def load_linear_fc_from_checkpoint(
    ckpt_path: str, *, in_features: int | None = None, out_features: int | None = None
) -> tuple[nn.Linear, float | None]:
    """
    Load a `nn.Linear` from a checkpoint by extracting `fc.weight`/`fc.bias` (or any
    suffix-matching keys) and instantiating the layer.

    If `in_features` / `out_features` are provided, they are used as additional checks.
    """
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd_raw = _pick_state_dict_from_ckpt(ckpt)
    sd = remove_module_prefix(sd_raw)

    candidates: list[tuple[str, str, torch.Tensor, torch.Tensor]] = []
    for wk, w in sd.items():
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            continue
        if not wk.endswith("fc.weight"):
            continue
        bk = wk.removesuffix("weight") + "bias"
        b = sd.get(bk)
        if not isinstance(b, torch.Tensor) or b.ndim != 1:
            continue
        if w.shape[0] != b.shape[0]:
            continue
        if out_features is not None and int(w.shape[0]) != int(out_features):
            continue
        if in_features is not None and int(w.shape[1]) != int(in_features):
            continue
        candidates.append((wk, bk, w, b))

    if not candidates:
        raise KeyError(
            f"No fc.weight/fc.bias found in {ckpt_path} matching "
            f"in_features={in_features} out_features={out_features}."
        )

    # Prefer exact keys if available.
    candidates.sort(key=lambda t: (t[0] != "fc.weight", len(t[0])))
    wk, bk, w, b = candidates[0]
    fc = nn.Linear(int(w.shape[1]), int(w.shape[0]))
    fc.weight.data.copy_(w.to(dtype=fc.weight.dtype))
    fc.bias.data.copy_(b.to(dtype=fc.bias.dtype))
    fc.eval()

    # Try to extract a top-1 metric from common checkpoint keys.
    top1: float | None = None
    for key in (
        "current_top1",
        "top1",
        "acc1",
        "val_acc1",
        "best_acc1",
        "best_top1",
        "oracle_acc1",
        "min_loss",  # used as "oracle accuracy" in some older checkpoints
    ):
        v0 = ckpt.get(key)
        if isinstance(v0, (float, int)):
            top1 = float(v0)
            break
        if isinstance(v0, torch.Tensor) and v0.numel() == 1:
            top1 = float(v0.item())
            break

    return fc, top1


def _split_views_first_elem(tup: tuple[torch.Tensor, ...], batch_size: int) -> torch.Tensor:
    """First tuple element (y_t): (B*M, T, J, D) -> (M, T, J, D) on CPU; one row per view (no averaging)."""
    y = tup[0].float()
    bm, t, j, d = y.shape
    m = bm // batch_size
    if bm != batch_size * m:
        raise ValueError(f"Expected B*M={batch_size}*{m}, got bm={bm}")
    y = y.view(batch_size, m, t, j, d)[0]
    return y.contiguous().cpu()


def _classify_clip_from_views(
    model: DownstreamFromRepr | None,
    views: torch.Tensor,
) -> torch.Tensor | None:
    """
    Classify one clip from per-view representations (M, T, J, D).

    Matches ``Downstream`` / ``DownstreamWithForesight``: ``handle_views`` aggregation
    over M, then ``handle_time`` over T, then ``fc``.
    """
    if model is None:
        return None
    if views.ndim != 4:
        raise ValueError(f"Expected views (M, T, J, D), got {tuple(views.shape)}")
    dev = next(model.parameters()).device
    return model(views.unsqueeze(0).to(dev)).view(-1).float().cpu()


def past_frames_from_replace_mask(mask: torch.Tensor | np.ndarray) -> int:
    """Count observed (past) frames: replace_mask is False on past, True on future (length ``seq_len``)."""
    m = np.asarray(mask.cpu()).reshape(-1).astype(bool)
    return int(np.sum(~m))


def resolve_seq_len(cfg: dict, foresight_args: dict, foresight_module: nn.Module | None = None) -> int:
    """Temporal length T for embeddings (``seq_len`` in configs without fixed fs_in_t/fs_out_t)."""
    if foresight_module is not None and getattr(foresight_module, "seq_len", None) is not None:
        return int(foresight_module.seq_len)
    if "seq_len" in foresight_args:
        return int(foresight_args["seq_len"])
    if "fs_in_t" in foresight_args and "fs_out_t" in foresight_args:
        return int(foresight_args["fs_in_t"]) + int(foresight_args["fs_out_t"])
    raise KeyError(
        "Config must provide foresight_args.seq_len or both fs_in_t and fs_out_t (legacy)."
    )


def fit_pca_3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x: (N, D). Returns (mean (1, D), projection matrix W (D, 3))."""
    return fit_pca_k(x, 3)


def fit_pca_k(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """x: (N, D). Returns mean (1, D), w (D, k_eff) with k_eff = min(k, N, D)."""
    n, d = x.shape
    k_eff = min(int(k), int(n), int(d))
    mean = x.mean(dim=0, keepdim=True)
    xc = x - mean
    _, _, vh = torch.linalg.svd(xc, full_matrices=False)
    w = vh[:k_eff].T.contiguous()
    return mean, w


def fit_pca_per_joint(
    collected: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
            int,
            np.ndarray,
            np.ndarray,
            int,
        ]
    ],
    num_joints: int,
    dim_rep: int,
    baseline_per_row: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Fit one 3-component PCA in R^D per joint on all (time × sample) vectors from
    foresight, oracle, and optionally oracle-on-repeat-input (baseline) tensors.
    Returns mean_j (J, D), w_j (J, D, 3).
    """
    if baseline_per_row is not None:
        assert len(baseline_per_row) == len(collected), (
            len(baseline_per_row),
            len(collected),
        )
    means: list[torch.Tensor] = []
    ws: list[torch.Tensor] = []
    for j in range(num_joints):
        chunks: list[torch.Tensor] = []
        for bi, (pred, ora, _lab, _ds, _vm, _dp, _do, _pf) in enumerate(collected):
            chunks.append(pred[:, j, :].reshape(-1, dim_rep))
            chunks.append(ora[:, j, :].reshape(-1, dim_rep))
            if baseline_per_row is not None:
                chunks.append(baseline_per_row[bi][:, j, :].reshape(-1, dim_rep))
        x = torch.cat(chunks, dim=0)
        mean, w = fit_pca_3(x)
        means.append(mean.squeeze(0))
        ws.append(w)
    mean_j = torch.stack(means, dim=0)
    w_j = torch.stack(ws, dim=0)
    return mean_j, w_j


def fit_pca_per_joint_time_mean(
    collected: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
            int,
            np.ndarray,
            np.ndarray,
            int,
        ]
    ],
    num_joints: int,
    dim_rep: int,
    k: int = 10,
    *,
    maxpooling: bool = False,
    baseline_per_row: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per joint: stack time-aggregated embeddings (D,) from foresight, oracle, and optional
    baseline oracle (repeat-padding input) for every row, then fit k-component PCA in R^D.
    Aggregation is mean over time by default, or max over time if ``maxpooling``.
    Returns mean_j (J, D), w_j (J, D, k_eff).
    """
    if baseline_per_row is not None:
        assert len(baseline_per_row) == len(collected)
    means: list[torch.Tensor] = []
    ws: list[torch.Tensor] = []
    for j in range(num_joints):
        chunks: list[torch.Tensor] = []
        for bi, (pred, ora, _lab, _ds, _vm, _dp, _do, _pf) in enumerate(collected):
            if maxpooling:
                chunks.append(pred.amax(dim=0)[j : j + 1])
                chunks.append(ora.amax(dim=0)[j : j + 1])
            else:
                chunks.append(pred.mean(dim=0)[j : j + 1])
                chunks.append(ora.mean(dim=0)[j : j + 1])
            if baseline_per_row is not None:
                b = baseline_per_row[bi]
                if maxpooling:
                    chunks.append(b.amax(dim=0)[j : j + 1])
                else:
                    chunks.append(b.mean(dim=0)[j : j + 1])
        x = torch.cat(chunks, dim=0)
        mean, w = fit_pca_k(x, k)
        means.append(mean.squeeze(0))
        ws.append(w)
    mean_j = torch.stack(means, dim=0)
    w_j = torch.stack(ws, dim=0)
    return mean_j, w_j


def project_pca_per_joint(
    x_tjd: torch.Tensor, mean_j: torch.Tensor, w_j: torch.Tensor
) -> np.ndarray:
    """x_tjd: (T, J, D) -> (J, T, 3) numpy (raw PC scores), width = time, height = joints."""
    xc = x_tjd - mean_j.unsqueeze(0)
    y = torch.einsum("tjd,jdk->tjk", xc, w_j)
    return y.permute(1, 0, 2).contiguous().numpy().astype(np.float32)


def normalize_pair_global_to_01(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Linearly map both arrays to [0, 1] using one global min and max over all entries
    of `a` and `b` (joints, time, and RGB / PC channels).
    """
    lo = float(min(a.min(), b.min()))
    hi = float(max(a.max(), b.max()))
    scale = hi - lo + 1e-8
    a01 = ((a - lo) / scale).astype(np.float32)
    b01 = ((b - lo) / scale).astype(np.float32)
    return a01, b01


def normalize_triplet_global_to_01(
    a: np.ndarray, b: np.ndarray, c: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same as pair, but one shared min–max over three arrays (foresight, oracle, baseline PCA RGB)."""
    lo = float(min(a.min(), b.min(), c.min()))
    hi = float(max(a.max(), b.max(), c.max()))
    scale = hi - lo + 1e-8
    return (
        ((a - lo) / scale).astype(np.float32),
        ((b - lo) / scale).astype(np.float32),
        ((c - lo) / scale).astype(np.float32),
    )


def save_jt_rgb(img: np.ndarray, path: Path) -> None:
    """img (J, T, 3) in [0, 1], width = time (expects values already scaled to [0, 1])."""
    plt.imsave(path, img, vmin=0.0, vmax=1.0)


def format_action_label(y: int | torch.Tensor) -> tuple[int, str]:
    """Return (class_id, description) using NTU-style `LABELS` when available (0- or 1-based)."""
    if isinstance(y, torch.Tensor):
        cid = int(y.view(-1)[0].item())
    else:
        cid = int(y)
    name = NTU_ACTION_LABELS.get(cid + 1)
    if name is None:
        return cid, f"(no label map entry)"
    return cid, str(name)


def joint_yticklabels(num_joints: int) -> list[str]:
    return [f"{JOINTS_NAMES.get(j, '?')} — {j}" for j in range(num_joints)]


def five_keyframe_frames(T: int) -> list[int]:
    """Exactly six frame indices int(T * 0.2 * k)-1 for k = 0..5, clipped to [0, T-1]."""
    if T <= 0:
        return [0, 0, 0, 0, 0, 0]
    return [int(np.clip(int(T * 0.2 * k) - 1, 0, T - 1)) for k in range(6)]


def draw_skeleton_2d(
    ax: plt.Axes,
    xy: np.ndarray,
    bones: tuple[tuple[int, int], ...],
    *,
    color: str = "#1a1a1a",
    lw: float = 2.25,
) -> None:
    """Draw one 2D pose; axis limits hug the figure so it fills the subplot."""
    xy = np.asarray(xy, dtype=np.float64)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 2:
        return
    if not np.isfinite(xy).all():
        # blank panel: hide axes/ticks for clarity
        ax.axis("off")
        return
    xmin, xmax = float(xy[:, 0].min()), float(xy[:, 0].max())
    ymin, ymax = float(xy[:, 1].min()), float(xy[:, 1].max())
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    pad = 0.14 * span
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    for a, b in bones:
        if 0 <= a < len(xy) and 0 <= b < len(xy):
            ax.plot(
                [xy[a, 0], xy[b, 0]],
                [xy[a, 1], xy[b, 1]],
                color=color,
                lw=lw,
                solid_capstyle="round",
            )
    # HRNet / image-style y grows downward; flip so figures read upright like a person standing.
    ax.invert_yaxis()
    ax.tick_params(labelsize=6, length=2, width=0.6)


def add_five_skeleton_panels(
    fig: plt.Figure,
    outer_cell,
    xy_at_time: Callable[[int], np.ndarray],
    T_max: int,
    past_frames: int,
    *,
    column_title: str,
) -> None:
    """Six equal-width subplots spanning the same width as one PCA column below."""
    inner = GridSpecFromSubplotSpec(1, 6, subplot_spec=outer_cell, wspace=0.06)
    frames = five_keyframe_frames(T_max)
    mid = 2
    for i, fr in enumerate(frames):
        ax = fig.add_subplot(inner[0, i])
        draw_skeleton_2d(ax, xy_at_time(fr), H36M_BONES_0IDX)
        seg = "past" if fr < past_frames else "future"
        ttl = f"t={fr}\n({seg})"
        if i == mid:
            ax.set_title(f"{column_title}\n{ttl}", fontsize=7)
        else:
            ax.set_title(ttl, fontsize=8)


def draw_skeleton_xy_depth_colored(
    ax: plt.Axes,
    xyz: np.ndarray,
    bones: tuple[tuple[int, int], ...],
    *,
    lw: float = 2.0,
) -> None:
    """
    Draw 2D pose using ``xyz[:, :2]``; joint markers and bone segment color use ``xyz[:, 2]`` (depth).
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        return
    xy = xyz[:, :2]
    z = xyz[:, 2]
    zmin, zmax = float(z.min()), float(z.max())
    if zmax <= zmin + 1e-12:
        zmax = zmin + 1e-6
    xmin, xmax = float(xy[:, 0].min()), float(xy[:, 0].max())
    ymin, ymax = float(xy[:, 1].min()), float(xy[:, 1].max())
    span = max(xmax - xmin, ymax - ymin, 1e-6)
    pad = 0.14 * span
    ax.set_xlim(xmin - pad, xmax + pad)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_aspect("equal")
    norm = plt.Normalize(vmin=zmin, vmax=zmax)
    cmap = plt.cm.coolwarm
    for a, b in bones:
        if 0 <= a < len(xy) and 0 <= b < len(xy):
            zm = 0.5 * (float(z[a]) + float(z[b]))
            c = cmap(norm(zm))
            ax.plot(
                [xy[a, 0], xy[b, 0]],
                [xy[a, 1], xy[b, 1]],
                color=c,
                lw=lw,
                solid_capstyle="round",
            )
    ax.scatter(
        xy[:, 0],
        xy[:, 1],
        c=z,
        cmap=cmap,
        norm=norm,
        s=30,
        zorder=5,
        edgecolors="0.15",
        linewidths=0.35,
    )
    ax.invert_yaxis()
    ax.tick_params(labelsize=6, length=2, width=0.6)


def add_five_gt_and_head_recon_skeleton_panels(
    fig: plt.Figure,
    outer_cell,
    xy_at_time: Callable[[int], np.ndarray],
    rep_tjd: torch.Tensor,
    head: nn.Module,
    T_max: int,
    past_frames: int,
    *,
    column_title: str,
    recon_legend: str,
) -> None:
    """Top row: 2D GT from ``xy_at_time``; bottom row: head(rep)->(J,3), xy + depth-colored joints."""
    inner = GridSpecFromSubplotSpec(
        2, 6, subplot_spec=outer_cell, hspace=0.52, height_ratios=[1.0, 1.05], wspace=0.06
    )
    frames = five_keyframe_frames(T_max)
    mid = 2
    head.eval()
    rep_cpu = rep_tjd.detach().float().cpu()
    with torch.no_grad():
        full_xyz = head(rep_cpu).numpy()
    t_xyz = int(full_xyz.shape[0])
    for i, fr in enumerate(frames):
        fr_rep = min(int(fr), max(0, t_xyz - 1))
        ax_top = fig.add_subplot(inner[0, i])
        draw_skeleton_2d(ax_top, xy_at_time(fr), H36M_BONES_0IDX)
        ax_bot = fig.add_subplot(inner[1, i])
        draw_skeleton_xy_depth_colored(ax_bot, full_xyz[fr_rep], H36M_BONES_0IDX)
        seg = "past" if fr < past_frames else "future"
        ttl = f"t={fr}\n({seg})"
        if i == mid:
            ax_top.set_title(f"{column_title}\n{ttl}", fontsize=7)
        else:
            ax_top.set_title(ttl, fontsize=8)
        if i == mid:
            ax_bot.set_title(f"{recon_legend}\n{ttl}", fontsize=7)
        else:
            ax_bot.set_title(ttl, fontsize=8)


def project_time_agg_pca(
    x_tjd: torch.Tensor,
    t_use: int,
    mean_j_tm: torch.Tensor,
    w_j_tm: torch.Tensor,
    *,
    maxpooling: bool = False,
) -> np.ndarray:
    """(T,J,D) -> mean or max over first t_use frames -> (J, K) numpy (split-fitted PCA)."""
    s = x_tjd[:t_use]
    x_agg = s.amax(dim=0) if maxpooling else s.mean(dim=0)
    y = torch.einsum("jd,jdk->jk", x_agg - mean_j_tm, w_j_tm)
    return y.numpy().astype(np.float32)


def save_summary_figure(
    pred: torch.Tensor,
    oracle_y: torch.Tensor,
    mean_j: torch.Tensor,
    w_j: torch.Tensor,
    mean_j_tm: torch.Tensor,
    w_j_tm: torch.Tensor,
    pred_img: np.ndarray,
    ora_img: np.ndarray,
    past_frames: int,
    seq_len: int,
    data_partial: np.ndarray,
    data_org: np.ndarray,
    label: int | torch.Tensor,
    ds_idx: int,
    view_m: int,
    path: Path,
    num_joints: int,
    *,
    maxpooling: bool = False,
    oracle_baseline: torch.Tensor,
    base_img: np.ndarray,
    data_repeat_np: np.ndarray,
    foresight_ckpt_basename: str,
    oracle_ckpt_basename: str,
    recon_head: nn.Module | None = None,
    col_title_fs: str | None = None,
    col_title_or: str | None = None,
    col_title_base: str | None = None,
) -> None:
    """
    Multi-panel figure: foresight / oracle / baseline (oracle on repeat-padded input) PCA maps,
    |pred - oracle| and |oracle - baseline| heatmaps with matching pooled L1 strips,
    time-aggregated PCA strips and per-joint L1 bar.
    """
    cid, cname = format_action_label(label)
    pred_np = pred.numpy()
    ora_np = oracle_y.numpy()
    t_pred, j_p, d_p = pred_np.shape
    t_ora, j_o, d_o = ora_np.shape
    assert j_p == j_o and d_p == d_o
    t_use = min(t_pred, t_ora)
    pred_np = pred_np[:t_use]
    ora_np = ora_np[:t_use]

    diff_sum = np.abs(pred_np - ora_np).sum(axis=-1).T.astype(np.float32)
    ttag = "max" if maxpooling else "mean"
    # Time-aggregated embeddings per joint, then L1 over D — column strip on row 2.
    if maxpooling:
        raw_tmean_l1 = (
            np.abs(pred_np.max(axis=0) - ora_np.max(axis=0)).sum(axis=-1).astype(np.float32)
        )
    else:
        raw_tmean_l1 = (
            np.abs(pred_np.mean(axis=0) - ora_np.mean(axis=0)).sum(axis=-1).astype(np.float32)
        )

    base_np_full = oracle_baseline.numpy()
    t_ob_b = min(ora_np.shape[0], base_np_full.shape[0])
    ora_b = ora_np[:t_ob_b]
    base_b = base_np_full[:t_ob_b]
    diff_sum_ob = np.abs(ora_b - base_b).sum(axis=-1).T.astype(np.float32)
    if maxpooling:
        raw_tmean_l1_ob = (
            np.abs(ora_b.max(axis=0) - base_b.max(axis=0)).sum(axis=-1).astype(np.float32)
        )
    else:
        raw_tmean_l1_ob = (
            np.abs(ora_b.mean(axis=0) - base_b.mean(axis=0)).sum(axis=-1).astype(np.float32)
        )

    pred_mean_pc = project_time_agg_pca(
        pred, t_use, mean_j_tm, w_j_tm, maxpooling=maxpooling
    )
    ora_mean_pc = project_time_agg_pca(
        oracle_y, t_use, mean_j_tm, w_j_tm, maxpooling=maxpooling
    )
    base_mean_pc = project_time_agg_pca(
        oracle_baseline, t_use, mean_j_tm, w_j_tm, maxpooling=maxpooling
    )
    k_pc = pred_mean_pc.shape[1]
    lo_m, hi_m = float(
        min(pred_mean_pc.min(), ora_mean_pc.min(), base_mean_pc.min())
    ), float(max(pred_mean_pc.max(), ora_mean_pc.max(), base_mean_pc.max()))
    scale_m = hi_m - lo_m + 1e-8
    pred_mean_pc_n = (pred_mean_pc - lo_m) / scale_m
    ora_mean_pc_n = (ora_mean_pc - lo_m) / scale_m

    diff_mean_pc = pred_mean_pc - ora_mean_pc
    v_pc = float(np.abs(diff_mean_pc).max()) + 1e-8

    ylabels = joint_yticklabels(num_joints)

    T_max = int(seq_len)
    Tp = int(data_partial.shape[1])
    To = int(data_org.shape[1])
    past_frames_i = int(np.clip(past_frames, 0, T_max))

    def xy_foresight_timeline(t: int) -> np.ndarray:
        tt = int(np.clip(t, 0, T_max - 1))
        if tt >= past_frames_i:
            return np.full((num_joints, 2), np.nan, dtype=np.float32)
        if tt >= Tp:
            return np.full((num_joints, 2), np.nan, dtype=np.float32)
        return np.ascontiguousarray(data_partial[:2, tt, :, view_m].T)

    def xy_oracle_timeline(t: int) -> np.ndarray:
        tt = int(np.clip(t, 0, T_max - 1))
        t2 = int(np.clip(tt, 0, To - 1))
        return np.ascontiguousarray(data_org[:2, t2, :, view_m].T)

    Tr = int(data_repeat_np.shape[1])

    def xy_repeat_input_timeline(t: int) -> np.ndarray:
        tt = int(np.clip(t, 0, T_max - 1))
        t2 = int(np.clip(tt, 0, Tr - 1))
        return np.ascontiguousarray(data_repeat_np[:2, t2, :, view_m].T)

    row0_h = 3.5 if recon_head is not None else 2.35
    fig_h = 31.0 if recon_head is not None else 29.0
    fig = plt.figure(figsize=(27, fig_h))
    gs = fig.add_gridspec(
        5,
        4,
        height_ratios=[row0_h, 3.6, 3.4, 3.4, 3.2],
        width_ratios=[1.0, 1.0, 1.0, 0.12],
        hspace=0.45,
        wspace=0.35,
    )

    if recon_head is not None:
        add_five_gt_and_head_recon_skeleton_panels(
            fig,
            gs[0, 0],
            xy_foresight_timeline,
            pred,
            recon_head,
            T_max,
            past_frames_i,
            column_title=(
                (col_title_fs or f"Foresight (view {view_m})")
            ),
            recon_legend="Head on foresight repr: xy + depth→color",
        )
        add_five_gt_and_head_recon_skeleton_panels(
            fig,
            gs[0, 1],
            xy_oracle_timeline,
            oracle_y,
            recon_head,
            T_max,
            past_frames_i,
            column_title=(
                (col_title_or or f"Oracle (view {view_m})")
            ),
            recon_legend="Head on oracle repr: xy + depth→color",
        )
        add_five_gt_and_head_recon_skeleton_panels(
            fig,
            gs[0, 2],
            xy_repeat_input_timeline,
            oracle_baseline,
            recon_head,
            T_max,
            past_frames_i,
            column_title=(
                (col_title_base or f"Baseline (view {view_m})")
            ),
            recon_legend="Head on baseline oracle repr: xy + depth→color",
        )
    else:
        add_five_skeleton_panels(
            fig,
            gs[0, 0],
            xy_foresight_timeline,
            T_max,
            past_frames_i,
            column_title=(col_title_fs or f"Foresight (view {view_m})"),
        )
        add_five_skeleton_panels(
            fig,
            gs[0, 1],
            xy_oracle_timeline,
            T_max,
            past_frames_i,
            column_title=(col_title_or or f"Oracle (view {view_m})"),
        )
        add_five_skeleton_panels(
            fig,
            gs[0, 2],
            xy_repeat_input_timeline,
            T_max,
            past_frames_i,
            column_title=(col_title_base or f"Baseline (view {view_m})"),
        )
    ax_fs = fig.add_subplot(gs[1, 0])
    ax_or = fig.add_subplot(gs[1, 1])
    ax_base = fig.add_subplot(gs[1, 2])
    ax_diff = fig.add_subplot(gs[2, 0:3])
    ax_tmean_strip = fig.add_subplot(gs[2, 3])
    ax_diff_ob = fig.add_subplot(gs[3, 0:3])
    ax_tmean_strip_ob = fig.add_subplot(gs[3, 3])
    ax_mf = fig.add_subplot(gs[4, 0])
    ax_mo = fig.add_subplot(gs[4, 1])
    ax_mdiff = fig.add_subplot(gs[4, 2])

    for ax, img, title in (
        (ax_fs, pred_img, "Foresight (PCA RGB)"),
        (ax_or, ora_img, "Oracle (PCA RGB)"),
        (ax_base, base_img, "Baseline: oracle on repeat `data` (PCA RGB)"),
    ):
        ax.imshow(img, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0)
        ax.axvline(past_frames_i - 0.5, color="cyan", linewidth=2.0, linestyle="-")
        ax.set_title(title)
        ax.set_xlabel("time")
        ax.set_ylabel("joint")
        ax.set_yticks(np.arange(num_joints))
        ax.set_yticklabels(ylabels, fontsize=6)

    im_d = ax_diff.imshow(diff_sum, aspect="auto", interpolation="nearest", cmap="magma")
    ax_diff.axvline(past_frames_i - 0.5, color="cyan", linewidth=2.0, linestyle="-")
    ax_diff.set_title(r"$\sum_d | \mathrm{pred}_{t,j,d} - \mathrm{oracle}_{t,j,d} |$")
    ax_diff.set_xlabel("time")
    ax_diff.set_ylabel("joint")
    ax_diff.set_yticks(np.arange(num_joints))
    ax_diff.set_yticklabels(ylabels, fontsize=6)
    fig.colorbar(im_d, ax=ax_diff, fraction=0.025, pad=0.01)

    im_strip = ax_tmean_strip.imshow(
        raw_tmean_l1.reshape(num_joints, 1),
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
    )
    ax_tmean_strip.set_title(
        f"Per-joint L1 on time-{ttag} embeddings\n"
        r"$\sum_d |\mathrm{pred}^{(\mathrm{agg})}_{j,d}-\mathrm{oracle}^{(\mathrm{agg})}_{j,d}|$"
        + f"\n(agg = {ttag} over time)",
        fontsize=9,
    )
    ax_tmean_strip.set_xlabel("")
    ax_tmean_strip.set_xticks([0])
    ax_tmean_strip.set_xticklabels(["J×1"], fontsize=7)
    ax_tmean_strip.set_yticks(np.arange(num_joints))
    ax_tmean_strip.set_yticklabels([])
    ax_tmean_strip.set_xlim(-0.5, 0.5)
    fig.colorbar(im_strip, ax=ax_tmean_strip, fraction=0.22, pad=0.06)

    im_d_ob = ax_diff_ob.imshow(
        diff_sum_ob, aspect="auto", interpolation="nearest", cmap="magma"
    )
    ax_diff_ob.axvline(past_frames_i - 0.5, color="cyan", linewidth=2.0, linestyle="-")
    ax_diff_ob.set_title(
        r"$\sum_d | \mathrm{oracle}_{t,j,d} - \mathrm{baseline}_{t,j,d} |$"
    )
    ax_diff_ob.set_xlabel("time")
    ax_diff_ob.set_ylabel("joint")
    ax_diff_ob.set_yticks(np.arange(num_joints))
    ax_diff_ob.set_yticklabels(ylabels, fontsize=6)
    fig.colorbar(im_d_ob, ax=ax_diff_ob, fraction=0.025, pad=0.01)

    im_strip_ob = ax_tmean_strip_ob.imshow(
        raw_tmean_l1_ob.reshape(num_joints, 1),
        aspect="auto",
        interpolation="nearest",
        cmap="magma",
    )
    ax_tmean_strip_ob.set_title(
        f"Oracle vs baseline: per-joint L1 on time-{ttag} embeddings\n"
        r"$\sum_d |\mathrm{oracle}^{(\mathrm{agg})}_{j,d}-\mathrm{baseline}^{(\mathrm{agg})}_{j,d}|$"
        + f"\n(agg = {ttag} over time)",
        fontsize=9,
    )
    ax_tmean_strip_ob.set_xlabel("")
    ax_tmean_strip_ob.set_xticks([0])
    ax_tmean_strip_ob.set_xticklabels(["J×1"], fontsize=7)
    ax_tmean_strip_ob.set_yticks(np.arange(num_joints))
    ax_tmean_strip_ob.set_yticklabels([])
    ax_tmean_strip_ob.set_xlim(-0.5, 0.5)
    fig.colorbar(im_strip_ob, ax=ax_tmean_strip_ob, fraction=0.22, pad=0.06)

    im_mf = ax_mf.imshow(
        pred_mean_pc_n, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0
    )
    ax_mf.set_title(f"Time-{ttag} foresight → PCA (J×{k_pc}, split-fit)")
    ax_mf.set_xlabel("component")
    ax_mf.set_ylabel("joint")
    ax_mf.set_xticks(np.arange(k_pc))
    ax_mf.set_xticklabels([f"PC{i}" for i in range(k_pc)], fontsize=7, rotation=35, ha="right")
    ax_mf.set_yticks(np.arange(num_joints))
    ax_mf.set_yticklabels(ylabels, fontsize=6)
    fig.colorbar(im_mf, ax=ax_mf, fraction=0.046, pad=0.02)

    im_mo = ax_mo.imshow(
        ora_mean_pc_n, aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0
    )
    ax_mo.set_title(f"Time-{ttag} oracle → PCA (J×{k_pc}, split-fit)")
    ax_mo.set_xlabel("component")
    ax_mo.set_ylabel("joint")
    ax_mo.set_xticks(np.arange(k_pc))
    ax_mo.set_xticklabels([f"PC{i}" for i in range(k_pc)], fontsize=7, rotation=35, ha="right")
    ax_mo.set_yticks(np.arange(num_joints))
    ax_mo.set_yticklabels(ylabels, fontsize=6)
    fig.colorbar(im_mo, ax=ax_mo, fraction=0.046, pad=0.02)

    im_md = ax_mdiff.imshow(
        diff_mean_pc,
        aspect="auto",
        interpolation="nearest",
        cmap="coolwarm",
        vmin=-v_pc,
        vmax=v_pc,
    )
    ax_mdiff.set_title(f"Time-{ttag} PCA score: foresight − oracle")
    ax_mdiff.set_xlabel("component")
    ax_mdiff.set_ylabel("joint")
    ax_mdiff.set_xticks(np.arange(k_pc))
    ax_mdiff.set_xticklabels([f"PC{i}" for i in range(k_pc)], fontsize=7, rotation=35, ha="right")
    ax_mdiff.set_yticks(np.arange(num_joints))
    ax_mdiff.set_yticklabels(ylabels, fontsize=6)
    fig.colorbar(im_md, ax=ax_mdiff, fraction=0.046, pad=0.02)

    fig.suptitle(
        f"sample idx{ds_idx:05d}  ·  view m{view_m}",
        fontsize=12,
        fontweight="semibold",
        y=1.002,
    )

    fig.savefig(path, dpi=SUMMARY_FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


@torch.no_grad()
def collect_split(
    foresight: nn.Module,
    oracle: nn.Module,
    loader: DataLoader,
    dataset_indices: list[int],
    device: torch.device,
    amp_settings: dict,
    interm_layers_config: dict,
    seq_len: int,
    num_joints: int,
    dim_rep: int,
) -> list[
    tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        int,
        np.ndarray,
        np.ndarray,
        int,
    ]
]:
    """
    Returns one row per (dataset clip, skeleton view): each of M views is a separate sample
    (no averaging over M). Tuple adds raw skeleton volumes (C,T,V,M) numpy for this clip,
    plus ``past_frames`` from ``replace_mask`` (observe-ratio split):
    (pred, oracle, label, dataset_index, view_index, data_partial, data_org, past_frames).
    """
    rows: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
            int,
            np.ndarray,
            np.ndarray,
            int,
        ]
    ] = []
    foresight.eval()
    oracle.eval()
    for batch_i, batch in enumerate(loader):
        ds_idx = dataset_indices[batch_i]
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            raise NotImplementedError(
                "use_shortcut_dataset batches are not supported in foresight_analysis.py"
            )
        (
            jt,
            js,
            bt,
            bs,
            mt,
            ms,
            data,
            jt_org,
            js_org,
            bt_org,
            bs_org,
            mt_org,
            ms_org,
            data_org,
            replace_mask,
            label,
        ) = batch
        bsz = label.shape[0]
        assert bsz == 1, "Use batch_size=1 for this script"

        jt = jt.float().to(device, non_blocking=True)
        js = js.float().to(device, non_blocking=True)
        bt = bt.float().to(device, non_blocking=True)
        bs = bs.float().to(device, non_blocking=True)
        mt = mt.float().to(device, non_blocking=True)
        ms = ms.float().to(device, non_blocking=True)
        data = data.float().to(device, non_blocking=True)
        data_org = data_org.float().to(device, non_blocking=True)
        replace_mask = replace_mask.to(device, non_blocking=True).bool()

        past_frames = past_frames_from_replace_mask(replace_mask[0])

        with _autocast_ctx(amp_settings):
            data_org_bm = einops.rearrange(data_org, "B C T V M -> (B M) T V C")
            oracle_out = oracle(
                data_org_bm,
                return_intermediates=True,
                interm_layers_config=interm_layers_config,
            )
            pred_out = foresight(
                jt,
                js,
                bt,
                bs,
                mt,
                ms,
                data,
                replace_mask,
            )

        pred_views = _split_views_first_elem(pred_out, bsz)
        oracle_views = _split_views_first_elem(oracle_out, bsz)
        m_views = pred_views.shape[0]
        assert oracle_views.shape[0] == m_views
        lab_cpu = label.detach().cpu()
        data_np = data.detach().float().cpu().numpy()[0]
        data_org_np = data_org.detach().float().cpu().numpy()[0]
        for view_m in range(m_views):
            pred = pred_views[view_m]
            oracle_y = oracle_views[view_m]
            assert pred.shape[1] == num_joints == oracle_y.shape[1]
            assert pred.shape[2] == dim_rep == oracle_y.shape[2]
            assert pred.shape[0] == seq_len == oracle_y.shape[0], (
                f"pred T={pred.shape[0]} oracle T={oracle_y.shape[0]} expected seq_len={seq_len}"
            )
            rows.append(
                (pred, oracle_y, lab_cpu, ds_idx, view_m, data_np, data_org_np, past_frames)
            )

    return rows


def build_repeat_padding_foresight_dataset(cfg: dict, split: str) -> ConcatDataset:
    """
    Same ConcatDataset as foresight train/val, but every feeder dict uses
    ``partial_padding: "repeat"`` so the partial stream is full length with the
    last observed frame repeated (oracle baseline input).
    """
    assert split in ("train", "val")
    key = "foresight_train_datasets" if split == "train" else "foresight_val_datasets"
    feed_key = "train_feeder_args" if split == "train" else "test_feeder_args"
    parts: list = []
    for dc in cfg[key]:
        dc_rep = copy.deepcopy(dc)
        dc_rep[feed_key] = copy.deepcopy(dc[feed_key])
        dc_rep[feed_key]["partial_padding"] = "repeat"
        if split == "train":
            parts.append(get_foresight_training_set(dc_rep))
        else:
            parts.append(get_foresight_validation_set(dc_rep))
    return ConcatDataset(parts)


@torch.no_grad()
def collect_baseline_oracle_only(
    oracle: nn.Module,
    loader: DataLoader,
    dataset_indices: list[int],
    device: torch.device,
    amp_settings: dict,
    interm_layers_config: dict,
    seq_len: int,
    num_joints: int,
    dim_rep: int,
) -> list[tuple[torch.Tensor, np.ndarray, np.ndarray, int, int]]:
    """
    Oracle only on repeat-padded ``data`` (same clip order / indices as main loader).
    One row per view: (oracle_y_baseline (T,J,D) CPU, data_repeat (C,T,V,M), data_org, ds_idx, view_m).
    """
    rows: list[tuple[torch.Tensor, np.ndarray, np.ndarray, int, int]] = []
    oracle.eval()
    for batch_i, batch in enumerate(loader):
        ds_idx = dataset_indices[batch_i]
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            raise NotImplementedError(
                "use_shortcut_dataset batches are not supported in foresight_analysis.py"
            )
        (
            jt,
            js,
            bt,
            bs,
            mt,
            ms,
            data,
            jt_org,
            js_org,
            bt_org,
            bs_org,
            mt_org,
            ms_org,
            data_org,
            _replace_mask,
            label,
        ) = batch
        bsz = label.shape[0]
        assert bsz == 1, "Use batch_size=1 for this script"

        data = data.float().to(device, non_blocking=True)
        data_org = data_org.float().to(device, non_blocking=True)

        with _autocast_ctx(amp_settings):
            data_bm = einops.rearrange(data, "B C T V M -> (B M) T V C")
            oracle_out = oracle(
                data_bm,
                return_intermediates=True,
                interm_layers_config=interm_layers_config,
            )

        oracle_views = _split_views_first_elem(oracle_out, bsz)
        m_views = oracle_views.shape[0]
        data_rep_np = data.detach().float().cpu().numpy()[0]
        data_org_np = data_org.detach().float().cpu().numpy()[0]
        for view_m in range(m_views):
            ob = oracle_views[view_m].cpu()
            assert ob.shape[1] == num_joints
            assert ob.shape[2] == dim_rep
            assert ob.shape[0] == seq_len, (
                f"baseline oracle T={ob.shape[0]} expected seq_len={seq_len}"
            )
            rows.append((ob, data_rep_np, data_org_np, ds_idx, view_m))

    return rows


def sample_indices(n_dataset: int, n_take: int, seed: int) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_dataset, generator=g)
    k = min(n_take, n_dataset)
    return perm[:k].tolist()


def parse_sample_ids(raw: str | None) -> list[int] | None:
    """Parse ``--sample-ids`` (comma-separated dataset indices into the active split)."""
    if raw is None or not str(raw).strip():
        return None
    out: list[int] = []
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    if not out:
        raise ValueError("--sample-ids must contain at least one integer")
    return sorted(set(out))


def validate_sample_ids(sample_ids: list[int], n_dataset: int, *, split_name: str) -> None:
    bad = [i for i in sample_ids if i < 0 or i >= n_dataset]
    if bad:
        raise ValueError(
            f"--sample-ids {bad} out of range for {split_name} split (valid: 0..{n_dataset - 1})"
        )


@torch.no_grad()
def run_streaming_cls_pass(
    *,
    split_name: str,
    foresight: nn.Module,
    oracle: nn.Module,
    dataset: ConcatDataset,
    repeat_dataset: ConcatDataset,
    idxs: list[int],
    device: torch.device,
    amp_settings: dict,
    interm_layers_config: dict,
    seq_len: int,
    num_joints: int,
    dim_rep: int,
    cls_models: dict[str, DownstreamFromRepr | None],
    num_class: int,
    num_workers: int,
) -> dict:
    """
    One pass over a subset of the split computing accuracy for:
    - foresight repr (pred)
    - oracle repr (oracle_y on data_org)
    - baseline repr (oracle on repeat-padded data)

    Does NOT store all representations; computes head outputs online.
    """
    loader_kw = dict(
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    loader = DataLoader(Subset(dataset, idxs), **loader_kw)
    loader_rep = DataLoader(Subset(repeat_dataset, idxs), **loader_kw)

    def _acc_init():
        return {"n": 0, "top1": 0, "top5": 0}

    stats = {
        "foresight": _acc_init(),
        "oracle": _acc_init(),
        "baseline": _acc_init(),
        "good": 0,  # foresight correct, baseline wrong
        "bad": 0,  # foresight wrong, baseline correct
    }
    pairs_good: set[tuple[int, int]] = set()
    pairs_bad: set[tuple[int, int]] = set()

    foresight.eval()
    oracle.eval()
    for batch_i, (batch, batch_rep) in enumerate(zip(loader, loader_rep)):
        ds_idx = idxs[batch_i]
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            raise NotImplementedError("use_shortcut_dataset not supported here")
        if isinstance(batch_rep, (list, tuple)) and len(batch_rep) == 3:
            raise NotImplementedError("use_shortcut_dataset not supported here")

        (
            jt,
            js,
            bt,
            bs,
            mt,
            ms,
            data,
            jt_org,
            js_org,
            bt_org,
            bs_org,
            mt_org,
            ms_org,
            data_org,
            replace_mask,
            label,
        ) = batch
        (
            _jt2,
            _js2,
            _bt2,
            _bs2,
            _mt2,
            _ms2,
            data_rep,
            _jt_org2,
            _js_org2,
            _bt_org2,
            _bs_org2,
            _mt_org2,
            _ms_org2,
            _data_org2,
            _replace_mask2,
            _label2,
        ) = batch_rep

        bsz = label.shape[0]
        assert bsz == 1
        y = int(label.view(-1)[0].item())

        jt = jt.float().to(device, non_blocking=True)
        js = js.float().to(device, non_blocking=True)
        bt = bt.float().to(device, non_blocking=True)
        bs = bs.float().to(device, non_blocking=True)
        mt = mt.float().to(device, non_blocking=True)
        ms = ms.float().to(device, non_blocking=True)
        data = data.float().to(device, non_blocking=True)
        data_org = data_org.float().to(device, non_blocking=True)
        data_rep = data_rep.float().to(device, non_blocking=True)
        replace_mask = replace_mask.to(device, non_blocking=True).bool()

        with _autocast_ctx(amp_settings):
            # oracle on data_org
            data_org_bm = einops.rearrange(data_org, "B C T V M -> (B M) T V C")
            oracle_out = oracle(
                data_org_bm,
                return_intermediates=True,
                interm_layers_config=interm_layers_config,
            )
            # oracle baseline on repeat data
            data_rep_bm = einops.rearrange(data_rep, "B C T V M -> (B M) T V C")
            oracle_rep_out = oracle(
                data_rep_bm,
                return_intermediates=True,
                interm_layers_config=interm_layers_config,
            )
            # foresight
            pred_out = foresight(
                jt,
                js,
                bt,
                bs,
                mt,
                ms,
                data,
                replace_mask,
            )

        pred_views = _split_views_first_elem(pred_out, bsz)
        oracle_views = _split_views_first_elem(oracle_out, bsz)
        base_views = _split_views_first_elem(oracle_rep_out, bsz)
        m_views = pred_views.shape[0]
        assert oracle_views.shape[0] == m_views == base_views.shape[0]

        assert pred_views.shape == oracle_views.shape == base_views.shape
        assert pred_views.shape[1:] == (seq_len, num_joints, dim_rep)

        # One prediction per clip: heads were trained with handle_views over M skeleton views.
        corr: dict[str, bool] = {}
        for name, views in (
            ("foresight", pred_views),
            ("oracle", oracle_views),
            ("baseline", base_views),
        ):
            logits = _classify_clip_from_views(cls_models.get(name), views)
            if logits is None:
                continue
            stats[name]["n"] += 1
            top1 = int(torch.argmax(logits).item())
            top5 = torch.topk(logits, k=min(5, num_class)).indices.tolist()
            ok1 = top1 == y
            ok5 = y in top5
            stats[name]["top1"] += int(ok1)
            stats[name]["top5"] += int(ok5)
            corr[name] = ok1

        # good/bad at clip level; tag every view-row of the clip for image filtering
        if ("foresight" in corr) and ("baseline" in corr):
            if corr["foresight"] and (not corr["baseline"]):
                stats["good"] += 1
                for vm in range(m_views):
                    pairs_good.add((ds_idx, vm))
            if (not corr["foresight"]) and corr["baseline"]:
                stats["bad"] += 1
                for vm in range(m_views):
                    pairs_bad.add((ds_idx, vm))

    def _finalize(s):
        n = max(int(s["n"]), 1)
        return {"n": int(s["n"]), "top1": float(s["top1"]) / n, "top5": float(s["top5"]) / n}

    out = {
        "split": split_name,
        "idxs": idxs,
        "acc": {k: _finalize(v) for k, v in stats.items() if k in ("foresight", "oracle", "baseline")},
        "good": int(stats["good"]),
        "bad": int(stats["bad"]),
        "pairs_good": pairs_good,
        "pairs_bad": pairs_bad,
    }
    return out


def main():
    ap = argparse.ArgumentParser(description="DSTFormer foresight embedding analysis (PCA RGB)")
    ap.add_argument("--config_path", "-cp", type=str, required=True)
    ap.add_argument("--foresight_ckpt", type=str, required=True, help="Full foresight checkpoint (.pth with 'model')")
    ap.add_argument(
        "--oracle_backbone_ckpt",
        type=str,
        required=True,
        help="DSTFormer backbone/oracle weights (same format as pretrain_foresight --pretrained)",
    )
    ap.add_argument("--out_dir", type=str, default="runs/foresight_analysis")
    ap.add_argument("--num_samples", type=int, default=16, help="Per split (train / val)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument(
        "--maxpooling",
        action="store_true",
        help="Use max over time instead of mean for time-aggregated embeddings, PCA inputs, and bar/strip stats.",
    )
    ap.add_argument(
        "--replace-past",
        action="store_true",
        help="Deprecated: ignored. Observe ratio comes from the dataset replace_mask.",
    )
    ap.add_argument(
        "--use-adapter",
        action="store_true",
        help="Use adapter in foresight (DSTformerForesight.forward).",
    )
    ap.add_argument(
        "--unique_head",
        type=str,
        default=None,
        help="Single classification head checkpoint path used for oracle/foresight/baseline representations.",
    )
    ap.add_argument("--oracle_head", type=str, default=None, help="Classification head for oracle repr.")
    ap.add_argument(
        "--foresight_head", type=str, default=None, help="Classification head for foresight repr."
    )
    ap.add_argument(
        "--baseline_head", type=str, default=None, help="Classification head for baseline repr."
    )
    ap.add_argument("--train-pass", action="store_true", help="Run streaming train-set classification pass.")
    ap.add_argument("--val-pass", action="store_true", help="Run streaming val-set classification pass.")
    ap.add_argument(
        "--good-samples",
        action="store_true",
        help="When saving images, only keep (ds_idx, view) where foresight top1 correct and baseline top1 wrong.",
    )
    ap.add_argument(
        "--bad-samples",
        action="store_true",
        help="When saving images, only keep (ds_idx, view) where foresight top1 wrong and baseline top1 correct.",
    )
    ap.add_argument(
        "--partial-load",
        type=float,
        default=1.0,
        help="Fraction of each split to scan during --train-pass/--val-pass (0<frac<=1). "
        "Ignored when --sample-ids is set.",
    )
    ap.add_argument(
        "--sample-ids",
        type=str,
        default=None,
        help="Comma-separated dataset indices (into the val split by default) to export directly. "
        "Bypasses --partial-load and --good-samples/--bad-samples filtering. "
        "Filenames and figure titles use idx##### (same numbering).",
    )
    ap.add_argument(
        "-O",
        action="append",
        default=[],
        help="Overwrite config values (same syntax as pretrain_foresight.py / downstream_ear.py).",
    )
    args = ap.parse_args()
    sample_ids = parse_sample_ids(args.sample_ids)

    cfg = read_yaml(args.config_path)
    apply_config_overwrites(cfg, args.O)
    assert cfg.get("backbone") == "DSTFormer", "This script only supports backbone: DSTFormer"
    if cfg.get("use_shortcut_dataset"):
        raise NotImplementedError("Set use_shortcut_dataset: false for this tool.")

    normalize_foresight_feeder_observe_ratios_inplace(cfg)

    if args.use_adapter:
        cfg["foresight_args"]["fs_use_repr_adapter"] = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("Warning: CUDA not available; running on CPU may be slow.")
    print(
        "Time aggregation for PCA/strip/bar:",
        "max over time (--maxpooling)" if args.maxpooling else "mean over time",
    )
    if args.replace_past:
        print("Note: --replace-past is deprecated and ignored (feeder replace_mask controls the split).")

    encoder_args = cfg["encoder_args"]
    print("= Encoder args =")
    for key, value in encoder_args.items():
        print(f"  - {key}: {value}")
    foresight_args = cfg["foresight_args"]
    print("= Foresight args =")
    for key, value in foresight_args.items():
        print(f"  - {key}: {value}")
        
    num_joints = int(encoder_args["num_joints"])
    dim_rep = int(encoder_args["dim_rep"])
    interm_layers_config = foresight_args["fs_interm_layers_config"]

    oracle = DSTformer(**encoder_args).to(device)
    oracle_flat_sd = load_oracle_backbone_state_dict_flat(args.oracle_backbone_ckpt)
    msg_o = oracle.load_state_dict(oracle_flat_sd, strict=False)
    assert all("head" in k for k in msg_o.unexpected_keys), msg_o.unexpected_keys
    assert len(msg_o.missing_keys) == 0, msg_o.missing_keys

    recon_head = load_oracle_embedding_3d_head(oracle_flat_sd, dim_rep)
    if recon_head is not None:
        print(
            "Loaded oracle embedding→3D head (Linear dim_rep→3) for summary recon skeleton row."
        )
    else:
        print(
            "Oracle checkpoint has no head.weight/head.bias with shape (3, dim_rep); "
            "summary figure uses 2D skeleton row only."
        )
        raise ValueError("Oracle checkpoint has no head.weight/head.bias with shape (3, dim_rep)")

    bb_learnable_future_masks = bool(cfg.get("bb_learnable_future_masks", False))
    foresight = DSTformerForesight(
        backbone=DSTformer(
            **encoder_args,
            bb_learnable_future_masks=bb_learnable_future_masks,
        ),
        modality=cfg["modality"],
        **foresight_args,
    ).to(device)
    load_foresight_module(foresight, args.foresight_ckpt)

    seq_len = resolve_seq_len(cfg, foresight_args, foresight)
    print("Sequence length T (embeddings):", seq_len)

    amp_settings = _resolve_amp_settings()

    # Optional classifier heads (fc only) to classify from extracted representations.
    head_args = cfg.get("head_args")
    if args.unique_head or args.oracle_head or args.foresight_head or args.baseline_head:
        if head_args is None:
            raise KeyError(
                "Requested classification heads, but config has no `head_args` "
                "(needed for handle_time/handle_views/num_class)."
            )
    if head_args is not None:
        print("= Head args =")
        for key, value in head_args.items():
            print(f"  - {key}: {value}")

    cls_handle_time = (head_args or {}).get("handle_time", "avg")
    cls_handle_views = (head_args or {}).get("handle_views", "avg")
    cls_num_class = int(
        (head_args or {}).get("num_class")
        or cfg.get("encoder_args", {}).get("num_class", 60)
    )
    
    print("= Classifier args =")
    print(f"  - handle_time: {cls_handle_time}")
    print(f"  - handle_views: {cls_handle_views}")
    print(f"  - num_class: {cls_num_class}")


    def _short_name(s: str, *, keep_last: int = 30, max_len: int = 40) -> str:
        s = str(s)
        return s if len(s) <= max_len else ("…" + s[-keep_last:])

    head_paths = {
        "oracle": args.unique_head or args.oracle_head,
        "foresight": args.unique_head or args.foresight_head,
        "baseline": args.unique_head or args.baseline_head,
    }
    head_basenames = {k: (_short_name(Path(p).name) if p else None) for k, p in head_paths.items()}

    # Linear heads expect J*D after view+time aggregation (handle_views avg/max over M=2, then time).
    cls_in_features = int(num_joints * dim_rep)
    cls_fc: dict[str, nn.Linear | None] = {}
    cls_top1: dict[str, float | None] = {}
    for k, p in head_paths.items():
        if not p:
            cls_fc[k] = None
            cls_top1[k] = None
            continue
        fc_k, top1_k = load_linear_fc_from_checkpoint(
            p, in_features=cls_in_features, out_features=cls_num_class
        )
        cls_fc[k] = fc_k
        cls_top1[k] = top1_k
        if top1_k is None:
            print(f"Loaded head {k}: {_short_name(Path(p).name)} (top1: n/a)")
        else:
            print(f"Loaded head {k}: {_short_name(Path(p).name)} (top1: {top1_k:.3f})")
    cls_models = {
        k: (
            DownstreamFromRepr(v, handle_views=cls_handle_views, handle_time=cls_handle_time).to(device)
            if v is not None
            else None
        )
        for k, v in cls_fc.items()
    }
    
    # Decide which splits to load/process.
    # - If no pass flags are set, we keep the original behavior: process both train and val for image export.
    # - If any pass flag is set, we only process the explicitly requested split(s) to avoid wasted dataset loads.
    # - --sample-ids exports explicit val indices (or train when --train-pass without --val-pass).
    pass_mode = bool(args.train_pass or args.val_pass)
    do_train = (not pass_mode) or bool(args.train_pass)
    do_val = (not pass_mode) or bool(args.val_pass)
    if sample_ids is not None:
        if args.train_pass and not args.val_pass:
            do_train, do_val = True, False
        else:
            do_train, do_val = False, True
        print(f"Using --sample-ids ({len(sample_ids)} clips): {sample_ids}")
        if args.good_samples or args.bad_samples:
            print("Note: --sample-ids overrides --good-samples/--bad-samples filtering.")

    if do_train:
        print("= Foresight train datasets =")
        for dc in cfg["foresight_train_datasets"]:
            print(f"  - {dc['name']}")
            for key, value in dc["train_feeder_args"].items():
                print(f"    - {key}: {value}")
    if do_val:
        print("= Foresight val datasets =")
        for dc in cfg["foresight_val_datasets"]:
            print(f"  - {dc['name']}")
            for key, value in dc["test_feeder_args"].items():
                print(f"    - {key}: {value}")

    train_ds = train_repeat_ds = None
    val_ds = val_repeat_ds = None
    if do_train:
        train_ds = ConcatDataset(
            [get_foresight_training_set(dc) for dc in cfg["foresight_train_datasets"]]
        )
        train_repeat_ds = build_repeat_padding_foresight_dataset(cfg, "train")
    if do_val:
        val_ds = ConcatDataset(
            [get_foresight_validation_set(dc) for dc in cfg["foresight_val_datasets"]]
        )
        val_repeat_ds = build_repeat_padding_foresight_dataset(cfg, "val")

    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    foresight_ckpt_basename = _short_name(Path(args.foresight_ckpt).name)
    oracle_ckpt_basename = _short_name(Path(args.oracle_backbone_ckpt).name)

    loader_kw = dict(
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    # Optional streaming pass metrics + eligible sample sets.
    if (
        sample_ids is None
        and (args.good_samples or args.bad_samples)
        and (not args.train_pass and not args.val_pass)
    ):
        # Default to val pass when user asks for good/bad filtering.
        args.val_pass = True

    if args.partial_load <= 0.0 or args.partial_load > 1.0:
        raise ValueError(f"--partial-load must be in (0,1], got {args.partial_load}")

    pass_results: dict[str, dict] = {}
    if args.train_pass or args.val_pass:
        if not any(cls_models.values()):
            raise ValueError(
                "--train-pass/--val-pass require classification heads. Provide --unique_head "
                "or per-representation heads."
            )
        split_specs = []
        if args.train_pass:
            split_specs.append(("train", train_ds, train_repeat_ds, 0))
        if args.val_pass:
            split_specs.append(("val", val_ds, val_repeat_ds, 1_000_003))
        for split_name, dataset, repeat_dataset, seed_off in split_specs:
            assert dataset is not None and repeat_dataset is not None
            if (split_name == "train" and not args.train_pass) or (
                split_name == "val" and not args.val_pass
            ):
                continue
            if sample_ids is not None:
                validate_sample_ids(sample_ids, len(dataset), split_name=split_name)
                idxs_pass = list(sample_ids)
            else:
                n_take = max(1, int(round(len(dataset) * float(args.partial_load))))
                idxs_pass = sorted(sample_indices(len(dataset), n_take, args.seed + seed_off + 777))
            res = run_streaming_cls_pass(
                split_name=split_name,
                foresight=foresight,
                oracle=oracle,
                dataset=dataset,
                repeat_dataset=repeat_dataset,
                idxs=idxs_pass,
                device=device,
                amp_settings=amp_settings,
                interm_layers_config=interm_layers_config,
                seq_len=seq_len,
                num_joints=num_joints,
                dim_rep=dim_rep,
                cls_models=cls_models,
                num_class=cls_num_class,
                num_workers=args.num_workers,
            )
            pass_results[split_name] = res
            print(f"== {split_name} pass on {len(idxs_pass)}/{len(dataset)} clips ==")
            for name in ("foresight", "oracle", "baseline"):
                a = res["acc"].get(name)
                if a is None:
                    continue
                print(
                    f"  {name:9s}: top1={a['top1']*100:.2f}%  top5={a['top5']*100:.2f}%  n={a['n']}"
                )
            print(f"  good={res['good']}  bad={res['bad']}")

    split_specs = []
    if do_train:
        split_specs.append(("train", train_ds, train_repeat_ds, 0))
    if do_val:
        split_specs.append(("val", val_ds, val_repeat_ds, 1_000_003))

    for split_name, dataset, repeat_dataset, seed_off in split_specs:
        assert dataset is not None and repeat_dataset is not None
        eligible_pairs: set[tuple[int, int]] | None = None
        if sample_ids is not None:
            validate_sample_ids(sample_ids, len(dataset), split_name=split_name)
            idxs = list(sample_ids)
        elif args.good_samples or args.bad_samples:
            res = pass_results.get(split_name)
            if res is None:
                raise ValueError(
                    f"Requested --good-samples/--bad-samples, but no pass results for split {split_name}. "
                    f"Run --{split_name}-pass (or omit filtering)."
                )
            if args.good_samples and args.bad_samples:
                eligible_pairs = res["pairs_good"] | res["pairs_bad"]
            elif args.good_samples:
                eligible_pairs = res["pairs_good"]
            elif args.bad_samples:
                eligible_pairs = res["pairs_bad"]
            eligible_ds = sorted({ds for ds, _vm in eligible_pairs})
            if not eligible_ds:
                print(f"{split_name}: no eligible samples for requested filter; skipping image export.")
                continue
            # Sample clips from eligible ds indices
            idxs = sorted(sample_indices(len(eligible_ds), args.num_samples, args.seed + seed_off + 333))
            idxs = [eligible_ds[i] for i in idxs]
        else:
            idxs = sorted(sample_indices(len(dataset), args.num_samples, args.seed + seed_off))
        subset = Subset(dataset, idxs)
        loader = DataLoader(subset, **loader_kw)
        subset_repeat = Subset(repeat_dataset, idxs)
        baseline_loader = DataLoader(subset_repeat, **loader_kw)

        collected = collect_split(
            foresight,
            oracle,
            loader,
            idxs,
            device,
            amp_settings,
            interm_layers_config,
            seq_len,
            num_joints,
            dim_rep,
        )

        baseline_rows = collect_baseline_oracle_only(
            oracle,
            baseline_loader,
            idxs,
            device,
            amp_settings,
            interm_layers_config,
            seq_len,
            num_joints,
            dim_rep,
        )
        assert len(baseline_rows) == len(collected)
        for i, (cr, br) in enumerate(zip(collected, baseline_rows)):
            ds_a, vm_a = cr[3], cr[4]
            ob, _dr, _do_b, ds_b, vm_b = br
            assert (ds_a, vm_a) == (ds_b, vm_b), (i, (ds_a, vm_a), (ds_b, vm_b))

        baseline_per_row = [br[0] for br in baseline_rows]

        mean_j, w_j = fit_pca_per_joint(
            collected, num_joints, dim_rep, baseline_per_row=baseline_per_row
        )
        mean_j_tm, w_j_tm = fit_pca_per_joint_time_mean(
            collected,
            num_joints,
            dim_rep,
            k=10,
            maxpooling=args.maxpooling,
            baseline_per_row=baseline_per_row,
        )

        split_dir = out_root / split_name
        if args.good_samples and args.bad_samples:
            split_dir = split_dir / "good_and_bad"
        elif args.good_samples:
            split_dir = split_dir / "good"
        elif args.bad_samples:
            split_dir = split_dir / "bad_only"
        split_dir.mkdir(parents=True, exist_ok=True)

        # Clip-level classifier logits (avg over M views, same as downstream_ear).
        clip_cls_logits: dict[int, dict[str, torch.Tensor]] = {}
        if any(cls_models.values()):
            by_ds: dict[int, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
            for row, br in zip(collected, baseline_rows):
                pred_r, oracle_r, _lab, ds_idx, view_m, *_rest = row
                ob, *_br_rest = br
                by_ds.setdefault(ds_idx, []).append((view_m, pred_r, oracle_r, ob))
            for ds_idx, items in by_ds.items():
                items.sort(key=lambda x: x[0])
                pred_stack = torch.stack([x[1] for x in items], dim=0)
                ora_stack = torch.stack([x[2] for x in items], dim=0)
                base_stack = torch.stack([x[3] for x in items], dim=0)
                clip_cls_logits[ds_idx] = {}
                for head_name, views in (
                    ("foresight", pred_stack),
                    ("oracle", ora_stack),
                    ("baseline", base_stack),
                ):
                    logits = _classify_clip_from_views(cls_models.get(head_name), views)
                    if logits is not None:
                        clip_cls_logits[ds_idx][head_name] = logits

        for (
            pred,
            oracle_y,
            label,
            ds_idx,
            view_m,
            data_np,
            data_org_np,
            past_frames,
        ), br in zip(collected, baseline_rows):
            if eligible_pairs is not None and (ds_idx, view_m) not in eligible_pairs:
                continue
            oracle_baseline, data_repeat_np, _data_org_b, ds_b, vm_b = br
            assert (ds_idx, view_m) == (ds_b, vm_b)
            pred_raw = project_pca_per_joint(pred, mean_j, w_j)
            ora_raw = project_pca_per_joint(oracle_y, mean_j, w_j)
            base_raw = project_pca_per_joint(oracle_baseline, mean_j, w_j)
            pred_img, ora_img, base_img = normalize_triplet_global_to_01(
                pred_raw, ora_raw, base_raw
            )
            stem = f"idx{ds_idx:05d}_m{view_m}"
            # save_jt_rgb(pred_img, split_dir / f"{stem}_foresight_pca.png")
            # save_jt_rgb(ora_img, split_dir / f"{stem}_oracle_pca.png")
            # save_jt_rgb(base_img, split_dir / f"{stem}_baseline_pca.png")
            def _cls_id_to_name(cid0: int) -> str:
                return (
                    NTU_ACTION_LABELS.get(cid0 + 1)
                )

            def _format_topk(
                logits_1c: torch.Tensor, k: int = 5
            ) -> tuple[str, list[tuple[int, float, str]]]:
                probs = torch.softmax(logits_1c.view(-1), dim=0)
                v, idx = torch.topk(probs, k=min(k, probs.numel()))
                rows: list[tuple[int, float, str]] = []
                for p, i in zip(v, idx):
                    cid0 = int(i.item())
                    rows.append((cid0, float(p.item()), _cls_id_to_name(cid0)))
                main_id, main_p, main_name = rows[0]
                main = f"{main_name} ({main_id}) — {100.0 * main_p:.1f}%"
                return main, rows

            col_fs = col_or = col_base = None
            if any(cls_models.values()):
                gt_id, gt_name = format_action_label(label)
                lines_common = [
                    f"sample idx{ds_idx:05d}  view m{view_m}",
                    f"GT: {gt_name} ({gt_id})",
                    f"foresight ckpt: {foresight_ckpt_basename}",
                    f"oracle ckpt: {oracle_ckpt_basename}",
                    f"Tpast={past_frames} / T={seq_len} (from replace_mask)",
                ]

                if cls_models["foresight"] is not None:
                    logits = clip_cls_logits.get(ds_idx, {}).get("foresight")
                    if logits is None:
                        logits = _classify_clip_from_views(cls_models["foresight"], pred.unsqueeze(0))
                    main, _rows = _format_topk(logits, k=5)
                    col_fs = (
                        "Foresight\n"
                        + "\n".join(lines_common)
                        + "\nPred: "
                        + main
                        + "\nTop5:\n"
                        + "\n".join([f"- {nm} ({cid}) — {100.0*p:.1f}%" for cid, p, nm in _rows])
                        + (
                            f"\nhead: {head_basenames['foresight']} (top1={cls_top1['foresight']:.3f})"
                            if cls_top1["foresight"] is not None
                            else f"\nhead: {head_basenames['foresight']} (top1=n/a)"
                        )
                    )
                else:
                    col_fs = "Foresight\n" + "\n".join(lines_common)

                if cls_models["oracle"] is not None:
                    logits = clip_cls_logits.get(ds_idx, {}).get("oracle")
                    if logits is None:
                        logits = _classify_clip_from_views(cls_models["oracle"], oracle_y.unsqueeze(0))
                    main, _rows = _format_topk(logits, k=5)
                    col_or = (
                        "Oracle\n"
                        + "\n".join(lines_common)
                        + "\nPred: "
                        + main
                        + "\nTop5:\n"
                        + "\n".join([f"- {nm} ({cid}) — {100.0*p:.1f}%" for cid, p, nm in _rows])
                        + (
                            f"\nhead: {head_basenames['oracle']} (top1={cls_top1['oracle']:.3f})"
                            if cls_top1["oracle"] is not None
                            else f"\nhead: {head_basenames['oracle']} (top1=n/a)"
                        )
                    )
                else:
                    col_or = "Oracle\n" + "\n".join(lines_common)

                if cls_models["baseline"] is not None:
                    logits = clip_cls_logits.get(ds_idx, {}).get("baseline")
                    if logits is None:
                        logits = _classify_clip_from_views(
                            cls_models["baseline"], oracle_baseline.unsqueeze(0)
                        )
                    main, _rows = _format_topk(logits, k=5)
                    col_base = (
                        "Baseline\n"
                        + "\n".join(lines_common)
                        + "\nPred: "
                        + main
                        + "\nTop5:\n"
                        + "\n".join([f"- {nm} ({cid}) — {100.0*p:.1f}%" for cid, p, nm in _rows])
                        + (
                            f"\nhead: {head_basenames['baseline']} (top1={cls_top1['baseline']:.3f})"
                            if cls_top1["baseline"] is not None
                            else f"\nhead: {head_basenames['baseline']} (top1=n/a)"
                        )
                    )
                else:
                    col_base = "Baseline\n" + "\n".join(lines_common)

            save_summary_figure(
                pred,
                oracle_y,
                mean_j,
                w_j,
                mean_j_tm,
                w_j_tm,
                pred_img,
                ora_img,
                past_frames,
                seq_len,
                data_np,
                data_org_np,
                label,
                ds_idx,
                view_m,
                split_dir / f"{stem}_summary.png",
                num_joints,
                maxpooling=args.maxpooling,
                oracle_baseline=oracle_baseline,
                base_img=base_img,
                data_repeat_np=data_repeat_np,
                foresight_ckpt_basename=foresight_ckpt_basename,
                oracle_ckpt_basename=oracle_ckpt_basename,
                recon_head=recon_head,
                col_title_fs=col_fs,
                col_title_or=col_or,
                col_title_base=col_base,
            )

        print(
            f"{split_name}: wrote {len(collected)} view-rows "
            f"({len(idxs)} clips × views) under {split_dir}"
        )


if __name__ == "__main__":
    main()
