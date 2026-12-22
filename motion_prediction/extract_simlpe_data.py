#!/usr/bin/env python3
"""
Extract siMLPe training samples from H36M 243-frame clips.

Sampling (same as downstream_mp.py evaluation):
  - t_past = input_size - max(horizons)  (223 for 243-frame clips, max horizon 20)
  - input:  3D frames [t_past - T_in, t_past)
  - target: 3D frames [t_past, t_past + T_out)

Variants:
  gt     — GT 3D from pickle data_label
  oracle — DSTFormer lift on past-only 2D for siMLPe input; lift on first
           t_past + T_out 2D frames for training targets

Saves flattened (T, 51) arrays to {output_dir}/{variant}/{split}.npz

Run:
  python motion_prediction/extract_simlpe_data.py -cp motion_prediction/simlpe_train.yaml --variant gt
  python motion_prediction/extract_simlpe_data.py -cp motion_prediction/simlpe_train.yaml --variant oracle
"""
from __future__ import annotations

import argparse
import copy
import glob
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dataset import get_foresight_training_set, get_foresight_validation_set
from model.DSTFormer import DSTformer
from model.oracle_embedding_3d_head import load_oracle_embedding_3d_head
from motion_prediction.downstream_mp import (
    apply_config_overwrites,
    ctvm_prefix,
    eval_t_past,
    lift_oracle_xyz_batch,
    load_oracle_backbone_state_dict_flat,
    read_yaml,
    simlpe_input_slice,
    simlpe_target_slice,
)
from tools.training_utils import _resolve_amp_settings


def slice_sample(seq_tj3: np.ndarray, t_past: int, t_in: int, t_out: int) -> tuple[np.ndarray, np.ndarray]:
    """seq: (T, J, 3) -> input (t_in, J*3), target (t_out, J*3)."""
    start = t_past - t_in
    end = t_past + t_out
    assert start >= 0 and end <= seq_tj3.shape[0], (
        f"Need T>={end}, got {seq_tj3.shape[0]}"
    )
    inp = seq_tj3[start:t_past].reshape(t_in, -1)
    tgt = seq_tj3[t_past:end].reshape(t_out, -1)
    return inp.astype(np.float32), tgt.astype(np.float32)


def extract_gt_split(
    split: str,
    data_root: str,
    t_past: int,
    t_in: int,
    t_out: int,
    partial_load: float,
) -> tuple[np.ndarray, np.ndarray]:
    folder = os.path.join(data_root, "H36M-SH", split)
    files = sorted(glob.glob(os.path.join(folder, "*.pkl")))
    n = max(1, int(len(files) * partial_load))
    files = files[:n]

    inputs, targets = [], []
    for fp in files:
        with open(fp, "rb") as f:
            d = pickle.load(f)
        gt = np.asarray(d["data_label"], dtype=np.float32)
        if gt.shape[0] < t_past + t_out:
            continue
        inp, tgt = slice_sample(gt, t_past, t_in, t_out)
        inputs.append(inp)
        targets.append(tgt)

    return np.stack(inputs), np.stack(targets)


@torch.no_grad()
def extract_oracle_split(
    split: str,
    cfg: dict,
    device: torch.device,
    t_past: int,
    t_in: int,
    t_out: int,
    partial_load: float,
    batch_size: int,
    num_workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    ds_cfg = {
        "name": "h36m_mb",
        "train_feeder_args" if split == "train" else "test_feeder_args": {
            "split": split,
            "version": "2d",
            "data_root": cfg["data_root"],
            **cfg["extract_feeder_args"],
            "partial_load": partial_load,
        },
    }
    if split == "train":
        dataset = get_foresight_training_set(ds_cfg)
    else:
        dataset = get_foresight_validation_set(ds_cfg)

    encoder_args = cfg["encoder_args"]
    oracle_sd = load_oracle_backbone_state_dict_flat(cfg["oracle_backbone_ckpt"])
    oracle = DSTformer(**encoder_args).to(device)
    oracle.load_state_dict(oracle_sd, strict=False)
    oracle.eval()
    head = load_oracle_embedding_3d_head(oracle_sd, int(encoder_args["dim_rep"]))
    head.to(device).eval()

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    amp = _resolve_amp_settings()
    amp["enabled"] = False  # keep oracle 3D in float32 for numpy export

    inputs, targets = [], []
    t_tgt_end = t_past + t_out
    for batch in loader:
        data_org = batch[13].float().to(device)
        bsz = batch[15].shape[0]

        past_list, tgt_list = [], []
        for b in range(bsz):
            org_np = data_org[b].detach().float().cpu().numpy()
            past_list.append(torch.from_numpy(ctvm_prefix(org_np, t_past)).unsqueeze(0))
            tgt_list.append(torch.from_numpy(ctvm_prefix(org_np, t_tgt_end)).unsqueeze(0))
        data_past = torch.cat(past_list, dim=0)
        data_for_tgt = torch.cat(tgt_list, dim=0)

        xyz_past = lift_oracle_xyz_batch(oracle, head, data_past, device, amp)
        xyz_tgt = lift_oracle_xyz_batch(oracle, head, data_for_tgt, device, amp)

        m = xyz_past.shape[0] // bsz
        for b in range(bsz):
            seq_past = xyz_past[b * m]
            seq_tgt = xyz_tgt[b * m]
            if seq_past.shape[0] < t_past or seq_tgt.shape[0] < t_tgt_end:
                continue
            inputs.append(simlpe_input_slice(seq_past, t_past, t_in))
            targets.append(simlpe_target_slice(seq_tgt, t_past, t_out))

    return np.stack(inputs), np.stack(targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-cp", "--config_path", default="motion_prediction/simlpe_train.yaml")
    ap.add_argument("--variant", choices=["gt", "oracle", "both"], required=True)
    ap.add_argument("--split", choices=["train", "test", "both"], default="both")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("-O", action="append", default=[])
    args = ap.parse_args()

    cfg = read_yaml(args.config_path)
    apply_config_overwrites(cfg, args.O)

    t_past = eval_t_past(cfg)
    t_in = int(cfg["simlpe_t_in"])
    t_out = int(cfg["simlpe_target_length"])
    out_root = Path(cfg["output_dir"])
    partial = float(cfg["extract_feeder_args"]["partial_load"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} | t_past={t_past} t_in={t_in} t_out={t_out} | partial_load={partial}")

    variants = ["gt", "oracle"] if args.variant == "both" else [args.variant]
    splits = ["train", "test"] if args.split == "both" else [args.split]

    for variant in variants:
        vdir = out_root / variant
        vdir.mkdir(parents=True, exist_ok=True)
        for split in splits:
            print(f"Extracting {variant}/{split}...")
            if variant == "gt":
                inp, tgt = extract_gt_split(
                    split, cfg["data_root"], t_past, t_in, t_out, partial
                )
            else:
                inp, tgt = extract_oracle_split(
                    split,
                    cfg,
                    device,
                    t_past,
                    t_in,
                    t_out,
                    partial,
                    args.batch_size,
                    args.num_workers,
                )
            out_path = vdir / f"{split}.npz"
            np.savez(out_path, input=inp, target=tgt)
            print(f"  -> {out_path}  N={len(inp)}  input{inp.shape} target{tgt.shape}")


if __name__ == "__main__":
    main()
