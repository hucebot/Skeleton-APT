#!/usr/bin/env python3
"""
Train 17-joint siMLPe on extracted npz data (gt or oracle variant).

Run:
  python motion_prediction/train_simlpe17.py -cp motion_prediction/simlpe_train.yaml --variant gt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motion_prediction.downstream_mp import apply_config_overwrites, read_yaml
from motion_prediction.simlpe_utils import SimlPe17, get_dct_matrix


def train_epoch(
    model,
    loader,
    optimizer,
    dct_m,
    idct_m,
    t_out: int,
    num_joints: int,
    deriv_input: bool,
    deriv_output: bool,
    use_relative_loss: bool,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for motion_input, motion_target in loader:
        motion_input = motion_input.to(device)
        motion_target = motion_target[:, :t_out].to(device)
        b = motion_input.shape[0]

        if deriv_input:
            x = torch.matmul(dct_m, motion_input)
        else:
            x = motion_input
        pred = model(x)
        pred = torch.matmul(idct_m, pred)
        if deriv_output:
            pred = pred[:, :t_out] + motion_input[:, -1:, :]
        else:
            pred = pred[:, :t_out]

        pred_flat = pred.reshape(b * t_out, num_joints, 3)
        tgt_flat = motion_target.reshape(b * t_out, num_joints, 3)
        loss = torch.mean(torch.norm(pred_flat - tgt_flat, dim=2))

        if use_relative_loss:
            dp = pred[:, 1:] - pred[:, :-1]
            dg = motion_target[:, 1:] - motion_target[:, :-1]
            loss = loss + torch.mean(torch.norm(dp - dg, dim=2))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * b
        n += b
    return total_loss / max(n, 1)


@torch.no_grad()
def rollout_future(
    model,
    motion_input,
    dct_m,
    idct_m,
    rollout_horizon: int,
    step: int,
    deriv_input: bool,
    deriv_output: bool,
) -> torch.Tensor:
    outputs = []
    motion = motion_input
    remaining = rollout_horizon
    while remaining > 0:
        cur_step = min(step, remaining)
        if deriv_input:
            x = torch.matmul(dct_m, motion)
        else:
            x = motion
        pred = model(x)
        pred = torch.matmul(idct_m, pred)
        if deriv_output:
            pred = pred[:, :cur_step] + motion[:, -1:, :]
        else:
            pred = pred[:, :cur_step]
        outputs.append(pred)
        motion = torch.cat([motion[:, cur_step:], pred], dim=1)
        remaining -= cur_step
    return torch.cat(outputs, dim=1)[:, :rollout_horizon]


@torch.no_grad()
def eval_mpjpe_mm(
    model,
    loader,
    dct_m,
    idct_m,
    rollout_horizon: int,
    step: int,
    num_joints: int,
    deriv_input: bool,
    deriv_output: bool,
    device: torch.device,
    horizons: list[int],
) -> dict[int, float]:
    model.eval()
    sums = {h: 0.0 for h in horizons}
    n = 0
    for motion_input, motion_target in loader:
        motion_input = motion_input.to(device)
        motion_target = motion_target.to(device)
        b = motion_input.shape[0]
        pred = rollout_future(
            model,
            motion_input,
            dct_m,
            idct_m,
            rollout_horizon=rollout_horizon,
            step=step,
            deriv_input=deriv_input,
            deriv_output=deriv_output,
        )

        for h in horizons:
            idx = h - 1
            p = pred[:, idx].reshape(b, num_joints, 3)
            g = motion_target[:, idx].reshape(b, num_joints, 3)
            err = torch.norm(p - g, dim=2).mean(dim=1) * 1000.0
            sums[h] += err.sum().item()
        n += b
    return {h: sums[h] / max(n, 1) for h in horizons}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-cp", "--config_path", default="motion_prediction/simlpe_train.yaml")
    ap.add_argument("--variant", choices=["gt", "oracle"], required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("-O", action="append", default=[])
    args = ap.parse_args()

    cfg = read_yaml(args.config_path)
    apply_config_overwrites(cfg, args.O)

    t_in = int(cfg["simlpe_t_in"])
    t_out = int(cfg.get("simlpe_train_target_length", 10))
    rollout_horizon = int(cfg["simlpe_target_length"])
    num_joints = int(cfg["num_joints"])
    dim = num_joints * 3
    simlpe_args = cfg["simlpe_args"]
    train_cfg = cfg["train"]
    epochs = args.epochs or int(train_cfg["epochs"])
    horizons = list(cfg["horizons"])

    data_dir = Path(cfg["output_dir"]) / args.variant
    train_npz = np.load(data_dir / "train.npz")
    test_npz = np.load(data_dir / "test.npz")
    print(f"Train N={train_npz['input'].shape[0]}  Test N={test_npz['input'].shape[0]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(train_npz["input"]),
            torch.from_numpy(train_npz["target"]),
        ),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(train_cfg["num_workers"]),
        drop_last=True,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(test_npz["input"]),
            torch.from_numpy(test_npz["target"]),
        ),
        batch_size=int(train_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(train_cfg["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    dct_m, idct_m = get_dct_matrix(t_in)
    dct_m = torch.tensor(dct_m, dtype=torch.float32, device=device).unsqueeze(0)
    idct_m = torch.tensor(idct_m, dtype=torch.float32, device=device).unsqueeze(0)

    model = SimlPe17(t_in, dim, simlpe_args.get("num_layers", 48)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    ckpt_dir = Path("motion_prediction/checkpoints") / args.variant
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_kw = dict(
        dct_m=dct_m,
        idct_m=idct_m,
        t_out=t_out,
        num_joints=num_joints,
        deriv_input=simlpe_args.get("deriv_input", True),
        deriv_output=simlpe_args.get("deriv_output", True),
        use_relative_loss=simlpe_args.get("use_relative_loss", True),
        device=device,
    )
    eval_kw = dict(
        dct_m=dct_m,
        idct_m=idct_m,
        rollout_horizon=rollout_horizon,
        step=t_out,
        num_joints=num_joints,
        deriv_input=simlpe_args.get("deriv_input", True),
        deriv_output=simlpe_args.get("deriv_output", True),
        device=device,
    )

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, **train_kw)
        mpjpe = eval_mpjpe_mm(model, test_loader, horizons=horizons, **eval_kw)
        mpjpe_str = "  ".join(f"{h}f={mpjpe[h]:.1f}mm" for h in horizons)
        print(f"Epoch {epoch}/{epochs}  train_loss={loss:.5f}  test_mpjpe: {mpjpe_str}")

    ckpt_path = ckpt_dir / f"simlpe17_{args.variant}_e{epochs}.pth"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved {ckpt_path}")


if __name__ == "__main__":
    main()
