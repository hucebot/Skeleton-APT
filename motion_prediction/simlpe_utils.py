"""Shared siMLPe (17-joint) helpers for motion_prediction scripts."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from easydict import EasyDict

ROOT = Path(__file__).resolve().parents[1]
SIMLPE_EXP_DIR = ROOT / "external" / "simlpe" / "exps" / "baseline_h36m"


def get_dct_matrix(n: int):
    import numpy as np

    dct_m = np.eye(n)
    for k in range(n):
        for i in range(n):
            w = np.sqrt(2 / n)
            if k == 0:
                w = np.sqrt(1 / n)
            dct_m[k, i] = w * np.cos(np.pi * (i + 0.5) * k / n)
    return dct_m, np.linalg.inv(dct_m)


def load_simlpe_class():
    import importlib.util

    path = SIMLPE_EXP_DIR / "model.py"
    spec = importlib.util.spec_from_file_location("simlpe_baseline_model", path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(SIMLPE_EXP_DIR))
    spec.loader.exec_module(mod)
    return mod.siMLPe


class SimlPe17(nn.Module):
    def __init__(self, t_in: int, dim: int, num_layers: int = 48):
        super().__init__()
        SimlPeModel = load_simlpe_class()
        cfg = EasyDict(
            motion=EasyDict(
                dim=dim,
                h36m_input_length=t_in,
                h36m_input_length_dct=t_in,
            ),
            motion_mlp=EasyDict(
                hidden_dim=dim,
                seq_len=t_in,
                num_layers=num_layers,
                with_normalization=True,
                spatial_fc_only=False,
                norm_axis="spatial",
            ),
            motion_fc_in=EasyDict(temporal_fc=False),
            motion_fc_out=EasyDict(temporal_fc=False),
        )
        self.net = SimlPeModel(cfg)
        self.t_in = t_in
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
