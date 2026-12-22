"""
Linear head mapping backbone embeddings (dim_rep) to 3D joint positions (x, y, depth).

This mirrors the commented ``head`` on ``DSTformer`` in ``model/DSTFormer.py`` (Linear
dim_rep -> 3). Checkpoints may still contain ``head.weight`` / ``head.bias`` even when
the backbone class omits the module; load those weights here for visualization.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class OracleEmbedding3DHead(nn.Module):
    """``(T, J, D)`` or ``(N, D)`` in -> ``(..., 3)`` out."""

    def __init__(self, dim_rep: int) -> None:
        super().__init__()
        self.dim_rep = int(dim_rep)
        self.fc = nn.Linear(self.dim_rep, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(f"Expected rank >= 2, got shape {tuple(x.shape)}")
        d = x.shape[-1]
        if d != self.dim_rep:
            raise ValueError(f"Expected last dim {self.dim_rep}, got {d}")
        lead = x.shape[:-1]
        y = self.fc(x.reshape(-1, d))
        return y.reshape(*lead, 3)


def _find_head_keys(state_dict: dict[str, Any], dim_rep: int) -> tuple[str, str] | None:
    """Return (weight_key, bias_key) for a (3, dim_rep) linear head, or None."""
    preferred = ("head.weight", "head.bias")
    if preferred[0] in state_dict and preferred[1] in state_dict:
        w, b = state_dict[preferred[0]], state_dict[preferred[1]]
        if (
            isinstance(w, torch.Tensor)
            and isinstance(b, torch.Tensor)
            and w.ndim == 2
            and w.shape == (3, dim_rep)
            and b.ndim == 1
            and b.shape[0] == 3
        ):
            return preferred
    for k, w in state_dict.items():
        if not k.endswith("head.weight"):
            continue
        if not isinstance(w, torch.Tensor) or w.ndim != 2:
            continue
        if w.shape[0] != 3 or w.shape[1] != dim_rep:
            continue
        bias_key = k.removesuffix("weight") + "bias"
        b = state_dict.get(bias_key)
        if not isinstance(b, torch.Tensor) or b.ndim != 1 or b.shape[0] != 3:
            continue
        return k, bias_key
    return None


def load_oracle_embedding_3d_head(
    state_dict: dict[str, Any], dim_rep: int
) -> OracleEmbedding3DHead | None:
    """
    Build ``OracleEmbedding3DHead`` from a flat backbone state dict (e.g. after
    ``remove_module_prefix`` + ``remove_backbone_prefix``), if ``head.weight`` / ``head.bias``
    exist with shape (3, dim_rep) and (3,).
    """
    keys = _find_head_keys(state_dict, dim_rep)
    if keys is None:
        return None
    wk, bk = keys
    m = OracleEmbedding3DHead(dim_rep)
    m.fc.weight.data.copy_(state_dict[wk].to(dtype=m.fc.weight.dtype))
    m.fc.bias.data.copy_(state_dict[bk].to(dtype=m.fc.bias.dtype))
    m.eval()
    return m
