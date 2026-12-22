"""Temporal block-masking helpers for APT / control experiments."""
from __future__ import annotations

import torch


def sample_block_mask(
    batch_size: int,
    seq_len: int,
    num_blocks_range,
    size_range,
    prob: float,
    device,
) -> torch.Tensor:
    """
    Sample a [B, T] boolean mask with random contiguous temporal blocks.
    True = masked / to-replace. Applied independently per sample with probability `prob`.
    """
    mask = torch.zeros(batch_size, seq_len, dtype=torch.bool, device=device)
    if prob <= 0.0 or seq_len <= 0:
        return mask

    num_blocks_min, num_blocks_max = int(num_blocks_range[0]), int(num_blocks_range[1])
    size_min, size_max = int(size_range[0]), int(size_range[1])
    if num_blocks_max < num_blocks_min:
        num_blocks_min, num_blocks_max = num_blocks_max, num_blocks_min
    if size_max < size_min:
        size_min, size_max = size_max, size_min

    for b in range(batch_size):
        if torch.rand(1, device=device).item() >= float(prob):
            continue
        n_blocks = int(torch.randint(num_blocks_min, num_blocks_max + 1, (1,), device=device).item())
        for _ in range(n_blocks):
            block_size = int(torch.randint(size_min, size_max + 1, (1,), device=device).item())
            block_size = min(max(block_size, 1), seq_len)
            start = int(torch.randint(0, seq_len - block_size + 1, (1,), device=device).item())
            mask[b, start : start + block_size] = True
    return mask


def combine_replace_mask(base_mask: torch.Tensor, block_mask: torch.Tensor, mode: str) -> torch.Tensor:
    """Combine dataset future-mask with random block mask.
    - add: OR (blocks on top of anticipatory suffix mask)
    - only: use random blocks only (ignore dataset future mask; control experiment)
    """
    mode = str(mode).lower()
    if mode == "only":
        return block_mask
    if mode == "add":
        return base_mask | block_mask
    raise ValueError(f"Invalid fs_block_mask_mode={mode!r}. Expected 'add' or 'only'.")


def apply_temporal_repeat_fill(x: torch.Tensor, mask: torch.Tensor, time_dim: int) -> torch.Tensor:
    """
    Fill masked timesteps by repeating the last unmasked frame (causal).
    If a prefix is fully masked, fall back to the first later unmasked frame.

    x: any rank >= 2 with batch at dim 0 and time at `time_dim`
    mask: (B, T) with True = masked
    """
    if mask.dtype != torch.bool:
        mask = mask.bool()
    assert mask.dim() == 2, f"mask must be (B, T), got {tuple(mask.shape)}"
    B, T = mask.shape
    assert x.shape[0] == B, f"batch mismatch: x={tuple(x.shape)} mask={tuple(mask.shape)}"
    assert x.shape[time_dim] == T, f"time mismatch: x={tuple(x.shape)} time_dim={time_dim} T={T}"

    if not mask.any():
        return x

    # Work with time at dim 1: (B, T, ...)
    if time_dim != 1:
        x_bt = x.transpose(1, time_dim)
    else:
        x_bt = x

    valid = ~mask
    idx = torch.arange(T, device=x.device).view(1, T).expand(B, -1)
    # Causal: last valid index (<= t); -1 if none yet
    idx_or_neg = torch.where(valid, idx, torch.full_like(idx, -1))
    last_valid, _ = torch.cummax(idx_or_neg, dim=1)
    # Forward: first valid index (>= t); T if none
    idx_or_t = torch.where(valid, idx, torch.full_like(idx, T))
    first_valid = T - 1 - torch.cummax(torch.flip(T - 1 - idx_or_t, dims=[1]), dim=1)[0].flip(dims=[1])
    first_valid = first_valid.clamp(0, T - 1)

    gather_idx = torch.where(last_valid >= 0, last_valid, first_valid)
    # Expand gather index to match x_bt trailing dims
    view_shape = (B, T) + (1,) * (x_bt.dim() - 2)
    gather_exp = gather_idx.view(view_shape).expand_as(x_bt)
    filled = torch.gather(x_bt, 1, gather_exp)
    mask_exp = mask.view(view_shape).expand_as(x_bt)
    out = torch.where(mask_exp, filled, x_bt)

    if time_dim != 1:
        out = out.transpose(1, time_dim)
    return out
