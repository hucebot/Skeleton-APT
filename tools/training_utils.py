import contextlib
import os
from typing import List, Optional, Tuple, Union

import numpy as np
import torch

__all__ = [
    "ShortcutReprDataset",
    "FakeLogger",
    "AverageMeter",
    "accuracy",
    "compute_binary_auc_ap",
    "format_classification_summary",
    "binary_wandb_metrics",
    "_resolve_amp_settings",
    "_autocast_ctx",
    "_make_wandb_config",
    "remove_module_prefix",
    "add_backbone_prefix",
    "remove_backbone_prefix",
    "count_model_parameters",
]


class ShortcutReprDataset(torch.utils.data.Dataset):
    """
    Small dataset that serves precomputed (representation, label) pairs.

    Supports:
    - representations as a tensor (N, D) or a list-like of length N
    - optional reps_org (tensor (N, D) or list-like of length N)
    - __getitem__ returning (repr, label) or (repr, repr_org, label)
    """

    def __init__(
        self,
        representations: Union[torch.Tensor, list],
        labels: torch.Tensor,
        reps_org: Union[torch.Tensor, list, None] = None,
    ):
        super().__init__()
        assert labels.ndim == 1, "labels must be (N,)"

        if isinstance(representations, list):
            assert len(representations) == labels.shape[0], f"N mismatch got {len(representations)} but expected {labels.shape[0]}"
        else:
            assert representations.ndim == 2, "representations must be (N, D)"
            assert representations.shape[0] == labels.shape[0], f"N mismatch got {representations.shape[0]} but expected {labels.shape[0]}"

        if reps_org is not None:
            if isinstance(reps_org, list):
                assert len(reps_org) == labels.shape[0], f"N mismatch got {len(reps_org)} but expected {labels.shape[0]}"
            else:
                assert reps_org.ndim == 2, "reps_org must be (N, D)"
                assert reps_org.shape[0] == labels.shape[0], f"N mismatch got {reps_org.shape[0]} but expected {labels.shape[0]}"

        self.representations = representations
        self.reps_org = reps_org
        self.labels = labels

    def __len__(self):
        return int(self.labels.shape[0])

    def __getitem__(self, idx):
        if self.reps_org is not None:
            return self.representations[idx], self.reps_org[idx], self.labels[idx]
        return self.representations[idx], self.labels[idx]


class FakeLogger:
    def log(self, data):
        pass

    def define_metric(self, name, step_metric=None):
        pass

    def finish(self):
        pass


class AverageMeter(object):
    """Computes and stores the average and current value"""

    def __init__(self, name, fmt=":f"):
        self.name = name
        self.fmt = fmt
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self):
        fmtstr = "{name} {val" + self.fmt + "} ({avg" + self.fmt + "})"
        return fmtstr.format(**self.__dict__)

    def get_str(self):
        formatted_num = "{:.4f}".format(self.avg)
        return self.name + ": " + str(formatted_num) + "\t"


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.reshape(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def _binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (pos.size * neg.size))


def _binary_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score)
    y_true_sorted = y_true[order]
    tp = 0
    fp = 0
    ap = 0.0
    for yt in y_true_sorted:
        if yt == 1:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return float(ap / n_pos)


def _binary_f1(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> float:
    # Positive class = label 1, predicted positive when P(class=1) >= threshold.
    pred = (y_score >= threshold).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def _best_binary_f1(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    # Sweep unique score thresholds high-to-low; keep the max F1 and its threshold (highest thr on ties).
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or y_true.size == 0:
        return 0.0, 0.5
    order = np.argsort(-y_score, kind="mergesort")
    scores_sorted = y_score[order]
    y_true_sorted = y_true[order]
    tp = 0
    fp = 0
    best_f1 = -1.0
    best_thr = 0.5
    n = y_true_sorted.size
    for i in range(n):
        if y_true_sorted[i] == 1:
            tp += 1
        else:
            fp += 1
        if i + 1 < n and scores_sorted[i] == scores_sorted[i + 1]:
            continue
        precision = tp / (tp + fp)
        recall = tp / n_pos
        f1 = 0.0 if precision + recall == 0 else (2.0 * precision * recall / (precision + recall))
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(scores_sorted[i])
    if best_f1 < 0:
        return 0.0, 0.5
    return float(best_f1), best_thr


def compute_binary_auc_ap(
    all_outputs: List[torch.Tensor],
    all_targets: List[torch.Tensor],
) -> Tuple[float, float, float, float, float, float, float]:
    """ROC-AUC, AP, F1 at 0.25/0.5/0.75, and best F1 with its probability threshold (positive class = label 1)."""
    output = torch.cat(all_outputs, dim=0).float()
    target = torch.cat(all_targets, dim=0).long()
    probs = torch.softmax(output, dim=1)[:, 1].detach().cpu().numpy()
    labels = target.detach().cpu().numpy()
    best_f1, best_f1_thr = _best_binary_f1(labels, probs)
    return (
        _binary_auc(labels, probs),
        _binary_average_precision(labels, probs),
        _binary_f1(labels, probs, 0.25),
        _binary_f1(labels, probs, 0.5),
        _binary_f1(labels, probs, 0.75),
        best_f1,
        best_f1_thr,
    )


def format_classification_summary(
    loss: float,
    top1: float,
    top5: float,
    *,
    auc: Optional[float] = None,
    ap: Optional[float] = None,
    f1_025: Optional[float] = None,
    f1: Optional[float] = None,
    f1_075: Optional[float] = None,
    best_f1: Optional[float] = None,
    best_f1_thr: Optional[float] = None,
    prefix: str = "",
) -> str:
    msg = f"{prefix}@1 {top1:.3f} @5 {top5:.3f} - Loss: {loss:.4f}"
    if auc is not None and ap is not None:
        msg += f" - AUC {auc:.3f} - AP {ap:.3f}"
    if f1_025 is not None:
        msg += f" - F1@0.25 {f1_025:.3f}"
    if f1 is not None:
        msg += f" - F1@0.5 {f1:.3f}"
    if f1_075 is not None:
        msg += f" - F1@0.75 {f1_075:.3f}"
    if best_f1 is not None and best_f1_thr is not None:
        msg += f" - best F1 {best_f1:.3f} (thr {best_f1_thr:.3f})"
    return msg


def binary_wandb_metrics(
    auc: Optional[float],
    ap: Optional[float],
    *,
    f1_025: Optional[float] = None,
    f1: Optional[float] = None,
    f1_075: Optional[float] = None,
    best_f1: Optional[float] = None,
    best_f1_thr: Optional[float] = None,
    prefix: str = "val/epoch/",
    suffix: str = "",
) -> dict:
    if auc is None or ap is None:
        return {}
    metrics = {
        f"{prefix}auc{suffix}": float(auc),
        f"{prefix}ap{suffix}": float(ap),
    }
    if f1_025 is not None:
        metrics[f"{prefix}f1_025{suffix}"] = float(f1_025)
    if f1 is not None:
        metrics[f"{prefix}f1{suffix}"] = float(f1)
    if f1_075 is not None:
        metrics[f"{prefix}f1_075{suffix}"] = float(f1_075)
    if best_f1 is not None:
        metrics[f"{prefix}best_f1{suffix}"] = float(best_f1)
    if best_f1_thr is not None:
        metrics[f"{prefix}best_f1_thr{suffix}"] = float(best_f1_thr)
    return metrics


def _resolve_amp_settings():
    """
    Prefer bf16 when supported (fast + stable), otherwise fp16.
    Only enables AMP on CUDA.
    """
    if not torch.cuda.is_available():
        return {"enabled": False, "device_type": "cpu", "dtype": None}
    bf16_ok = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    return {"enabled": True, "device_type": "cuda", "dtype": amp_dtype}


def _autocast_ctx(amp_settings: dict):
    if not amp_settings.get("enabled", False):
        return contextlib.nullcontext()
    return torch.autocast(device_type=amp_settings["device_type"], dtype=amp_settings["dtype"])


def _make_wandb_config(args, config: dict) -> dict:
    """
    W&B config should contain **all CLI args** plus the YAML config.
    We namespace keys to avoid accidental collisions.
    """
    wandb_config = {}
    for k, v in vars(args).items():
        if k == "config":
            continue
        wandb_config[f"args/{k}"] = v
    for k, v in (config or {}).items():
        wandb_config[f"config/{k}"] = v
    wandb_config["job_id"] = os.environ.get("SLURM_JOB_ID", -1)
    wandb_config["task"] = "downstream_ear"
    return wandb_config


def remove_module_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        k = k.split("module.")[-1]
        new_state_dict[k] = v
    return new_state_dict


def add_backbone_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        k = "backbone." + k
        new_state_dict[k] = v
    return new_state_dict


def remove_backbone_prefix(state_dict):
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("backbone."):
            k = k[len("backbone.") :]
        new_state_dict[k] = v
    return new_state_dict


def count_model_parameters(model):
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        if param.requires_grad:
            trainable_params += param.numel()
        total_params += param.numel()
    return total_params, trainable_params
