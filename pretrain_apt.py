# # Import standard libraries
import argparse
import os
here = os.path.dirname(os.path.abspath(__file__))
from tqdm import tqdm
from collections import OrderedDict
import random
import shutil
import time
from millify import millify
from typing import Union, Tuple
import multiprocessing
import numpy as np
import einops

# Import torch libraries
import torch
import torch.multiprocessing as mp
from torch.utils.data import DataLoader
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset
from timm.scheduler.scheduler import Scheduler
from torch.optim.lr_scheduler import LRScheduler
from timm.scheduler.cosine_lr import CosineLRScheduler
from torch.optim.lr_scheduler import ExponentialLR, MultiStepLR

from tools.parser_apt import parse_args
from dataset import get_foresight_training_set, get_foresight_validation_set, get_finetune_validation_set

from model.DSTE import DSTE
from model.DSTFormer import DSTformer, DSTformerReprTo3DHead

from tools.training_utils import (
    ShortcutReprDataset,
    FakeLogger,
    AverageMeter,
    accuracy,
    binary_wandb_metrics,
    compute_binary_auc_ap,
    format_classification_summary,
    _resolve_amp_settings,
    _autocast_ctx,
    _make_wandb_config,
    remove_module_prefix,
    add_backbone_prefix,
    remove_backbone_prefix,
    count_model_parameters,
)

@torch.no_grad()
def init_shortcut_dataset_from_loader_foresight_pretrain(
    backbone: Union[DSTE, DSTformer],
    loader: torch.utils.data.DataLoader,
    amp_settings: dict | None = None,
    backbone_type: str = "DSTE",
    modality: str = "joint",
    interm_layers_config: dict = {},
):
    """
    Make a single deterministic pass over `loader` (expected shuffle=False) and
    cache for each sample its representation and label.
    """
    data_time = AverageMeter('Data', ':6.3f')
    backbone.eval()

    reps = []
    reps_org = []
    labels = []
    end = time.time()
    pbar = tqdm(enumerate(loader), total=len(loader), desc="Caching representations")
    for batch_idx, (jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, target) in pbar:
        data_time.update(time.time() - end)
        jt = jt.float().cuda(non_blocking=True)
        js = js.float().cuda(non_blocking=True)
        bt = bt.float().cuda(non_blocking=True)
        bs = bs.float().cuda(non_blocking=True)
        mt = mt.float().cuda(non_blocking=True)
        ms = ms.float().cuda(non_blocking=True)
        data = data.float().cuda(non_blocking=True)
        jt_org = jt_org.float().cuda(non_blocking=True)
        js_org = js_org.float().cuda(non_blocking=True)
        bt_org = bt_org.float().cuda(non_blocking=True)
        bs_org = bs_org.float().cuda(non_blocking=True)
        mt_org = mt_org.float().cuda(non_blocking=True)
        ms_org = ms_org.float().cuda(non_blocking=True)
        data_org = data_org.float().cuda(non_blocking=True)
        target = target.long().cuda(non_blocking=True)

        # Ask the downstream model for the pre-FC representation.
        amp_settings = amp_settings or {"enabled": False}
        with _autocast_ctx(amp_settings):
            
            if backbone_type in ("DSTFormer", "InfoGCN"):
                if backbone_type == "DSTFormer":
                    data = einops.rearrange(data, 'B C T V M -> (B M) T V C')
                    data_org = einops.rearrange(data_org, 'B C T V M -> (B M) T V C')
                
                y = backbone(data, return_intermediates=True, interm_layers_config=interm_layers_config)
                y_org = backbone(data_org, return_intermediates=True, interm_layers_config=interm_layers_config)
                
                y0 = y[0]
                y1 = y[1]
                y1 = einops.rearrange(y1, 'depth bm T J D -> bm depth T J D')
                y_org0 = y_org[0]
                y_org1 = y_org[1]
                y_org1 = einops.rearrange(y_org1, 'depth bm T J D -> bm depth T J D')
                
                batch_size = y0.size(0)
                assert(y1.shape[0] == batch_size), f"y1.shape[0] {y1.shape[0]} but expected {batch_size}"
                
                for k in range(batch_size):
                    reps.append((y0[k].detach().to("cpu"), y1[k].detach().to("cpu")))
                    reps_org.append((y_org0[k].detach().to("cpu"), y_org1[k].detach().to("cpu")))
            
            elif backbone_type == "DSTE":
                if modality == "joint":
                    y = backbone(jt, js, return_intermediates=True, interm_layers_config=interm_layers_config)
                    y_org = backbone(jt_org, js_org, return_intermediates=True, interm_layers_config=interm_layers_config)
                elif modality == "motion":
                    y = backbone(mt, ms, return_intermediates=True, interm_layers_config=interm_layers_config)
                    y_org = backbone(mt_org, ms_org, return_intermediates=True, interm_layers_config=interm_layers_config)
                elif modality == "bone":
                    y = backbone(bt, bs, return_intermediates=True, interm_layers_config=interm_layers_config)
                    y_org = backbone(bt_org, bs_org, return_intermediates=True, interm_layers_config=interm_layers_config)
                else:
                    raise ValueError(f"Invalid modality: {modality}")
                
                # print(f"DSTE y[0].shape : {y[0].shape}, y[1].shape : {y[1].shape}, y_org[0].shape : {y_org[0].shape}, y_org[1].shape : {y_org[1].shape}")
                
                # y and y_org are tuples of tensors (y_t, y_s) for DSTE, with y_t of shape (B, T, D) and y_s of shape (B, M*V, D)
                y0 = y[0] # (B, Tpast, D)
                y1 = y[1] # (B, M*V, D)
                y_org0 = y_org[0] # (B, T, D)
                y_org1 = y_org[1] # (B, M*V, D)
                batch_size = y0.size(0)
                assert(y1.shape[0] == batch_size), f"y1.shape[0] {y1.shape[0]} but expected {batch_size}"
                
                # append sample by sample
                for k in range(batch_size):
                    reps.append((y0[k].detach().to("cpu"), y1[k].detach().to("cpu")))
                    reps_org.append((y_org0[k].detach().to("cpu"), y_org1[k].detach().to("cpu")))
                    
            else:
                raise ValueError(f"Invalid backbone type: {backbone_type}")
            

        # reps.append((y[0].detach().to("cpu"), y[1].detach().to("cpu")))        
        # reps_org.append((y_org[0].detach().to("cpu"), y_org[1].detach().to("cpu")))
        
        labels.append(target.detach().to("cpu"))
        
        pbar.set_postfix({
            'Data Time': f'{data_time.avg:.4f}',
        })
        end = time.time()

    labels = torch.cat(labels, dim=0).contiguous()
    
    return ShortcutReprDataset(reps, labels, reps_org=reps_org)


def create_wandb_logger_foresight(args, config: dict):
    import wandb

    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S")
    run_name = f"pretrain_foresight_{config.get('name', 'exp')}_{config.get('modality', 'mod')}_{config.get('backbone', 'bb')}_{timestamp}"
    project_name = (args.project_name + "pretrain-foresight") if getattr(args, "project_name", "") else "pretrain-foresight"

    wandb_run = wandb.init(
        project=project_name,
        name=run_name,
        config=_make_wandb_config(args, config),
    )

    wandb_run.define_metric("train/epoch/*", step_metric="train/epoch/step")
    wandb_run.define_metric("train/iter/*", step_metric="train/iter/step")
    wandb_run.define_metric("val/epoch/*", step_metric="val/epoch/step")
    wandb_run.define_metric("val/iter/*", step_metric="val/iter/step")
    
    downstream_test_name = config["downstream"]["name"] # specify the name of the downstream test dataset to log metrics for, for now only support one downstream test dataset at a time
    wandb_run.define_metric(f"downstream_{downstream_test_name}/epoch/*", step_metric=f"downstream_{downstream_test_name}/epoch/step")
    # wandb_run.define_metric(f"downstream_{downstream_test_name}/iter/*", step_metric=f"downstream_{downstream_test_name}/iter/step")
    
    print(f"Wandb initialized: {wandb.run.url}")
    return wandb_run

def get_lr_scheduler(optimizer, config, iters_per_epoch = None) -> Tuple[Union[LRScheduler, Scheduler], bool]:
    """
    Build an LR scheduler from `config`.

    Note:
    - If returned `per_step_scheduler` is True, the caller must drive it with
      `scheduler.step_update(global_step)` (timm Scheduler API).
    - Otherwise, the caller must drive it with `scheduler.step(epoch)` (torch API).

    Requirements:
    - Scheduler type selected by `config["scheduler_type"]`.
    - All non-iteration-related kwargs must be provided via `config["scheduler_args"]`.
    - Iteration-count kwargs are computed here from `config["epochs"]` and `iters_per_epoch`.
      Cosine is per-step; exponential and multistep are per-epoch.
    """
    scheduler_type = str(config["scheduler_type"]).lower()
    scheduler_args = dict(config["scheduler_args"])

    if scheduler_type in {"cosine", "cosinelr", "cosine_lr", "cosinelrscheduler"}:
        if iters_per_epoch is None:
            raise ValueError("Cosine scheduler requires `iters_per_epoch` (for per-step scheduling).")

        epochs = int(config["epochs"])
        t_initial = epochs * int(iters_per_epoch)

        # Keep config ergonomic by expressing warmup/cooldown in epochs in YAML,
        # but pass per-step values to timm.
        warmup_epochs = float(scheduler_args.pop("warmup_epochs", 0.0))
        cooldown_epochs = float(scheduler_args.pop("cooldown_epochs", 0.0))
        warmup_t = int(round(warmup_epochs * iters_per_epoch))
        cooldown_t = int(round(cooldown_epochs * iters_per_epoch))

        scheduler = CosineLRScheduler(
            optimizer,
            t_initial=t_initial,
            warmup_t=warmup_t,
            **scheduler_args,
        )
        return scheduler, True

    if scheduler_type in {"exponential", "exp", "exponentiallr", "exponential_lr"}:
        scheduler = ExponentialLR(optimizer, **scheduler_args)
        return scheduler, False

    if scheduler_type in {"multistep", "multi_step", "multisteplr", "multi_step_lr"}:
        scheduler = MultiStepLR(optimizer, **scheduler_args)
        return scheduler, False

    raise ValueError(
        f"Unknown scheduler_type={config.get('scheduler_type')!r}. "
        "Supported: 'cosine' (timm, per-step), 'exponential' (torch, per-epoch), 'multistep' (torch, per-epoch)."
    )
 
# def foresight_loss(foresight_output_tensor, oracle_output_tensor, criterion, backbone_type = None, weights = None):
#     y_t_foresight, other_foresight_output_tensor = foresight_output_tensor
#     y_t_oracle, other_oracle_output_tensor = oracle_output_tensor
    
#     # For DSTformer:
#     # y_t_foresight :                                          (B, fs_in_t+fs_out_t, J, dim_rep)
#     # y_t_oracle :                                             (B, fs_in_t+fs_out_t, J, dim_rep)
#     # other_foresight_output_tensor (intermediates layers) :   (len(select_ids), B*M, fs_in_t+fs_out_t, J, dim_feat)
#     # other_oracle_output_tensor (intermediates layers) :      (len(select_ids), B*M, fs_in_t+fs_out_t, J, dim_feat)
    
#     # For DSTE:
#     # y_t_foresight :                                           (B, fs_in_t+fs_out_t, D)
#     # y_t_oracle :                                              (B, fs_in_t+fs_out_t, D)
#     # other_foresight_output_tensor (spatial representation):   (B, M*V, D)
#     # other_oracle_output_tensor (spatial representation):      (B, M*V, D)
    
#     if backbone_type == 'DSTFormer':
#         fin_rep_weight, interm_rep_weight = weights if weights is not None else (0.5, 0.5)
#         loss = fin_rep_weight * criterion(y_t_foresight, y_t_oracle) + interm_rep_weight * criterion(other_foresight_output_tensor, other_oracle_output_tensor)
        
#     elif backbone_type == 'DSTE':
#         t_weight, s_weight = weights if weights is not None else (0.5, 0.5)
#         loss = t_weight * criterion(y_t_foresight, y_t_oracle) + s_weight * criterion(other_foresight_output_tensor, other_oracle_output_tensor)

#     return loss

# def get_temporal_ramp(T, t_past, device, max_weight=2.0):
#     """Generates a [T] weight vector: 1.0 until t_past, then ramp to max_weight."""
#     weights = torch.ones(T, device=device)
#     if T <= t_past:
#         return weights
    
#     # Define the ramp for the future portion
#     t_future = T - t_past
#     ramp = torch.linspace(1.0, max_weight, steps=t_future, device=device)
#     weights[t_past:] = ramp
#     return weights

def compute_weighted_l1(pred, target, weights, criterion):
    """Computes L1 loss weighted by a temporal ramp."""
    # Compute absolute error: (B, T, J, D) or (B, T, D)
    
    errors = criterion(pred, target) # keep shape (B, T, J, D) or (B, T, D) with reduction='none'
    
    # Average over spatial/feature dims to get (B, T)
    if errors.dim() == 4:
        errors = errors.mean(dim=(2,3)) # (B, T, J, D) -> (B, T)
    elif errors.dim() == 3:
        errors = errors.mean(dim=2) # (B, T, D) -> (B, T)
    else:
        raise ValueError(f"Invalid error dimension: {errors.dim()} expected 3 or 4")
    
    # Apply weights along the T dimension (dim 1)
    # weights is (T), errors is (B, T)
    weighted_errors = errors * weights.unsqueeze(0)
    
    return weighted_errors.mean()

def foresight_loss(foresight_output_tensor, oracle_output_tensor, criterion, backbone_type=None, weights=None): #, t_past=None):
    # criterion is pytorch Loss function : important to have reduction='none'
    
    y_t_foresight, other_foresight_output_tensor = foresight_output_tensor
    y_t_oracle, other_oracle_output_tensor = oracle_output_tensor
    
    B, T, *_ = y_t_foresight.shape
    device = y_t_foresight.device
    
    # 1. Generate Ramps
    # For main poses: length T
    # ramp_main = get_temporal_ramp(T, t_past, device)
    # # For velocity: length T-1. We adjust t_past for the diff operation.
    # ramp_vel = get_temporal_ramp(T - 1, t_past - 1 if t_past > 0 else 0, device)

    # 2. Main Reconstruction Loss (Weighted L1)
    # loss_main = compute_weighted_l1(y_t_foresight, y_t_oracle, ramp_main, criterion)
    loss_main = criterion(y_t_foresight, y_t_oracle).mean()
    
    # 3. Velocity Loss (Weighted L1)
    v_pred = torch.diff(y_t_foresight, dim=1)
    v_target = torch.diff(y_t_oracle, dim=1)
    # loss_vel = compute_weighted_l1(v_pred, v_target, ramp_vel, criterion)
    loss_vel = criterion(v_pred, v_target).mean()

    # Weighting components
    w_main, w_other, w_vel = weights if weights is not None else (0.5, 0.1, 0.4)

    if backbone_type in ('DSTFormer', 'InfoGCN'):
        # intermediate layers: (Layers, B*M, T, J, D)
        # We need to apply the ramp to the T dimension (dim 2 here)
        # abs_diff_interm = criterion(other_foresight_output_tensor, other_oracle_output_tensor)
        # Reduce J and D
        # frame_error_interm = abs_diff_interm.mean(dim=(0, 1, 3, 4)) # Result: (T)
        # loss_interm = (frame_error_interm * ramp_main).mean()
        
        if other_foresight_output_tensor is not None and other_oracle_output_tensor is not None:
            loss_secondary = criterion(other_foresight_output_tensor, other_oracle_output_tensor).mean()
        else:
            loss_secondary = torch.tensor(0.0, device=device)
            
        total_loss = (w_main * loss_main) + (w_other * loss_secondary) + (w_vel * loss_vel)
        
    elif backbone_type == 'DSTE':
        # spatial representation: (B, M*V, D) -> No time dim, use standard L1
        loss_secondary = criterion(other_foresight_output_tensor, other_oracle_output_tensor).mean()
        total_loss = (w_main * loss_main) + (w_other * loss_secondary) + (w_vel * loss_vel)
        
    else:
        raise ValueError(f"Invalid backbone type: {backbone_type}")

    return total_loss, loss_main, loss_secondary, loss_vel

def _get_aggregation_loss_config(config: dict) -> dict:
    # Keep backward compatibility with existing configs.
    default = {
        "enabled": False,
        "weight": [0.2, 0.8],  # [temporal, spatial] for DSTE; DSTFormer uses [0] only
        "handle_time": "match_head",  # avg|max|match_head
    }
    cfg = dict(default)
    cfg.update(dict(config.get("aggregation_loss", {}) or {}))
    weight = cfg["weight"]
    if isinstance(weight, (int, float)):
        cfg["weight"] = [float(weight), 0.0]
    else:
        cfg["weight"] = [float(w) for w in weight]
    return cfg

def _resolve_handle_time(agg_cfg: dict, head_args: dict) -> str:
    handle_time = agg_cfg["handle_time"]
    if handle_time == "match_head":
        handle_time = head_args["handle_time"]
    return str(handle_time)

def _aggregation_loss_active(agg_cfg: dict) -> bool:
    if not agg_cfg["enabled"]:
        return False
    w_t, w_s = agg_cfg["weight"]
    return w_t > 0.0 or w_s > 0.0

def dste_aggregation_loss(
    foresight_model: nn.Module,
    y_t_pred: torch.Tensor,
    y_s_pred: torch.Tensor,
    y_t_oracle: torch.Tensor,
    y_s_oracle: torch.Tensor,
    criterion: nn.Module,
    handle_time: str,
    weights: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Full aggregated loss for DSTE: time- and spatial-aggregated components only.

    Returns (weighted_total, temporal_loss, spatial_loss) with unweighted branch losses.
    """
    w_t, w_s = weights
    device = y_t_pred.device
    loss_t = torch.tensor(0.0, device=device)
    loss_s = torch.tensor(0.0, device=device)

    if w_t > 0.0:
        agg_t_pred = foresight_model.time_aggregate(y_t_pred, handle_time=handle_time)
        agg_t_oracle = foresight_model.time_aggregate(y_t_oracle, handle_time=handle_time)
        loss_t = criterion(agg_t_pred, agg_t_oracle).mean()

    if w_s > 0.0:
        agg_s_pred = foresight_model.spatial_aggregate(y_s_pred)
        agg_s_oracle = foresight_model.spatial_aggregate(y_s_oracle)
        loss_s = criterion(agg_s_pred, agg_s_oracle).mean()

    return w_t * loss_t + w_s * loss_s, loss_t, loss_s

def _compute_aggregation_loss(
    backbone_type: str,
    foresight_model: nn.Module,
    output: tuple,
    oracle_output: tuple,
    criterion: nn.Module,
    agg_cfg: dict,
    head_args: dict,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
    """
    Compute aggregation loss. For DSTE with active weights, returns the full aggregated
    loss (replacing feature-level foresight loss). For DSTFormer, returns temporal-only
    loss to be added on top of foresight_loss.

    Returns (loss_agg_total, loss_agg_t, loss_agg_s, replaces_foresight_loss).
    """
    device = output[0].device
    zero = torch.tensor(0.0, device=device)
    if not _aggregation_loss_active(agg_cfg):
        return zero, zero, zero, False

    w_t, w_s = agg_cfg["weight"]
    handle_time = _resolve_handle_time(agg_cfg, head_args)

    if backbone_type == "DSTE":
        loss_total, loss_t, loss_s = dste_aggregation_loss(
            foresight_model=foresight_model,
            y_t_pred=output[0],
            y_s_pred=output[1],
            y_t_oracle=oracle_output[0],
            y_s_oracle=oracle_output[1],
            criterion=criterion,
            handle_time=handle_time,
            weights=(w_t, w_s),
        )
        return loss_total, loss_t, loss_s, True

    if w_t > 0.0:
        loss_t = aggregation_level_loss(
            foresight_model=foresight_model,
            y_t_pred=output[0],
            y_t_oracle=oracle_output[0],
            criterion=criterion,
            handle_time=handle_time,
        )
        return w_t * loss_t, loss_t, zero, False

    return zero, zero, zero, False

def _get_latent_loss_config(config: dict) -> dict:
    default = {
        "enabled": False,
        "weight": 0.0,
    }
    cfg = dict(default)
    cfg.update(dict(config.get("latent_loss", {}) or {}))
    return cfg


def infogcn_latent_loss(foresight_model, y_t_pred, z_oracle, batch_size, num_views):
    """Match oracle `z` with `z` recovered from predicted l9 features via fc_mu."""
    backbone = foresight_model.backbone if hasattr(foresight_model, "backbone") else foresight_model
    z_pred_mu, _ = backbone._pool_y_t_to_mu_logvar(y_t_pred, batch_size, num_views)
    return F.mse_loss(z_pred_mu, z_oracle.detach())

def _make_reduction_none_criterion(loss_function: str, smoothl1_beta: float = 1.0) -> nn.Module:
    if loss_function == "MSELoss":
        return nn.MSELoss(reduction="none")
    if loss_function == "SmoothL1Loss":
        return nn.SmoothL1Loss(beta=smoothl1_beta, reduction="none")
    if loss_function == "L1Loss":
        return nn.L1Loss(reduction="none")
    raise ValueError(f"Invalid loss function: {loss_function}")

def _get_explicit_reconstruction_loss_config(config: dict) -> dict:
    default = {
        "enabled": False,
        "weight": 0.0,
        "dim_out": 3,
        "loss_function": "L1Loss",
    }
    cfg = dict(default)
    cfg.update(dict(config.get("explicit_reconstruction_loss", {}) or {}))
    return cfg

def _load_dstformer_repr_to_3d_head(dim_rep: int, dim_out: int, checkpoint_path: str) -> DSTformerReprTo3DHead:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if "model_pos" in checkpoint:
        state_dict = remove_module_prefix(checkpoint["model_pos"])
    elif "model" in checkpoint:
        state_dict = remove_module_prefix(checkpoint["model"])
        if not any(k.startswith("head.") for k in state_dict):
            state_dict = remove_backbone_prefix(state_dict)
    else:
        raise KeyError(
            f"Expected 'model_pos' or 'model' in checkpoint for DSTFormer repr-to-3D head, "
            f"got keys: {list(checkpoint.keys())}"
        )

    head_state = {k: v for k, v in state_dict.items() if k.startswith("head.")}
    if not head_state:
        raise ValueError(f"No 'head.' weights found in checkpoint {checkpoint_path}")

    repr_to_3d_head = DSTformerReprTo3DHead(dim_rep=dim_rep, dim_out=dim_out)
    repr_to_3d_head.load_state_dict(head_state, strict=True)
    for param in repr_to_3d_head.parameters():
        param.requires_grad = False
    repr_to_3d_head.eval()
    return repr_to_3d_head

def explicit_reconstruction_loss(
    repr_to_3d_head: DSTformerReprTo3DHead,
    y_t_pred: torch.Tensor,
    y_t_oracle: torch.Tensor,
    criterion: nn.Module,
) -> torch.Tensor:
    """
    Loss between 3D poses obtained by lifting predicted and oracle representations.

    DSTFormer only. y_t_*: (B, T, J, dim_rep). criterion must use reduction='none'.
    """
    pos_oracle = repr_to_3d_head(y_t_oracle.detach()) # (B, T, J, 3)
    pos_pred = repr_to_3d_head(y_t_pred) # (B, T, J, 3)
    
    loss_value = criterion(pos_pred, pos_oracle) # (B, T, J, 3)
    
    
    distance = torch.norm(pos_pred - pos_oracle, dim=-1) # (B, T, J)
    # print(distance.shape)
    
    return loss_value.mean()

def aggregation_level_loss(
    foresight_model: nn.Module,
    y_t_pred: torch.Tensor,
    y_t_oracle: torch.Tensor,
    criterion: nn.Module,
    handle_time: str,
) -> torch.Tensor:
    """
    Computes loss between time-aggregated predictions and time-aggregated oracle.

    For DSTFormer: y_t_* is (B, T, J, D) -> aggregated (B, J, D)
    For DSTE: y_t_* is (B, T, D) -> aggregated (B, D)
    """
    agg_pred = foresight_model.time_aggregate(y_t_pred, handle_time=handle_time)
    agg_oracle = foresight_model.time_aggregate(y_t_oracle, handle_time=handle_time)
    return criterion(agg_pred, agg_oracle).mean()

def _compute_batch_foresight_loss(
    backbone_type: str,
    foresight_model: nn.Module,
    output: tuple,
    oracle_output: tuple,
    criterion: nn.Module,
    config: dict,
    agg_cfg: dict,
    latent_cfg: dict,
    explicit_recon_cfg: dict,
    repr_to_3d_head=None,
    explicit_reconstruction_criterion=None,
    batch_size: int | None = None,
    num_person: int = 1,
    z_oracle=None,
):
    loss_agg, loss_agg_t, loss_agg_s, agg_replaces_recon = _compute_aggregation_loss(
        backbone_type=backbone_type,
        foresight_model=foresight_model,
        output=output,
        oracle_output=oracle_output,
        criterion=criterion,
        agg_cfg=agg_cfg,
        head_args=config["head_args"],
    )

    if agg_replaces_recon:
        loss_recon = loss_agg
        loss_m = loss_agg_t
        loss_i = loss_agg_s
        loss_v = torch.tensor(0.0, device=output[0].device)
    else:
        loss_recon, loss_m, loss_i, loss_v = foresight_loss(
            output,
            oracle_output,
            criterion,
            backbone_type=backbone_type,
            weights=config["loss_weights"],
        )

    loss_explicit = torch.tensor(0.0, device=loss_recon.device)
    if (
        repr_to_3d_head is not None
        and explicit_reconstruction_criterion is not None
        and explicit_recon_cfg["enabled"]
        and float(explicit_recon_cfg["weight"]) > 0
    ):
        loss_explicit = explicit_reconstruction_loss(
            repr_to_3d_head, output[0], oracle_output[0], explicit_reconstruction_criterion
        )

    loss_latent = torch.tensor(0.0, device=loss_recon.device)
    if (
        backbone_type == "InfoGCN"
        and latent_cfg["enabled"]
        and float(latent_cfg["weight"]) > 0
        and z_oracle is not None
        and batch_size is not None
    ):
        loss_latent = infogcn_latent_loss(
            foresight_model, output[0], z_oracle, batch_size, num_person
        )

    if agg_replaces_recon:
        loss = (
            loss_recon
            + float(explicit_recon_cfg["weight"]) * loss_explicit
            + float(latent_cfg["weight"]) * loss_latent
        )
    else:
        loss = (
            loss_recon
            + loss_agg
            + float(explicit_recon_cfg["weight"]) * loss_explicit
            + float(latent_cfg["weight"]) * loss_latent
        )

    return loss, loss_m, loss_i, loss_v, loss_agg, loss_explicit, loss_latent

def train(train_loader,
            foresight,
            oracle,
            criterion,
            optimizer,
            epoch,
            args,
            wandb_run,
            amp_settings,
            scaler,
            scheduler,
            per_step_scheduler,
            repr_to_3d_head=None,
            explicit_reconstruction_criterion=None):

    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    
    backbone_type = args.config['backbone']
    interm_layers_config = args.config['foresight_args']['fs_interm_layers_config']
    modality = args.config['modality']
    agg_cfg = _get_aggregation_loss_config(args.config)
    latent_cfg = _get_latent_loss_config(args.config)
    explicit_recon_cfg = _get_explicit_reconstruction_loss_config(args.config)
    num_person = args.config["encoder_args"].get("num_person", 1)
    
    foresight.train()
    if args.config['freeze_backbone']:
        foresight.module.backbone.eval()
    oracle.eval()
    
    end = time.time()        
    progress_bar = tqdm(train_loader, desc=f"Training [{epoch}]")
    for batch_idx, batch in enumerate(progress_bar):
        amp_settings = amp_settings or {"enabled": False}
        # Two modes:
        # - full input dataset: (jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, label)
        # - cached shortcut dataset: (past_repr, oracle_repr, label)
        
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            past_repr, oracle_repr, label = batch # (y_t, y_s) for DSTE / (y_t, intermediates) for DSTFormer
            data_time.update(time.time() - end)
            # Default collate will turn a tuple-of-tensors per sample into a tuple/list of batched tensors.
            past_repr = tuple(t.float().cuda(non_blocking=True) for t in past_repr)
            oracle_repr = tuple(t.float().cuda(non_blocking=True) for t in oracle_repr)
            # label = label.long().cuda(non_blocking=True)
            
            batch_size = label.size(0)

            with _autocast_ctx(amp_settings):
                output = foresight(None, None, None, None, None, None, None, replace_mask=None, shortcutted_repr=past_repr, is_training=True) # (y_t_out, y_s_out)/(y_t_out, intermediates_out)

                z_oracle = None
                if (
                    backbone_type == "InfoGCN"
                    and latent_cfg["enabled"]
                    and float(latent_cfg["weight"]) > 0
                ):
                    with torch.no_grad():
                        z_oracle = foresight.module.backbone.y_t_to_z(
                            oracle_repr[0], batch_size, num_person
                        )

                loss, loss_m, loss_i, loss_v, loss_agg, loss_explicit, loss_latent = _compute_batch_foresight_loss(
                    backbone_type=backbone_type,
                    foresight_model=foresight.module,
                    output=output,
                    oracle_output=oracle_repr,
                    criterion=criterion,
                    config=args.config,
                    agg_cfg=agg_cfg,
                    latent_cfg=latent_cfg,
                    explicit_recon_cfg=explicit_recon_cfg,
                    repr_to_3d_head=repr_to_3d_head,
                    explicit_reconstruction_criterion=explicit_reconstruction_criterion,
                    batch_size=batch_size,
                    num_person=num_person,
                    z_oracle=z_oracle,
                )

        else:
            jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, replace_mask, label = batch
            # measure data loading time
            data_time.update(time.time() - end)
            jt = jt.float().cuda(non_blocking=True)
            js = js.float().cuda(non_blocking=True)
            bt = bt.float().cuda(non_blocking=True)
            bs = bs.float().cuda(non_blocking=True)
            mt = mt.float().cuda(non_blocking=True)
            ms = ms.float().cuda(non_blocking=True)
            data = data.float().cuda(non_blocking=True)
            jt_org = jt_org.float().cuda(non_blocking=True)
            js_org = js_org.float().cuda(non_blocking=True)
            bt_org = bt_org.float().cuda(non_blocking=True)
            bs_org = bs_org.float().cuda(non_blocking=True)
            mt_org = mt_org.float().cuda(non_blocking=True)
            ms_org = ms_org.float().cuda(non_blocking=True)
            replace_mask = replace_mask.bool().cuda(non_blocking=True)
            data_org = data_org.float().cuda(non_blocking=True)
            # label = label.long().cuda(non_blocking=True)
            batch_size = label.size(0)
            
            with _autocast_ctx(amp_settings):
                z_oracle = None
                with torch.no_grad():
                    if backbone_type == 'DSTE':
                        if modality == 'joint':
                            oracle_output = oracle(jt_org, js_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, y_s) for DSTE
                        elif modality == 'motion':
                            oracle_output = oracle(mt_org, ms_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, y_s) for DSTE
                        elif modality == 'bone':
                            oracle_output = oracle(bt_org, bs_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, y_s) for DSTE
                    elif backbone_type in ('DSTFormer', 'InfoGCN'):
                        if backbone_type == 'DSTFormer':
                            data_org = einops.rearrange(data_org, 'B C T V M -> (B M) T V C') # (B*M, T, V, C) with M the number of views put on the batch dimension
                        oracle_output = oracle(data_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, intermediates)
                        if backbone_type == 'InfoGCN':
                            z_oracle = oracle(data_org)

                output = foresight(jt, js, bt, bs, mt, ms, data, replace_mask=replace_mask, is_training=True) # tuple of tensors (y_t_out, y_s_out) for DSTE / (y_t_out, intermediates_out) for DSTFormer

                latent_num_person = data.size(-1) if backbone_type == "InfoGCN" else num_person
                loss, loss_m, loss_i, loss_v, loss_agg, loss_explicit, loss_latent = _compute_batch_foresight_loss(
                    backbone_type=backbone_type,
                    foresight_model=foresight.module,
                    output=output,
                    oracle_output=oracle_output,
                    criterion=criterion,
                    config=args.config,
                    agg_cfg=agg_cfg,
                    latent_cfg=latent_cfg,
                    explicit_recon_cfg=explicit_recon_cfg,
                    repr_to_3d_head=repr_to_3d_head,
                    explicit_reconstruction_criterion=explicit_reconstruction_criterion,
                    batch_size=batch_size,
                    num_person=latent_num_person,
                    z_oracle=z_oracle,
                )

        # compute gradient and do SGD step
        optimizer.zero_grad()
        if scaler is not None and getattr(scaler, "is_enabled", lambda: False)():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if per_step_scheduler:
            global_step = epoch * len(train_loader) + batch_idx + 1
            scheduler.step_update(global_step)

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        
        wandb_run.log({
            "train/iter/step": epoch * len(train_loader) + batch_idx,
            "train/iter/lr": optimizer.param_groups[1]['lr'], # dont take the backbone learning rate but the foresight learning rate (if the backbone is frozen it does not make sense)
            "train/iter/loss": loss.item(),
            "train/iter/loss_main": loss_m.item(),
            "train/iter/loss_interm": loss_i.item(),
            "train/iter/loss_vel": loss_v.item(),
            "train/iter/loss_agg": float(loss_agg) if 'loss_agg' in locals() else 0.0,
            "train/iter/loss_explicit": float(loss_explicit) if 'loss_explicit' in locals() else 0.0,
            "train/iter/loss_latent": float(loss_latent) if 'loss_latent' in locals() else 0.0,
        })

        losses.update(loss.item(), batch_size)
        progress_bar.set_postfix({
            'Loss': f'{losses.val:.4f}',
            'Avg Loss': f'{losses.avg:.4f}',
            'Batch Time': f'{batch_time.avg:.4f}',
            'Data Time': f'{data_time.avg:.4f}',
        })
        
    
    return losses.avg

def validate(val_loader,
            foresight, 
            oracle, 
            criterion, 
            epoch, 
            args, 
            wandb_run, 
            amp_settings,
            repr_to_3d_head=None,
            explicit_reconstruction_criterion=None):

    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    
    backbone_type = args.config['backbone']
    interm_layers_config = args.config['foresight_args']['fs_interm_layers_config']
    modality = args.config['modality']
    agg_cfg = _get_aggregation_loss_config(args.config)
    latent_cfg = _get_latent_loss_config(args.config)
    explicit_recon_cfg = _get_explicit_reconstruction_loss_config(args.config)
    num_person = args.config["encoder_args"].get("num_person", 1)
    
    foresight.eval()
    oracle.eval()
    
    end = time.time()        
    progress_bar = tqdm(val_loader, desc=f"Validation [{epoch}]")
    for batch_idx, batch in enumerate(progress_bar):
        amp_settings = amp_settings or {"enabled": False}
        # Two modes:
        # - full input dataset: (jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, label)
        # - cached shortcut dataset: (past_repr, oracle_repr, label)
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            past_repr, oracle_repr, label = batch # (y_t, y_s) for DSTE / (y_t, intermediates) for DSTFormer
            data_time.update(time.time() - end)
            past_repr = tuple(t.float().cuda(non_blocking=True) for t in past_repr)
            oracle_repr = tuple(t.float().cuda(non_blocking=True) for t in oracle_repr)
            # label = label.long().cuda(non_blocking=True)
            
            batch_size = label.size(0)

            with _autocast_ctx(amp_settings):
                with torch.no_grad():
                    output = foresight(None, None, None, None, None, None, None, replace_mask=None, shortcutted_repr=past_repr, is_training=False) # (y_t_out, y_s_out) for DSTE / (y_t_out, intermediates_out) for DSTFormer

                    z_oracle = None
                    if (
                        backbone_type == "InfoGCN"
                        and latent_cfg["enabled"]
                        and float(latent_cfg["weight"]) > 0
                    ):
                        z_oracle = foresight.module.backbone.y_t_to_z(
                            oracle_repr[0], batch_size, num_person
                        )

                    loss, loss_m, loss_i, loss_v, loss_agg, loss_explicit, loss_latent = _compute_batch_foresight_loss(
                        backbone_type=backbone_type,
                        foresight_model=foresight.module,
                        output=output,
                        oracle_output=oracle_repr,
                        criterion=criterion,
                        config=args.config,
                        agg_cfg=agg_cfg,
                        latent_cfg=latent_cfg,
                        explicit_recon_cfg=explicit_recon_cfg,
                        repr_to_3d_head=repr_to_3d_head,
                        explicit_reconstruction_criterion=explicit_reconstruction_criterion,
                        batch_size=batch_size,
                        num_person=num_person,
                        z_oracle=z_oracle,
                    )

        else:
            jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, replace_mask, label = batch
            # measure data loading time
            data_time.update(time.time() - end)
            jt = jt.float().cuda(non_blocking=True)
            js = js.float().cuda(non_blocking=True)
            bt = bt.float().cuda(non_blocking=True)
            bs = bs.float().cuda(non_blocking=True)
            mt = mt.float().cuda(non_blocking=True)
            ms = ms.float().cuda(non_blocking=True)
            data = data.float().cuda(non_blocking=True)
            jt_org = jt_org.float().cuda(non_blocking=True)
            js_org = js_org.float().cuda(non_blocking=True)
            bt_org = bt_org.float().cuda(non_blocking=True)
            bs_org = bs_org.float().cuda(non_blocking=True)
            mt_org = mt_org.float().cuda(non_blocking=True)
            ms_org = ms_org.float().cuda(non_blocking=True)
            data_org = data_org.float().cuda(non_blocking=True)
            replace_mask = replace_mask.bool().cuda(non_blocking=True)
            # label = label.long().cuda(non_blocking=True)
            batch_size = label.size(0)
            
            with _autocast_ctx(amp_settings):
                with torch.no_grad():
                    z_oracle = None
                    if backbone_type == 'DSTE':
                        if modality == 'joint':
                            oracle_output = oracle(jt_org, js_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, y_s) for DSTE
                        elif modality == 'motion':
                            oracle_output = oracle(mt_org, ms_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, y_s) for DSTE
                        elif modality == 'bone':
                            oracle_output = oracle(bt_org, bs_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, y_s) for DSTE
                    elif backbone_type in ('DSTFormer', 'InfoGCN'):
                        if backbone_type == 'DSTFormer':
                            data_org = einops.rearrange(data_org, 'B C T V M -> (B M) T V C') # (B*M, T, V, C) with M the number of views put on the batch dimension
                        oracle_output = oracle(data_org, return_intermediates=True, interm_layers_config=interm_layers_config) # tuple of tensors (y_t, intermediates)
                        if backbone_type == 'InfoGCN':
                            z_oracle = oracle(data_org)

                    output = foresight(jt, js, bt, bs, mt, ms, data, replace_mask = replace_mask, is_training=False) # tuple of tensors (y_t_out, y_s_out) for DSTE / (y_t_out, intermediates_out) for DSTFormer

                    latent_num_person = data.size(-1) if backbone_type == "InfoGCN" else num_person
                    loss, loss_m, loss_i, loss_v, loss_agg, loss_explicit, loss_latent = _compute_batch_foresight_loss(
                        backbone_type=backbone_type,
                        foresight_model=foresight.module,
                        output=output,
                        oracle_output=oracle_output,
                        criterion=criterion,
                        config=args.config,
                        agg_cfg=agg_cfg,
                        latent_cfg=latent_cfg,
                        explicit_recon_cfg=explicit_recon_cfg,
                        repr_to_3d_head=repr_to_3d_head,
                        explicit_reconstruction_criterion=explicit_reconstruction_criterion,
                        batch_size=batch_size,
                        num_person=latent_num_person,
                        z_oracle=z_oracle,
                    )

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()
        
        wandb_run.log({
            "val/iter/step": epoch * len(val_loader) + batch_idx,
            "val/iter/loss": loss.item(),
            "val/iter/loss_main": loss_m.item(),
            "val/iter/loss_interm": loss_i.item(),
            "val/iter/loss_vel": loss_v.item(),
            "val/iter/loss_agg": float(loss_agg) if 'loss_agg' in locals() else 0.0,
            "val/iter/loss_explicit": float(loss_explicit) if 'loss_explicit' in locals() else 0.0,
            "val/iter/loss_latent": float(loss_latent) if 'loss_latent' in locals() else 0.0,
        })

        losses.update(loss.item(), batch_size)
        progress_bar.set_postfix({
            'Loss': f'{losses.val:.4f}',
            'Avg Loss': f'{losses.avg:.4f}',
            'Batch Time': f'{batch_time.avg:.4f}',
            'Data Time': f'{data_time.avg:.4f}',
        })
        
    
    return losses.avg



def test_downstream(downstream_test_loader, testing_head, downstream_criterion, epoch, args, wandb_run, amp_settings):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    num_class = int(getattr(testing_head, "num_class", getattr(testing_head.module, "num_class", 0)))
    binary_eval = num_class == 2
    all_outputs = [] if binary_eval else None
    all_targets = [] if binary_eval else None

    # switch to evaluate mode
    testing_head.eval()
    with torch.no_grad():
        end = time.time()
        pbar = tqdm(enumerate(downstream_test_loader), total=len(downstream_test_loader), desc=f"Testing Downstream [{epoch}]")
        for i, batch in pbar:
            amp_settings = amp_settings or {"enabled": False}
            # Two modes:
            # - full input dataset: (jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, label)
            # - cached shortcut dataset: (past_repr, oracle_repr, label), will not use the oracle representation for the testing head
            if isinstance(batch, (list, tuple)) and len(batch) == 3:
                past_repr, _, label = batch # past_repr and oracle_repr are a tuple of tensors e.g. (y_t, y_s) for DSTE / (y_t, intermediates) for DSTFormer
                past_repr = tuple(t.float().cuda(non_blocking=True) for t in past_repr)
                label = label.long().cuda(non_blocking=True)
                with _autocast_ctx(amp_settings):
                    output = testing_head(None, None, None, None, None, None, None, replace_mask=None, shortcutted_repr=past_repr)
                    loss = downstream_criterion(output, label)
                batch_size = label.size(0)
            else:
                jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, replace_mask, label = batch # org is unused in downstream validation
                jt = jt.float().cuda(non_blocking=True)
                js = js.float().cuda(non_blocking=True)
                bt = bt.float().cuda(non_blocking=True)
                bs = bs.float().cuda(non_blocking=True)
                mt = mt.float().cuda(non_blocking=True)
                ms = ms.float().cuda(non_blocking=True)
                data = data.float().cuda(non_blocking=True)
                replace_mask = replace_mask.bool().cuda(non_blocking=True)
                label = label.long().cuda(non_blocking=True)
                
                # compute output
                with _autocast_ctx(amp_settings):
                    output = testing_head(jt, js, bt, bs, mt, ms, data, replace_mask=replace_mask)
                    loss = downstream_criterion(output, label)
                batch_size = jt.size(0)
                
            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, label, topk=(1, min(5, num_class)))
            losses.update(loss.item(), batch_size)
            top1.update(acc1[0], batch_size)
            top5.update(acc5[0], batch_size)
            if binary_eval:
                all_outputs.append(output.detach().cpu())
                all_targets.append(label.detach().cpu())

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{losses.avg:.4f}',
                'Top1 Acc': f'{top1.avg:.2f}',
                'Top5 Acc': f'{top5.avg:.2f}',
            })

        test_auc = test_ap = test_f1_025 = test_f1 = test_f1_075 = test_best_f1 = test_best_f1_thr = None
        if binary_eval and all_outputs:
            test_auc, test_ap, test_f1_025, test_f1, test_f1_075, test_best_f1, test_best_f1_thr = compute_binary_auc_ap(all_outputs, all_targets)

        print(
            "\n EVALUATION: "
            + format_classification_summary(losses.avg, top1.avg, top5.avg, auc=test_auc, ap=test_ap, f1_025=test_f1_025, f1=test_f1, f1_075=test_f1_075, best_f1=test_best_f1, best_f1_thr=test_best_f1_thr)
        )
        
    return losses.avg, top1.avg, top5.avg, test_auc, test_ap, test_f1_025, test_f1, test_f1_075, test_best_f1, test_best_f1_thr

def main():
    args = parse_args()
    if args.num_workers == -1:
        args.num_workers = multiprocessing.cpu_count() - 1
    print(f"Using {args.num_workers} workers")
    main_worker(args)


def main_worker(args):
    config = args.config
    
    # Load models
    if config['backbone'] == 'DSTE':
        from model.DSTE import DSTEForesight, DownstreamWithForesight
        oracle = DSTE(**config['encoder_args'])
        
        # bb_learnable_future_masks can only be used in the foresight part
        foresight = DSTEForesight(backbone=DSTE(**config['encoder_args'], 
                                                bb_learnable_future_masks=config['bb_learnable_future_masks']), 
                                  modality=config['modality'], 
                                  **config['foresight_args'])
        
        testing_head = DownstreamWithForesight(modality=config['modality'], **config['foresight_args'], **config['encoder_args'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
        
    elif config['backbone'] == 'STTR':
        raise NotImplementedError("STTR foresight training is not implemented")
        from model.STTR import STTR, STTRForesight, DownstreamWithForesight
        oracle = STTR(**config['encoder_args'])
        backbone = STTR(**config['encoder_args'])
        foresight = STTRForesight(backbone=backbone, modality=config['modality'], **config['foresight_args'])
        testing_head = DownstreamWithForesight(backbone=backbone, modality=config['modality'], **config['foresight_args'], **config['encoder_args'], **config['head_args'])
        
    elif config['backbone'] == 'DSTFormer':
        from model.DSTFormer import DSTformerForesight, DownstreamWithForesight
        oracle = DSTformer(**config['encoder_args'])
        
        foresight = DSTformerForesight(backbone=DSTformer(**config['encoder_args'], 
                                                          bb_learnable_future_masks=config['bb_learnable_future_masks']), 
                                       modality=config['modality'], 
                                       **config['foresight_args'])
        
        testing_head = DownstreamWithForesight(modality=config['modality'], **config['foresight_args'], **config['encoder_args'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])

    elif config['backbone'] == 'InfoGCN':
        from model.infogcn import InfoGCN, InfoGCNForesight, DownstreamWithForesight
        oracle = InfoGCN(**config['encoder_args'])
        foresight = InfoGCNForesight(
            backbone=InfoGCN(**config['encoder_args']),
            modality=config['modality'],
            **config['foresight_args'],
        )
        testing_head = DownstreamWithForesight(
            modality=config['modality'],
            **config['foresight_args'],
            **config['encoder_args'],
            **config['head_args'],
        )
        
    else:
        raise ValueError(f"Invalid backbone: {config['backbone']}")


    # Print config and args
    print("\n====== CONFIG ======")
    for key, value in config.items():
        if type(value) == dict:
            print(f"{key}:")
            for subkey, subvalue in value.items():
                print(f"  - {subkey}: {subvalue}")
        else:
            print(f"{key}: {value}")
    
    print("\n====== ARGS ======")
    for key, value in args.__dict__.items():
        if key == "config":
            continue
        print(f"{key}: {value}")

    # Freeze the oracle to make sure (although not trained)
    for name, param in oracle.named_parameters():
        param.requires_grad = False
        
    # Freeze the testing head to make sure (although not trained)
    for name, param in testing_head.named_parameters():
        param.requires_grad = False
        
    # Freeze all layers of backbone if requested
    if config['freeze_backbone']:
        print("Freezing all layers of the backbone")
        for name, param in foresight.named_parameters():
            if "backbone" in name:
                param.requires_grad = False
    else:
        print("Finetuning the backbone")
    
    
    # load the pretrained backbone
    if args.resume:
        # resume the full model from the checkpoint
        resume_checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        state_dict = resume_checkpoint['model']
        state_dict = remove_module_prefix(state_dict)        
        msg = foresight.load_state_dict(state_dict, strict=True) # strict loading because we want to load the full model
    else:
        # load the pretrained backbone
        if config['backbone'] == 'DSTFormer':
            backbone_checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
            if "model_pos" in backbone_checkpoint.keys():
                state_dict = backbone_checkpoint['model_pos']
                state_dict = remove_module_prefix(state_dict)
                state_dict = add_backbone_prefix(state_dict)
            elif "model" in backbone_checkpoint.keys():
                # comes from an ActioNet model of MotionBERT (ie finetuned on NTU sthg), already has a backbone prefix
                state_dict = backbone_checkpoint['model']
                state_dict = remove_module_prefix(state_dict)                
            msg = foresight.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
            assert(all(("head" in key or "fc" in key) for key in msg.unexpected_keys)), f"Unexpected keys in the foresight model should contain 'head' or 'fc' but got: {msg.unexpected_keys}"
        elif config['backbone'] == 'InfoGCN':
            from model.infogcn import load_infogcn_state_dict
            state_dict = load_infogcn_state_dict(args.pretrained)
            state_dict = add_backbone_prefix(state_dict)
            msg = foresight.load_state_dict(state_dict, strict=False)
            assert(all("decoder" in key for key in msg.unexpected_keys)), f"Unexpected keys should contain 'decoder' but got: {msg.unexpected_keys}"
        else:
            backbone_checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
            state_dict = backbone_checkpoint['state_dict']
            state_dict = remove_module_prefix(state_dict)
            msg = foresight.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
            assert(all("_proj" in key for key in msg.unexpected_keys)), f"Unexpected keys in the foresight model should contain '_proj' but got: {msg.unexpected_keys}"            

        print("Loaded pretrained backbone with message :", msg)
        # Missing keys should correspond to the foresight head parameters (not present in a backbone-only checkpoint).
        assert all((key.startswith("skel_fs") or "future_mask_token" in key or "backbone.z_prior" in key) for key in msg.missing_keys), (
            "Expected only foresight-head parameters or future_mask_token (or backbone.z_prior in the case of InfoGCN) to be missing when loading a backbone-only checkpoint. "
            f"Got missing_keys={msg.missing_keys}"
        )


    # load the oracle model
    if config['backbone'] == 'DSTFormer':
        oracle_checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
        if "model_pos" in oracle_checkpoint.keys():
            state_dict = oracle_checkpoint['model_pos']
            state_dict = remove_module_prefix(state_dict)
        elif "model" in oracle_checkpoint.keys():
            # comes from an ActioNet model of MotionBERT (ie finetuned on NTU sthg), already has a backbone prefix
            state_dict = oracle_checkpoint['model']
            state_dict = remove_module_prefix(state_dict) 
            state_dict = remove_backbone_prefix(state_dict) # we'll load directly into the backbone object so no prefix             
        msg = oracle.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
        assert(all(("head" in key or "fc" in key) for key in msg.unexpected_keys)), f"Unexpected keys in the oracle should contain 'head' or 'fc' but got: {msg.unexpected_keys}"
    elif config['backbone'] == 'InfoGCN':
        from model.infogcn import load_infogcn_state_dict
        state_dict = load_infogcn_state_dict(args.pretrained)
        msg = oracle.load_state_dict(state_dict, strict=False)
        assert(all("decoder" in key for key in msg.unexpected_keys)), f"Unexpected keys in the oracle should contain 'decoder' but got: {msg.unexpected_keys}"
    else:
        oracle_checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
        state_dict = oracle_checkpoint['state_dict']
        state_dict = remove_module_prefix(state_dict)
        state_dict = remove_backbone_prefix(state_dict) # we'll load directly into the backbone object so no prefix               
        msg = oracle.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
        assert(all("_proj" in key for key in msg.unexpected_keys)), f"Unexpected keys in the oracle should contain '_proj' but got: {msg.unexpected_keys}"            
    
    if config['backbone'] != 'InfoGCN':
        assert(len(msg.missing_keys) == 0), f"There should be no missing keys for the oracle, but there are: {msg.missing_keys}"
    else:
        assert(all(key.startswith("z_prior") for key in msg.missing_keys)), f"Missing keys should only start with 'z_prior' but got: {msg.missing_keys}"
    print("Loaded pretrained oracle with message :", msg)


    # load the testing head
    testing_head_checkpoint = torch.load(args.eval_pretrained_head, map_location="cpu", weights_only=False)
    state_dict = testing_head_checkpoint['model']
    oracle_acc1 = testing_head_checkpoint['min_loss'] # weird key name for oracle accuracy... should be max_acc1 but still
    state_dict = remove_module_prefix(state_dict)
    msg = testing_head.load_state_dict(state_dict, strict=False) # no strict loading, the checkpoint can come from a model without the foresight module
    assert(all(key.startswith("foresight.") for key in msg.missing_keys)), f"Missing keys in the testing head should contain 'foresight' but got: {msg.missing_keys}"
    assert(all(key.startswith("backbone.") for key in msg.unexpected_keys)), f"Only unexpected keys should be 'backbone', but there are: {msg.unexpected_keys}"
    print("Loaded pretrained testing head with message :", msg)
    print(f"Loaded pretrained testing head with oracle accuracy: @1 {oracle_acc1:.3f} (downstream epoch {testing_head_checkpoint['epoch']})")
    
    
    # Parse missing informations from the config (maybe) and run checks
    assert(torch.cuda.is_available()), "CUDA is not available"
    num_gpus = torch.cuda.device_count()
    assert config["batch_size"] % num_gpus == 0, (
        f"batch_size ({config['batch_size']}) must be divisible by number of GPUs ({num_gpus}) when using DataParallel"
    )
    
    # Move the models to the GPU
    foresight = nn.DataParallel(foresight)
    oracle = nn.DataParallel(oracle)
    testing_head = nn.DataParallel(testing_head)
    foresight = foresight.cuda()
    oracle = oracle.cuda()
    testing_head = testing_head.cuda()

    explicit_recon_cfg = _get_explicit_reconstruction_loss_config(config)
    repr_to_3d_head = None
    explicit_reconstruction_criterion = None
    if (
        config["backbone"] == "DSTFormer"
        and explicit_recon_cfg["enabled"]
        and float(explicit_recon_cfg["weight"]) > 0
    ):
        repr_to_3d_head = _load_dstformer_repr_to_3d_head(
            dim_rep=config["encoder_args"]["dim_rep"],
            dim_out=int(explicit_recon_cfg["dim_out"]),
            checkpoint_path=args.pretrained,
        ).cuda()
        explicit_reconstruction_criterion = _make_reduction_none_criterion(
            explicit_recon_cfg["loss_function"],
            smoothl1_beta=config["smoothl1_beta"],
        ).cuda()
        print(
            "Loaded frozen DSTFormer repr-to-3D head for explicit reconstruction loss "
            f"(loss_function={explicit_recon_cfg['loss_function']})"
        )

    # define loss function (criterion)
    criterion = _make_reduction_none_criterion(
        config["loss_function"],
        smoothl1_beta=config["smoothl1_beta"],
    ).cuda()

    # define AMP settings
    amp_settings = _resolve_amp_settings()
    use_scaler = amp_settings["enabled"] and amp_settings["dtype"] == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    print(
        "AMP:",
        "enabled" if amp_settings["enabled"] else "disabled",
        f"dtype={amp_settings.get('dtype')}" if amp_settings["enabled"] else "",
    )
    
    # count the number of parameters
    total_params, trainable_params = count_model_parameters(foresight)
    print(f"Foresight model has {millify(total_params)} parameters with {millify(trainable_params)} trainable parameters")
    
    # Get the necessary datasets
    multiratio = False

    # Sync top-level observe ratios into dataset configs (so -Otrain_observe_ratio/min=... works).
    if "train_observe_ratio" in config:
        for dataset_config in config["foresight_train_datasets"]:
            dataset_config["train_feeder_args"]["observe_ratio"] = config["train_observe_ratio"]
            print(f"Synced train_observe_ratio -> {dataset_config['name']}: {config['train_observe_ratio']}")
    if "test_observe_ratio" in config:
        for dataset_config in config["foresight_val_datasets"]:
            dataset_config["test_feeder_args"]["observe_ratio"] = config["test_observe_ratio"]
            print(f"Synced test_observe_ratio -> {dataset_config['name']}: {config['test_observe_ratio']}")

    ## Training datasets
    train_datasets = {}
    for dataset_config in config['foresight_train_datasets']:
        dataset_name = dataset_config['name']
        
        if type(dataset_config['train_feeder_args']['observe_ratio']) == float:        
            train_datasets[dataset_name] = get_foresight_training_set(dataset_config)
        else:
            multiratio = True
            train_observe_ratio_min = dataset_config["train_feeder_args"]["observe_ratio"]["min"]
            train_observe_ratio_max = dataset_config["train_feeder_args"]["observe_ratio"]["max"]
            dataset_config["train_feeder_args"]["observe_ratio"] = (train_observe_ratio_min, train_observe_ratio_max)
            dataset_config["train_feeder_args"]["training"] = True # this will randomize the observe ratio for each sample
            train_datasets[dataset_name] = get_foresight_training_set(dataset_config)
        
        print(f"Loaded {dataset_name} training set with {len(train_datasets[dataset_name])} samples")
        
    train_dataset = ConcatDataset(list(train_datasets.values())) # Concatenate the datasets


    ## Validation datasets
    val_datasets = {}
    for dataset_config in config['foresight_val_datasets']:
        dataset_name = dataset_config['name']
        
        if type(dataset_config['test_feeder_args']['observe_ratio']) == float:
            val_datasets[dataset_name] = get_foresight_validation_set(dataset_config)
        else:
            multiratio = True
            test_observe_ratio_min = dataset_config["test_feeder_args"]["observe_ratio"]["min"]
            test_observe_ratio_max = dataset_config["test_feeder_args"]["observe_ratio"]["max"]
            dataset_config["test_feeder_args"]["observe_ratio"] = (test_observe_ratio_min, test_observe_ratio_max)
            dataset_config["test_feeder_args"]["training"] = False # this will not randomize the observe ratio for each sample (using a fixed one depending on the sample index)
            val_datasets[dataset_name] = get_foresight_validation_set(dataset_config)
            
        print(f"Loaded {dataset_name} validation set with {len(val_datasets[dataset_name])} samples")
        
    val_dataset = ConcatDataset(list(val_datasets.values())) # Concatenate the datasets

    ## Downstream test dataset
    downstream_test_dataset = get_finetune_validation_set(config["downstream"]) # For now only support one downstream test dataset at a time, and a single observe ratio, inside the downstream key of the config file there should be a "name" and "test_feeder_args" key
    
    trainloader_params = {
            'batch_size': config['batch_size'],
            'shuffle': True,
            'num_workers': args.num_workers,
            'pin_memory': True,
            'prefetch_factor': 4,
            'persistent_workers': True
    }
    valloader_params = {
            'batch_size': config["batch_size"],
            'shuffle': False,
            'num_workers': args.num_workers,
            'pin_memory': True,
            'prefetch_factor': 4,
            'persistent_workers': True
    }
    downstream_testloader_params = {
            'batch_size': config["batch_size"],
            'shuffle': False,
            'num_workers': args.num_workers,
            'pin_memory': True,
            'prefetch_factor': 4,
            'persistent_workers': True
    }


    # Initialize the wandb logger
    wandb_run = create_wandb_logger_foresight(args, config) if args.use_wandb else FakeLogger()

    if config['use_shortcut_dataset']:
        assert(multiratio == False), "use_shortcut_dataset=true is incompatible with multiratio=true (if using multiple observe ratios, then embeddings must be recomputed for each pass)."
        if not config['freeze_backbone']:
            raise ValueError("use_shortcut_dataset=true is incompatible with freeze_backbone=false (if backbone if finetuned, then embeddings must be recomputed for each pass).")

        # make a rapid estimate of the size of all embeddings in the dataset
        total_size_gb = 0
        # input_size = config['foresight_args']['fs_in_t'] + config['foresight_args']['fs_out_t']
        input_size = config['foresight_args']['seq_len']
        if config['backbone'] == 'DSTE':
            bytes_per_sample = input_size * config['encoder_args']['hidden_size'] + 34 * config['encoder_args']['hidden_size']
            bytes_per_sample *= 4 # 4 bytes per float32
            bytes_per_sample *= 2 # 2 version per sample (cut and original)
            total_size_gb = bytes_per_sample * (len(train_dataset) + len(val_dataset) + len(downstream_test_dataset)) / (1024**3)
        elif config['backbone'] in ('DSTFormer', 'InfoGCN'):
            if config['backbone'] == 'DSTFormer':
                num_joints = config['encoder_args']['num_joints']
                dim_main = config['encoder_args']['dim_rep']
            else:
                num_joints = config['encoder_args']['num_point']
                dim_main = config['encoder_args']['dim_feat'] * 4
            bytes_per_sample = input_size * num_joints
            bytes_per_sample *= (
                dim_main
                + config['encoder_args']['dim_feat'] * 4
                * len(config['foresight_args']['fs_interm_layers_config']['select_ids'])
            )
            bytes_per_sample *= 4 # 4 bytes per float32
            bytes_per_sample *= 2 # 2 version per sample (cut and original)
            bytes_per_sample *= 2 # 2 views per sample
            total_size_gb = bytes_per_sample * (len(train_dataset) + len(val_dataset) + len(downstream_test_dataset)) / (1024**3)
        print(f"Estimated total size of the shortcut dataset: {total_size_gb:.2f} GB (for {len(train_dataset) + len(val_dataset) + len(downstream_test_dataset)} samples)")
        if total_size_gb > 256:
            raise ValueError(f"Estimated total size of the shortcut dataset is too large: {total_size_gb:.2f} GB")
            

        # Build deterministic loaders (no shuffling) to cache representations in dataset order.
        cache_train_params = dict(trainloader_params)
        cache_train_params["shuffle"] = False
        cache_val_params = dict(valloader_params)
        cache_val_params["shuffle"] = False
        cache_downstream_test_params = dict(downstream_testloader_params)
        cache_downstream_test_params["shuffle"] = False

        cache_train_loader = torch.utils.data.DataLoader(train_dataset, **cache_train_params)
        cache_val_loader = torch.utils.data.DataLoader(val_dataset, **cache_val_params)
        cache_downstream_test_loader = torch.utils.data.DataLoader(downstream_test_dataset, **cache_downstream_test_params)
        
        # Cache representations once, then train only the FC on cached features.
        train_dataset = init_shortcut_dataset_from_loader_foresight_pretrain(oracle, cache_train_loader, amp_settings=amp_settings, backbone_type=config['backbone'], modality=config['modality'], interm_layers_config=config['foresight_args']['fs_interm_layers_config'])
        val_dataset = init_shortcut_dataset_from_loader_foresight_pretrain(oracle, cache_val_loader, amp_settings=amp_settings, backbone_type=config['backbone'], modality=config['modality'], interm_layers_config=config['foresight_args']['fs_interm_layers_config'])
        downstream_test_dataset = init_shortcut_dataset_from_loader_foresight_pretrain(oracle, cache_downstream_test_loader, amp_settings=amp_settings, backbone_type=config['backbone'], modality=config['modality'], interm_layers_config=config['foresight_args']['fs_interm_layers_config'])
        
        # Recreate loaders for cached datasets (training can shuffle now).
        trainloader_params["shuffle"] = True
        valloader_params["shuffle"] = False
        downstream_testloader_params["shuffle"] = False
        
    train_loader = torch.utils.data.DataLoader(train_dataset, **trainloader_params)
    val_loader = torch.utils.data.DataLoader(val_dataset, **valloader_params)
    downstream_test_loader = torch.utils.data.DataLoader(downstream_test_dataset, **downstream_testloader_params)

    wandb_run.log({
        "train/total_parameters": millify(total_params),
        "train/trainable_parameters": millify(trainable_params),
        "train/samples": len(train_dataset) if not args.evaluate else 0,
        "val/samples": len(val_dataset),
        f"downstream_{config['downstream']['name']}/samples": len(downstream_test_dataset),
    })

    # define optimizer
    # group 1: backbone
    backbone_params = [
        p for p in foresight.module.backbone.parameters()
        if p.requires_grad
    ]

    # group 2: anything starting with "skel_fs"
    skel_fs_params = [
        p for name, p in foresight.module.named_parameters()
        if name.startswith("skel_fs") and p.requires_grad
    ]

    params_groups = [
        {"params": backbone_params, "lr": config['lr_backbone']},
        {"params": skel_fs_params, "lr": config['lr_foresight']},
    ]

    optimizer = optim.AdamW(
        params_groups,
        lr=config['lr_foresight'],
        weight_decay=config['weight_decay']
    )
    
    # define scheduler
    scheduler, per_step_scheduler = get_lr_scheduler(optimizer, config, iters_per_epoch=len(train_loader))
    start_epoch = 0
    if args.resume:
        resume_checkpoint = torch.load(args.resume_checkpoint, map_location="cpu")
        optimizer.load_state_dict(resume_checkpoint['optimizer'])
        scheduler.load_state_dict(resume_checkpoint['scheduler'])
        start_epoch = resume_checkpoint['epoch']
        print(f"Resuming from epoch {start_epoch}")

    # Run initial evaluation pass
    best_foresight_loss = validate(
        val_loader, foresight, oracle, criterion, start_epoch - 1, args,
        wandb_run=wandb_run,
        amp_settings=amp_settings,
        repr_to_3d_head=repr_to_3d_head,
        explicit_reconstruction_criterion=explicit_reconstruction_criterion,
    )  # Make a first evaluation pass
    print(f"Initial validation loss: {best_foresight_loss:.4f}")
    
    # Run initial downstream evaluation pass
    downstream_test_name = config["downstream"]["name"]
    testing_head.module.foresight.load_state_dict(foresight.module.state_dict(), strict=True) # (re)initialize the foresight module of the testing head with trained foresight model
    downstream_criterion = nn.CrossEntropyLoss().cuda()
    best_ds_loss, best_acc1, best_acc5, best_auc, best_ap, best_f1_025, best_f1, best_f1_075, best_f1_opt, best_f1_thr = test_downstream(
        downstream_test_loader, testing_head, downstream_criterion, start_epoch, args, wandb_run=wandb_run, amp_settings=amp_settings
    )
    print(
        "Downstream validation "
        + format_classification_summary(best_ds_loss, best_acc1, best_acc5, auc=best_auc, ap=best_ap, f1_025=best_f1_025, f1=best_f1, f1_075=best_f1_075, best_f1=best_f1_opt, best_f1_thr=best_f1_thr)
    )

    wandb_run.log({
        "val/epoch/step": start_epoch,
        "val/epoch/loss": float(best_foresight_loss),
        f"downstream_{downstream_test_name}/epoch/step": start_epoch,
        f"downstream_{downstream_test_name}/epoch/test_acc1": float(best_acc1),
        f"downstream_{downstream_test_name}/epoch/test_acc5": float(best_acc5),
        **binary_wandb_metrics(
            best_auc,
            best_ap,
            f1_025=best_f1_025,
            f1=best_f1,
            f1_075=best_f1_075,
            best_f1=best_f1_opt,
            best_f1_thr=best_f1_thr,
            prefix=f"downstream_{downstream_test_name}/epoch/test_",
        ),
    })
    
    if args.evaluate:
        wandb_run.finish()
        return


    # Variables for saving the models
    save_dir = os.path.join(os.path.dirname(args.pretrained), "..", "apt")
    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S")
    backbone_str = config['backbone']
    # foresight_in_t = str(config["foresight_args"]["fs_in_t"])
    # foresight_out_t = str(config["foresight_args"]["fs_out_t"])
    observe_test_str = str(int(config["downstream"]["test_feeder_args"]["observe_ratio"]*100))
    orig_model_path = args.resume_checkpoint if args.resume else args.pretrained
    orig_model_name = os.path.basename(orig_model_path).split(".")[0]
    downstream_test_name = config["downstream"]["name"]
    downstream_model_path = args.eval_pretrained_head
    downstream_model_name = os.path.basename(downstream_model_path).split(".")[0]
    downstream_model_name = downstream_model_name[-20:] # to shorten a bit the name just keep the last 20 characters (timestamp)
            
    # Training loop    
    for epoch in range(start_epoch, config["epochs"]):
        # train for one epoch
        train_loss = train(
            train_loader,
            foresight,
            oracle,
            criterion,
            optimizer,
            epoch,
            args,
            wandb_run=wandb_run,
            amp_settings=amp_settings,
            scaler=scaler,
            scheduler=scheduler,
            per_step_scheduler=per_step_scheduler,
            repr_to_3d_head=repr_to_3d_head,
            explicit_reconstruction_criterion=explicit_reconstruction_criterion,
        )
        # evaluate on validation set
        val_loss = validate(
            val_loader,
            foresight,
            oracle,
            criterion,
            epoch,
            args,
            wandb_run=wandb_run,
            amp_settings=amp_settings,
            repr_to_3d_head=repr_to_3d_head,
            explicit_reconstruction_criterion=explicit_reconstruction_criterion,
        )
        
        if not per_step_scheduler:
            scheduler.step(epoch)
            
        # log the train and validation results
        wandb_run.log({
            "train/epoch/step": epoch,
            "train/epoch/loss": float(train_loss),
            "val/epoch/step": epoch,
            "val/epoch/loss": float(val_loss),
        })
        
        # Save the latest checkpoint
        save_path = os.path.join(save_dir, f"last_foresight_ckpt_{backbone_str}_{orig_model_name}-ds_{observe_test_str}_{downstream_test_name}_chkpt{downstream_model_name}-{timestamp}.pth")
        torch.save({
            'epoch': epoch + 1,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'model': foresight.state_dict(),
            'testing_head': testing_head.state_dict(),
            'best_acc1': float(best_acc1),
            'loss': float(val_loss),
            'min_loss': float(best_foresight_loss),
        }, save_path)
        print(f"Saved checkpoint (latest) to {save_path}")
        
        # If best validation loss, save the best checkpoint
        if val_loss < best_foresight_loss:
            best_save_path = save_path.replace("last_foresight_ckpt_", "best_foresight_ckpt_")
            shutil.copy(save_path, best_save_path)
            print(f"Saved checkpoint (best loss) to {best_save_path}")
            
        # Run downstream evaluation
        if epoch % config["downstream_eval_freq"] == 0 or epoch == config["epochs"] - 1:
            testing_head.module.foresight.load_state_dict(foresight.module.state_dict(), strict=True) # (re)initialize the foresight module of the testing head with trained foresight model
            downstream_criterion = nn.CrossEntropyLoss().cuda()
            loss, acc1, acc5, test_auc, test_ap, test_f1_025, test_f1, test_f1_075, test_best_f1, test_best_f1_thr = test_downstream(
                downstream_test_loader, testing_head, downstream_criterion, epoch, args, wandb_run=wandb_run, amp_settings=amp_settings
            )
            print(
                "Downstream validation "
                + format_classification_summary(loss, acc1, acc5, auc=test_auc, ap=test_ap, f1_025=test_f1_025, f1=test_f1, f1_075=test_f1_075, best_f1=test_best_f1, best_f1_thr=test_best_f1_thr)
                + f" (best @1 {best_acc1:.3f})"
            )
            wandb_run.log({
                f"downstream_{downstream_test_name}/epoch/step": epoch + 1,
                f"downstream_{downstream_test_name}/epoch/test_acc1": float(acc1),
                f"downstream_{downstream_test_name}/epoch/test_acc5": float(acc5),
                **binary_wandb_metrics(
                    test_auc,
                    test_ap,
                    f1_025=test_f1_025,
                    f1=test_f1,
                    f1_075=test_f1_075,
                    best_f1=test_best_f1,
                    best_f1_thr=test_best_f1_thr,
                    prefix=f"downstream_{downstream_test_name}/epoch/test_",
                ),
            })
            
            # If best downstream validation accuracy, save the best checkpoint
            if acc1 > best_acc1:
                best_acc1 = acc1
                best_save_path = save_path.replace("last_foresight_ckpt_", "best_ds_ckpt_")
                shutil.copy(save_path, best_save_path)
                print(f"Saved checkpoint (best downstream) to {best_save_path}")
    return

if __name__ == "__main__":
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    main()