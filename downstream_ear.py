import argparse
import os
import random
import shutil
import time
import warnings

from sympy import true
import torch
import torch.nn as nn
import torch.nn.parallel
import torch.backends.cudnn as cudnn
import torch.optim
import torch.utils.data
import numpy as np
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm
from millify import millify
import multiprocessing
from tools.parser_downstream_ear import parse_args
from dataset import get_finetune_training_set, get_finetune_validation_set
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
    count_model_parameters,
)
from torch.utils.data import ConcatDataset, RandomSampler


def create_wandb_logger_ear(args, config: dict):
    import wandb

    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S")
    run_name = f"downstream_ear_{config.get('name', 'exp')}_{config.get('modality', 'mod')}_{config.get('backbone', 'bb')}_{timestamp}"
    project_name = (args.project_name + "downstream-ear") if getattr(args, "project_name", "") else "downstream-ear"

    wandb_run = wandb.init(
        project=project_name,
        name=run_name,
        config=_make_wandb_config(args, config),
    )

    wandb_run.define_metric("train/epoch/*", step_metric="train/epoch/step")
    wandb_run.define_metric("train/iter/*", step_metric="train/iter/step")
    wandb_run.define_metric("val/epoch/*", step_metric="val/epoch/step")
    wandb_run.define_metric("val/iter/*", step_metric="val/iter/step")
    print(f"Wandb initialized: {wandb.run.url}")
    return wandb_run


@torch.no_grad()
def init_shortcut_dataset_from_loader(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    amp_settings: dict | None = None,
):
    """
    Make a single deterministic pass over `loader` (expected shuffle=False) and
    cache for each sample its representation and label.
    """
    data_time = AverageMeter('Data', ':6.3f')
    model.eval()

    reps = []
    labels = []
    end = time.time()
    pbar = tqdm(enumerate(loader), total=len(loader), desc="Caching representations")
    for batch_idx, (jt, js, bt, bs, mt, ms, data, _, _, _, _, _, _, _, replace_mask, target) in pbar:
        
        data_time.update(time.time() - end)
        jt = jt.float().cuda(non_blocking=True)
        js = js.float().cuda(non_blocking=True)
        bt = bt.float().cuda(non_blocking=True)
        bs = bs.float().cuda(non_blocking=True)
        mt = mt.float().cuda(non_blocking=True)
        ms = ms.float().cuda(non_blocking=True)
        data = data.float().cuda(non_blocking=True)
        replace_mask = replace_mask.bool().cuda(non_blocking=True)
        target = target.long().cuda(non_blocking=True)

        # Ask the downstream model for the pre-FC representation.
        amp_settings = amp_settings or {"enabled": False}
        with _autocast_ctx(amp_settings):
            y = model(jt, js, bt, bs, mt, ms, data, replace_mask=replace_mask, ret_repr=True) 
        
        if type(y) == tuple:
            bs = y[0].shape[0]
            for k in range(bs):
                rep = tuple([y[0][k].detach().to("cpu"), y[1][k].detach().to("cpu")])
                reps.append(rep)
        else:
            bs = y.shape[0]
            for k in range(bs):
                reps.append(y[k].detach().to("cpu"))
                
        labels.append(target.detach().to("cpu"))
        
        pbar.set_postfix({
            'Data Time': f'{data_time.avg:.4f}',
        })
        end = time.time()

    # reps = torch.cat(reps, dim=0).contiguous()
    labels = torch.cat(labels, dim=0).contiguous()
    return ShortcutReprDataset(reps, labels)

def main():
    args = parse_args()
    if args.num_workers == -1:
        args.num_workers = multiprocessing.cpu_count() - 1
    print(f"Using {args.num_workers} workers")
    main_worker(args)


def main_worker(args):
    config = args.config
        
    if config['backbone'] == 'DSTE':
        from model.DSTE import Downstream
        model = Downstream(**config['encoder_args'], modality=config['modality'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
    elif config['backbone'] == 'STTR':
        raise NotImplementedError("STTR is not implemented")
        from model.STTR import Downstream
        model = Downstream(**config['encoder_args'], modality=config['modality'], **config['head_args'])
    elif config['backbone'] == 'DSTFormer':
        from model.DSTFormer import Downstream
        model = Downstream(**config['encoder_args'], modality=config['modality'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
    elif config['backbone'] == 'InfoGCN':
        from model.infogcn import Downstream
        model = Downstream(**config['encoder_args'], modality=config['modality'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
        
    elif config['backbone'] == 'DSTE+Foresight':
        from model.DSTE import DownstreamWithForesight
        model = DownstreamWithForesight(modality=config['modality'], **config['encoder_args'], **config['foresight_args'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
    elif config['backbone'] == 'STTR+Foresight':
        raise NotImplementedError("STTR+Foresight is not implemented")
        from model.STTR import DownstreamWithForesight
        model = DownstreamWithForesight(modality=config['modality'], **config['encoder_args'], **config['foresight_args'], **config['head_args'])
    elif config['backbone'] == 'DSTFormer+Foresight':
        from model.DSTFormer import DownstreamWithForesight
        model = DownstreamWithForesight(modality=config['modality'], **config['encoder_args'], **config['foresight_args'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
    elif config['backbone'] == 'InfoGCN+Foresight':
        from model.infogcn import DownstreamWithForesight
        model = DownstreamWithForesight(modality=config['modality'], **config['encoder_args'], **config['foresight_args'], **config['head_args'], bb_learnable_future_masks=config['bb_learnable_future_masks'])
        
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
        
    
    # Freeze all layers but the last fc if not full finetuning
    if config['full_ft'] == "":
        print("Freezing all layers but the last fc")
        # freeze all layers but the last fc
        for name, param in model.named_parameters():
            if not name.startswith('fc'):
                param.requires_grad = False
    else:
        if "backbone" in config['full_ft'] and "foresight" in config['full_ft']:
            print("Finetuning all layers")
            
        elif config["full_ft"] == "foresight":
            for name, param in model.named_parameters():
                if name.startswith('fc'):
                    param.requires_grad = True
                elif "foresight" in name and "backbone" not in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
                    
        elif config["full_ft"] == "backbone":
            for name, param in model.named_parameters():
                if name.startswith('fc'):
                    param.requires_grad = True
                elif "backbone" in name:
                    param.requires_grad = True
                else:
                    param.requires_grad = False
        else:
            raise ValueError(f"Invalid full_ft: {config['full_ft']} (expected 'backbone', 'foresight' or 'backbone,foresight' or empty string)")
                    
        
    # init the fc layer
    model.fc.weight.data.normal_(mean=0.0, std=0.01)
    model.fc.bias.data.zero_()

    start_epoch = 0
    if args.resume:
        # resume the full model from the checkpoint
        checkpoint = torch.load(args.resume_checkpoint, map_location="cpu", weights_only=False)
        state_dict = checkpoint['model']
        start_epoch = checkpoint['epoch']
        print(f"Resuming from epoch {start_epoch}")
        state_dict = remove_module_prefix(state_dict)        
        msg = model.load_state_dict(state_dict, strict=True) # strict loading because we want to load the full model
    else:
        # load the pretrained backbone
        if config['backbone'] in ('DSTE+Foresight', 'DSTFormer+Foresight', 'InfoGCN+Foresight'):
            
            if args.scratch_foresight:
                # initialize foresight module from scratch, and use the pretrained backbone only
                
                if config['backbone'] == 'DSTFormer+Foresight':
                    checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
                    if "model_pos" in checkpoint.keys():
                        state_dict = checkpoint['model_pos']
                        state_dict = remove_module_prefix(state_dict)
                        state_dict = add_backbone_prefix(state_dict)
                    elif "model" in checkpoint.keys():
                        # comes from an ActioNet model of MotionBERT (ie finetuned on NTU sthg), already has a backbone prefix
                        state_dict = checkpoint['model']
                        state_dict = remove_module_prefix(state_dict)      
                                  
                    msg = model.foresight.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
                    assert(all("head" in key for key in msg.unexpected_keys)), "Unexpected keys should contain 'head'"
                    
                elif config['backbone'] == 'InfoGCN+Foresight':
                    from model.infogcn import load_infogcn_state_dict
                    state_dict = load_infogcn_state_dict(args.pretrained)
                    state_dict = add_backbone_prefix(state_dict)
                    msg = model.foresight.load_state_dict(state_dict, strict=False)
                    assert(all("decoder" in key for key in msg.unexpected_keys)), "Unexpected keys should contain 'decoder'"
                    
                elif config['backbone'] == 'DSTE+Foresight':
                    checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
                    state_dict = checkpoint['state_dict']
                    state_dict = remove_module_prefix(state_dict)
                    msg = model.foresight.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
                    assert(all("_proj" in key for key in msg.unexpected_keys)), "Unexpected keys should contain '_proj'"    
                    
                
            else:
                # initialize the backbone and foresight module from the pretrained checkpoint (from pretrain_foresight.py)
                
                checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
                
                state_dict = checkpoint['model']
                state_dict = remove_module_prefix(state_dict)
                
                if not args.scratch_head:
                    # if scratch head, just keep the base init of the FC weights
                    testing_head_state_dict = checkpoint['testing_head']
                    testing_head_state_dict = remove_module_prefix(testing_head_state_dict)
                    
                    msg = model.load_state_dict(testing_head_state_dict, strict=True) # load the full testing head from the foresight checkpoint (the backbone and foresight module might not be the good ones - because model is saved before loading their last version, so we reload right after)
                
                msg = model.foresight.load_state_dict(state_dict, strict=True) # should be exact for the foresight part
                fs_args = config.get("foresight_args", {})
                print(
                    "Foresight checkpoint loaded. "
                    f"fs_masking_mode={fs_args.get('fs_masking_mode', 'replace')}"
                )
                
        elif config['backbone'] == 'DSTFormer':
            checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
            if "model_pos" in checkpoint.keys():
                state_dict = checkpoint['model_pos']
                state_dict = remove_module_prefix(state_dict)
                state_dict = add_backbone_prefix(state_dict)
            elif "model" in checkpoint.keys():
                # comes from an ActioNet model of MotionBERT (ie finetuned on NTU sthg), already has a backbone prefix
                state_dict = checkpoint['model']
                state_dict = remove_module_prefix(state_dict)                
            msg = model.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
            assert(all("head" in key for key in msg.unexpected_keys)), "Unexpected keys should contain 'head'"

        elif config['backbone'] == 'InfoGCN':
            from model.infogcn import load_infogcn_state_dict
            state_dict = load_infogcn_state_dict(args.pretrained)
            state_dict = add_backbone_prefix(state_dict)
            msg = model.load_state_dict(state_dict, strict=False)
            print("Loaded pretrained backbone with message :", msg)
            assert(all("decoder" in key for key in msg.unexpected_keys)), "Unexpected keys should contain 'decoder'"
            
        elif config['backbone'] == 'DSTE':
            checkpoint = torch.load(args.pretrained, map_location="cpu", weights_only=False)
            state_dict = checkpoint['state_dict']
            state_dict = remove_module_prefix(state_dict)
            msg = model.load_state_dict(state_dict, strict=False) # no strict loading because we want to load the pretrained backbone only
            assert(all("_proj" in key for key in msg.unexpected_keys)), "Unexpected keys should contain '_proj'"    
            
        else:
            raise ValueError(f"Invalid backbone: {config['backbone']}")

        print("Loaded pretrained backbone with message :", msg)

        if args.scratch_foresight:
            assert(all(key.startswith("fc.") or key.startswith("skel_fs") for key in msg.missing_keys)), "Missing keys should start with 'fc.' or skel_fs"
        else:
            if (config['bb_learnable_future_masks'] and (config["backbone"] == "DSTFormer" or config["backbone"] == "DSTE")):
                assert( all((key.startswith("fc.") or key.startswith("future_mask_token")) for key in msg.missing_keys) ), "Missing keys should start with 'fc.' or 'future_mask_token'"           
            else:
                assert(all((key.startswith("fc.") or key.startswith("backbone.z_prior")) for key in msg.missing_keys)), "Missing keys should start with 'fc.' or 'backbone.z_prior'"


    model = nn.DataParallel(model)
    model = model.cuda()

    # define loss function (criterion) and optimizer
    criterion = nn.CrossEntropyLoss().cuda()

    amp_settings = _resolve_amp_settings() if not args.disable_amp else {"enabled": False}
    use_scaler = amp_settings["enabled"] and amp_settings["dtype"] == torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    print(
        "AMP:",
        "enabled" if amp_settings["enabled"] else "disabled",
        f"dtype={amp_settings.get('dtype')}" if amp_settings["enabled"] else "",
    )

    # define optimizer
    # Split parameters into optimizer groups when full finetuning.
    # - head: `fc.*`
    # - foresight: `foresight.*` (only for *+Foresight backbones)
    # - backbone: everything else
    #
    # Note: after wrapping with DataParallel, names are prefixed with "module.".
    lr_head = config.get("learning_rate_head", config.get("learning_rate"))
    if lr_head is None:
        raise KeyError("Missing config key `learning_rate_head` (or legacy `learning_rate`).")
    lr_backbone = config.get("learning_rate_backbone", lr_head)
    lr_foresight = config.get("learning_rate_foresight", lr_backbone)

    def _strip_dp_prefix(n: str) -> str:
        return n[len("module."):] if n.startswith("module.") else n

    trainable_named_params = [(n, p) for (n, p) in model.named_parameters() if p.requires_grad]

    if config["full_ft"] != "":
        head_params = []
        foresight_params = []
        backbone_params = []
        for name, p in trainable_named_params:
            n = _strip_dp_prefix(name)
            if n.startswith("fc."):
                head_params.append(p)
            elif n.startswith("foresight.") and not "backbone" in n:
                foresight_params.append(p)
            else:
                backbone_params.append(p)

        param_groups = []
        if backbone_params and 'backbone' in config['full_ft']:
            param_groups.append({"params": backbone_params, "lr": lr_backbone})
        if foresight_params and 'foresight' in config['full_ft']:
            param_groups.append({"params": foresight_params, "lr": lr_foresight})
        if head_params:
            param_groups.append({"params": head_params, "lr": lr_head})

        if not param_groups:
            raise RuntimeError(f"No trainable parameters found for optimizer (full_ft={config['full_ft']}).")
        parameters = param_groups
        print(
            f"Optimizer param groups (full_ft={config['full_ft']}): "
            f"backbone={len(backbone_params)} @ lr={lr_backbone}, "
            f"foresight={len(foresight_params)} @ lr={lr_foresight}, "
            f"head={len(head_params)} @ lr={lr_head}"
        )
    else:
        # FC-only training: keep a single group using the head LR.
        parameters = [p for (_, p) in trainable_named_params]
        print(f"Optimizer params (full_ft={config['full_ft']}): {len(parameters)} @ lr_head={lr_head}")
    
    if config['optimizer'] == 'AdamW':
        optimizer = torch.optim.AdamW(parameters, lr_head,
                                weight_decay=config['weight_decay'])
    elif config['optimizer'] == 'SGD':
        optimizer = torch.optim.SGD(parameters, lr_head,
                                momentum=0.9,
                                weight_decay=config['weight_decay'])
    elif config['optimizer'] == 'Adam':
        optimizer = torch.optim.Adam(parameters, lr_head,
                                weight_decay=config['weight_decay'])
    else:
        raise ValueError(f"Invalid optimizer: {config['optimizer']}")
    
    # define scheduler
    # - multistep: use milestones + gamma
    # - exponential: ignore milestones, use gamma as decay rate
    scheduler_type = str(config.get("scheduler", "multistep")).lower()
    if scheduler_type in {"multistep", "multi_step", "multisteplr", "ms"}:
        scheduler = MultiStepLR(
            optimizer,
            milestones=config["scheduler_milestones"],
            gamma=config["scheduler_gamma"],
        )
    elif scheduler_type in {"exponential", "exp", "exponentiallr"}:
        scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer,
            gamma=config["scheduler_gamma"],
        )
    else:
        raise ValueError(
            f"Invalid scheduler '{config.get('scheduler')}'. "
            "Use 'multistep' or 'exponential'."
        )

    # load the optimizer and scheduler if resuming and not evaluating
    if args.resume and not args.evaluate:
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        
    total_params, trainable_params = count_model_parameters(model)
    print(f"Model has {millify(total_params)} parameters with {millify(trainable_params)} trainable parameters")
    
    ## Data loading code
    multiratio = False
    test_at_ratios = None
    train_observe_ratio_min = None
    train_observe_ratio_max = None
    if type(config["train_feeder_args"]["observe_ratio"]) == float and type(config["test_feeder_args"]["observe_ratio"]) == float:
        # simple case, just load the datasets
        train_dataset = get_finetune_training_set(config) if not args.evaluate else None # dont load the train dataset if evaluating
        val_dataset = get_finetune_validation_set(config)
    else:
        multiratio = True
        test_at_ratios = config["test_feeder_args"]["observe_ratio"]["test_at"]
        train_observe_ratio_min = config["train_feeder_args"]["observe_ratio"]["min"]
        train_observe_ratio_max = config["train_feeder_args"]["observe_ratio"]["max"]
        
        # convert to tuple for the training set (random sample between min and max)
        train_min, train_max = train_observe_ratio_min, train_observe_ratio_max
        config["train_feeder_args"]["observe_ratio"] = (train_min, train_max)
        train_dataset = get_finetune_training_set(config) if not args.evaluate else None # dont load the train dataset if evaluating

        # Too heavy in memory !        
        # # make multiple datasets with the appropriate observe ratios for evaluation
        # val_datasets = []
        # for observe_ratio in test_at_ratios:
        #     config["test_feeder_args"]["observe_ratio"] = observe_ratio
        #     val_datasets.append(get_finetune_validation_set(config))
        
        # Make a single dataset with the first observe ratio and update dynamically
        config["test_feeder_args"]["observe_ratio"] = test_at_ratios[0]
        val_dataset = get_finetune_validation_set(config)
        
    
    trainloader_params = {
            'batch_size': config['batch_size'],
            'shuffle': True,
            'num_workers': args.num_workers,
            'pin_memory': True,
            'prefetch_factor': 4,
            'persistent_workers': True if not multiratio else False
    }
    valloader_params = {
            'batch_size': config["batch_size"],
            'shuffle': False,
            'num_workers': args.num_workers,
            'pin_memory': True,
            'prefetch_factor': 4,
            'persistent_workers': False
    }

    wandb_run = create_wandb_logger_ear(args, config) if args.use_wandb else FakeLogger()
    
    train_samples_count = len(train_dataset) if not args.evaluate else 0
    val_samples_count = len(val_dataset)
    
    train_datasets_list, val_datasets_list = None, None
    if config['use_shortcut_dataset']:
        # assert(not multiratio), "Shortcut dataset is not supported with multiple observe ratios"
        if config['full_ft'] != "":
            raise ValueError("use_shortcut_dataset=true is incompatible with full_ft!=null (FC-only training enforced).")

        # Build deterministic loaders (no shuffling) to cache representations in dataset order.
        cache_train_params = dict(trainloader_params)
        cache_train_params["shuffle"] = False
        cache_val_params = dict(valloader_params)
        cache_val_params["shuffle"] = False

        trainsampler = None
        if multiratio:
            
            if not args.evaluate:
                # Load multiple datasets of training so that we have random observe ratios for each samples
                ntrain_datasets = 10
                train_datasets_list = []
                for i in range(ntrain_datasets):      
                    print(f"Loading train dataset iteration {i} of {ntrain_datasets}")       
                    if config["train_feeder_args"]["partial_padding"] == "rawcrop":
                        # use a single observe ratio to allow for batching
                        train_dataset.observe_ratio = float( (i+1) / ntrain_datasets)
                    cache_train_loader = torch.utils.data.DataLoader(train_dataset, **cache_train_params)
                    train_datasets_list.append(init_shortcut_dataset_from_loader(model, cache_train_loader, amp_settings=amp_settings))

                num_samples = len(train_datasets_list[0])
                train_dataset = ConcatDataset(train_datasets_list)
                trainsampler = RandomSampler(train_dataset, num_samples=num_samples)
                print(f"Samples for training with RandomSampler : {num_samples} (from {len(train_dataset)} samples)")
                trainloader_params["sampler"] = trainsampler
                train_samples_count = num_samples
            
            # Load multiple datasets of validation for each for the test_at_ratios
            val_datasets_list = []
            for (i, observe_ratio) in enumerate(test_at_ratios):
                val_dataset.observe_ratio = observe_ratio
                cache_val_loader = torch.utils.data.DataLoader(val_dataset, **cache_val_params)
                val_datasets_list.append(init_shortcut_dataset_from_loader(model, cache_val_loader, amp_settings=amp_settings))
                
            # do not concat we will exploit them individually
            print(f"val_datasets_list length: {len(val_datasets_list)}")
        
        else:
            cache_train_loader = torch.utils.data.DataLoader(train_dataset, **cache_train_params) if not args.evaluate else None # dont load the train loader if evaluating
            cache_val_loader = torch.utils.data.DataLoader(val_dataset, **cache_val_params)

            # Cache representations once, then train only the FC on cached features.
            train_dataset = init_shortcut_dataset_from_loader(model, cache_train_loader, amp_settings=amp_settings) if not args.evaluate else None # dont load the train dataset if evaluating
            val_dataset = init_shortcut_dataset_from_loader(model, cache_val_loader, amp_settings=amp_settings)

        # Recreate loaders for cached datasets (training can shuffle now).
        trainloader_params["shuffle"] = True if trainsampler is None else False
        valloader_params["shuffle"] = False

    train_loader = torch.utils.data.DataLoader(train_dataset, **trainloader_params) if not args.evaluate else None # dont load the train loader if evaluating
    val_loader = torch.utils.data.DataLoader(val_dataset, **valloader_params)

    wandb_run.log({
        "train/total_parameters": millify(total_params),
        "train/trainable_parameters": millify(trainable_params),
        "train/samples": train_samples_count,
        "val/samples": val_samples_count,
    })

    if args.evaluate:
        
        if multiratio:
            results_by_observe_ratio = {
                "val_loss": [], "val_top1": [], "val_top5": [], "val_auc": [], "val_ap": [], "val_f1_025": [], "val_f1": [], "val_f1_075": [], "val_best_f1": [], "val_best_f1_thr": [], "observe_ratio": [],
            }
            logdict = {"val/epoch/step": start_epoch}
            for (i, observe_ratio) in enumerate(test_at_ratios):
                
                if val_datasets_list is not None:
                    val_loader = torch.utils.data.DataLoader(val_datasets_list[i], **valloader_params)
                else:
                    val_loader.dataset.observe_ratio = observe_ratio
                    val_loader = torch.utils.data.DataLoader(val_loader.dataset, **valloader_params) # recreate the loader because persistent workers will not get the change otherwise

                val_loss, val_top1, val_top5, val_auc, val_ap, val_f1_025, val_f1, val_f1_075, val_best_f1, val_best_f1_thr = validate(
                    val_loader, model, criterion, start_epoch, args, wandb_run=wandb_run, amp_settings=amp_settings
                )
                
                print(
                    f"[obs. {observe_ratio*100}%] Validation "
                    + format_classification_summary(val_loss, val_top1, val_top5, auc=val_auc, ap=val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr)
                )
                results_by_observe_ratio["val_loss"].append(val_loss)
                results_by_observe_ratio["val_top1"].append(float(val_top1))
                results_by_observe_ratio["val_top5"].append(float(val_top5))
                results_by_observe_ratio["observe_ratio"].append(observe_ratio)
                if val_auc is not None:
                    results_by_observe_ratio["val_auc"].append(val_auc)
                    results_by_observe_ratio["val_ap"].append(val_ap)
                    results_by_observe_ratio["val_f1_025"].append(val_f1_025)
                    results_by_observe_ratio["val_f1"].append(val_f1)
                    results_by_observe_ratio["val_f1_075"].append(val_f1_075)
                    results_by_observe_ratio["val_best_f1"].append(val_best_f1)
                    results_by_observe_ratio["val_best_f1_thr"].append(val_best_f1_thr)
                
                # wandb log
                logdict[f"val/epoch/loss_{observe_ratio*100}"] = float(val_loss)
                logdict[f"val/epoch/acc1_{observe_ratio*100}"] = float(val_top1)
                logdict[f"val/epoch/acc5_{observe_ratio*100}"] = float(val_top5)
                logdict.update(binary_wandb_metrics(val_auc, val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr, suffix=f"_{observe_ratio*100}"))
                
            val_loss = np.mean(results_by_observe_ratio["val_loss"])    
            val_top1 = np.mean(results_by_observe_ratio["val_top1"])
            val_top5 = np.mean(results_by_observe_ratio["val_top5"])
            val_auc = np.mean(results_by_observe_ratio["val_auc"]) if results_by_observe_ratio["val_auc"] else None
            val_ap = np.mean(results_by_observe_ratio["val_ap"]) if results_by_observe_ratio["val_ap"] else None
            val_f1_025 = np.mean(results_by_observe_ratio["val_f1_025"]) if results_by_observe_ratio["val_f1_025"] else None
            val_f1 = np.mean(results_by_observe_ratio["val_f1"]) if results_by_observe_ratio["val_f1"] else None
            val_f1_075 = np.mean(results_by_observe_ratio["val_f1_075"]) if results_by_observe_ratio["val_f1_075"] else None
            val_best_f1 = np.mean(results_by_observe_ratio["val_best_f1"]) if results_by_observe_ratio["val_best_f1"] else None
            val_best_f1_thr = np.mean(results_by_observe_ratio["val_best_f1_thr"]) if results_by_observe_ratio["val_best_f1_thr"] else None
            print(
                "Average over obs. "
                + f"{results_by_observe_ratio['observe_ratio']} : "
                + format_classification_summary(val_loss, val_top1, val_top5, auc=val_auc, ap=val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr)
            )
            
            # wandb log
            logdict["val/epoch/loss"] = float(val_loss)
            logdict["val/epoch/acc1"] = float(val_top1)
            logdict["val/epoch/acc5"] = float(val_top5)
            logdict.update(binary_wandb_metrics(val_auc, val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr, prefix="val/epoch/"))
            wandb_run.log(logdict)
            
        else:
            val_loss, val_top1, val_top5, val_auc, val_ap, val_f1_025, val_f1, val_f1_075, val_best_f1, val_best_f1_thr = validate(
                val_loader, model, criterion, start_epoch, args, wandb_run=wandb_run, amp_settings=amp_settings
            )
            print("Validation " + format_classification_summary(val_loss, val_top1, val_top5, auc=val_auc, ap=val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr))
            wandb_run.log({
                "val/epoch/step": start_epoch,
                "val/epoch/loss": float(val_loss),
                "val/epoch/acc1": float(val_top1),
                "val/epoch/acc5": float(val_top5),
                **binary_wandb_metrics(val_auc, val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr, prefix="val/epoch/"),
            })
            
        wandb_run.finish()
        return
    
    # inital_val_loss, inital_val_top1, inital_val_top5 = validate(val_loader, model, criterion, start_epoch, args, wandb_run=wandb_run, amp_settings=amp_settings)
    # print(f"Initial validation accuracy: @1 {inital_val_top1:.3f} @5 {inital_val_top5:.3f} - Loss: {inital_val_loss:.4f}")
    inital_val_loss, inital_val_top1, inital_val_top5 = 1e6, 0.0, 0.0

    best_acc1 = inital_val_top1 if not args.resume else checkpoint['min_loss'] # not a good name for accuracy... should be max_acc1
    val_top1 = 0.0 if not args.resume else checkpoint['current_top1']
    timestamp = time.strftime("%Y_%m_%d_%H_%M_%S")
    for epoch in range(start_epoch, config['epochs']):

        # train for one epoch
        train_loss, train_top1, train_top5 = train(
            train_loader,
            model,
            criterion,
            optimizer,
            epoch,
            args,
            wandb_run=wandb_run,
            amp_settings=amp_settings,
            scaler=scaler,
        )
        
        scheduler.step(epoch)
        
        wandb_run.log({
            "train/epoch/step": epoch,
            "train/epoch/loss": float(train_loss),
            "train/epoch/acc1": float(train_top1),
            "train/epoch/acc5": float(train_top5),
        })


        # evaluate on validation set
        if multiratio and (epoch % config["test_every"] == 0 or epoch == config['epochs'] - 1):
            results_by_observe_ratio = {
                "val_loss": [], "val_top1": [], "val_top5": [], "val_auc": [], "val_ap": [], "val_f1_025": [], "val_f1": [], "val_f1_075": [], "val_best_f1": [], "val_best_f1_thr": [], "observe_ratio": [],
            }
            logdict = {"val/epoch/step": epoch}
            for (i, observe_ratio) in enumerate(test_at_ratios):
                
                if val_datasets_list is not None:
                    val_loader = torch.utils.data.DataLoader(val_datasets_list[i], **valloader_params)
                else:
                    val_loader.dataset.observe_ratio = observe_ratio
                    val_loader = torch.utils.data.DataLoader(val_loader.dataset, **valloader_params) # recreate the loader because persistent workers will not get the change otherwise

                val_loss, val_top1, val_top5, val_auc, val_ap, val_f1_025, val_f1, val_f1_075, val_best_f1, val_best_f1_thr = validate(
                    val_loader, model, criterion, epoch, args, wandb_run=wandb_run, amp_settings=amp_settings
                )
                
                print(
                    f"[obs. {observe_ratio*100}%] Validation "
                    + format_classification_summary(val_loss, val_top1, val_top5, auc=val_auc, ap=val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr)
                )
                results_by_observe_ratio["val_loss"].append(val_loss)
                results_by_observe_ratio["val_top1"].append(float(val_top1))
                results_by_observe_ratio["val_top5"].append(float(val_top5))
                results_by_observe_ratio["observe_ratio"].append(observe_ratio)
                if val_auc is not None:
                    results_by_observe_ratio["val_auc"].append(val_auc)
                    results_by_observe_ratio["val_ap"].append(val_ap)
                    results_by_observe_ratio["val_f1_025"].append(val_f1_025)
                    results_by_observe_ratio["val_f1"].append(val_f1)
                    results_by_observe_ratio["val_f1_075"].append(val_f1_075)
                    results_by_observe_ratio["val_best_f1"].append(val_best_f1)
                    results_by_observe_ratio["val_best_f1_thr"].append(val_best_f1_thr)
                
                # wandb log
                logdict[f"val/epoch/loss_{observe_ratio*100}"] = float(val_loss)
                logdict[f"val/epoch/acc1_{observe_ratio*100}"] = float(val_top1)
                logdict[f"val/epoch/acc5_{observe_ratio*100}"] = float(val_top5)
                logdict.update(binary_wandb_metrics(val_auc, val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr, suffix=f"_{observe_ratio*100}"))
                
            val_loss = np.mean(results_by_observe_ratio["val_loss"])    
            val_top1 = np.mean(results_by_observe_ratio["val_top1"])
            val_top5 = np.mean(results_by_observe_ratio["val_top5"])
            val_auc = np.mean(results_by_observe_ratio["val_auc"]) if results_by_observe_ratio["val_auc"] else None
            val_ap = np.mean(results_by_observe_ratio["val_ap"]) if results_by_observe_ratio["val_ap"] else None
            val_f1_025 = np.mean(results_by_observe_ratio["val_f1_025"]) if results_by_observe_ratio["val_f1_025"] else None
            val_f1 = np.mean(results_by_observe_ratio["val_f1"]) if results_by_observe_ratio["val_f1"] else None
            val_f1_075 = np.mean(results_by_observe_ratio["val_f1_075"]) if results_by_observe_ratio["val_f1_075"] else None
            val_best_f1 = np.mean(results_by_observe_ratio["val_best_f1"]) if results_by_observe_ratio["val_best_f1"] else None
            val_best_f1_thr = np.mean(results_by_observe_ratio["val_best_f1_thr"]) if results_by_observe_ratio["val_best_f1_thr"] else None
            print(
                "Average over obs. "
                + f"{results_by_observe_ratio['observe_ratio']} : "
                + format_classification_summary(val_loss, val_top1, val_top5, auc=val_auc, ap=val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr)
            )
            
            # wandb log
            logdict["val/epoch/loss"] = float(val_loss)
            logdict["val/epoch/acc1"] = float(val_top1)
            logdict["val/epoch/acc5"] = float(val_top5)
            logdict.update(binary_wandb_metrics(val_auc, val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr, prefix="val/epoch/"))
            wandb_run.log(logdict)
            
        elif not multiratio and (epoch % config["test_every"] == 0 or epoch == config['epochs'] - 1):
            val_loss, val_top1, val_top5, val_auc, val_ap, val_f1_025, val_f1, val_f1_075, val_best_f1, val_best_f1_thr = validate(
                val_loader, model, criterion, epoch, args, wandb_run=wandb_run, amp_settings=amp_settings
            )
            wandb_run.log({
                "val/epoch/step": epoch,
                "val/epoch/loss": float(val_loss),
                "val/epoch/acc1": float(val_top1),
                "val/epoch/acc5": float(val_top5),
                **binary_wandb_metrics(val_auc, val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr, prefix="val/epoch/"),
            })

        # remember best acc@1 and save checkpoint
        is_best = val_top1 > best_acc1
        if is_best:
            print("\n Found new best accuracy: ", val_top1)
            best_acc1 = val_top1
            
        save_dir = os.path.join(os.path.dirname(args.pretrained), "..", "downstream")
        observe_ratio_train_str = str(int(config["train_feeder_args"]["observe_ratio"]*100)) if not multiratio else "rand_"+ str(int(train_observe_ratio_min*100)) + "_" + str(int(train_observe_ratio_max*100))
        observe_ratio_eval_str = str(int(config["test_feeder_args"]["observe_ratio"]*100)) if not multiratio else "_".join([str(int(observe_ratio*100)) for observe_ratio in test_at_ratios])
        partial_padding_str = str(config["train_feeder_args"]["partial_padding"])
        backbone_str = config['backbone']
        orig_model_path = args.resume_checkpoint if args.resume else args.pretrained
        orig_model_name = os.path.basename(orig_model_path).split(".")[0]
        if "_foresight_" in orig_model_name:
            # might be too long so cut
            orig_model_name = "FS_"+orig_model_name[-20:]
        
        input_size_str = str(config["train_feeder_args"]["input_size"])
        save_path = os.path.join(save_dir, 
            f"last_classif_ckpt_{config['name']}_{backbone_str}_{orig_model_name}_{input_size_str}_{observe_ratio_train_str}_{observe_ratio_eval_str}_{partial_padding_str}_{timestamp}.pth.tar")
        
        torch.save({
            'epoch': epoch + 1,
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'model': model.state_dict(),
            'min_loss' : best_acc1,
            'max_top1' : best_acc1,
            'current_top1' : val_top1
        }, save_path)
        print(f"Saved best checkpoint to {save_path}")
        
    print(args.pretrained, "class head Final best accuracy", best_acc1)
    wandb_run.finish()


def train(train_loader, model, criterion, optimizer, epoch, args, wandb_run, amp_settings: dict | None = None, scaler=None):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    
    """
    Switch to eval mode:
    Under the protocol of linear classification on frozen features/models,
    it is not legitimate to change any part of the pre-trained model.
    BatchNorm in train mode may revise running mean/std (even if it receives
    no gradient), which are part of the model parameters too.
    """
    #model.eval()
    model.train()
    
    end = time.time()
    pbar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Training [{epoch}]")
    for i, batch in pbar:
        amp_settings = amp_settings or {"enabled": False}
        # Two modes:
        # - full input dataset: (jt, js, bt, bs, mt, ms, data, target)
        # - cached shortcut dataset: (repr, target)
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            short_repr, target = batch
            data_time.update(time.time() - end)
            
            if isinstance(short_repr, tuple) or isinstance(short_repr, list):
                short_repr = tuple(t.float().cuda(non_blocking=True) for t in short_repr)
            else:
                short_repr = short_repr.float().cuda(non_blocking=True)
            
            target = target.long().cuda(non_blocking=True)

            # FC-only forward (no backbone compute), via model shortcut path.
            with _autocast_ctx(amp_settings):
                output = model(None, None, None, None, None, None, None, replace_mask=None, shortcutted_ds_repr=short_repr)
                loss = criterion(output, target)
            batch_size = target.size(0)
        else:
            jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, replace_mask, target = batch # org is unused in downstream training
        
            # measure data loading time
            data_time.update(time.time() - end)
            jt = jt.float().cuda(non_blocking=True)
            js = js.float().cuda(non_blocking=True)
            bt = bt.float().cuda(non_blocking=True)
            bs = bs.float().cuda(non_blocking=True)
            mt = mt.float().cuda(non_blocking=True)
            ms = ms.float().cuda(non_blocking=True)
            data = data.float().cuda(non_blocking=True)
            replace_mask = replace_mask.bool().cuda(non_blocking=True)
            target = target.long().cuda(non_blocking=True)
            
            # compute output
            with _autocast_ctx(amp_settings):
                output = model(jt, js, bt, bs, mt, ms, data, replace_mask=replace_mask)
                loss = criterion(output, target)
            batch_size = jt.size(0)
        
        # measure accuracy and record loss
        num_class = int(getattr(model, "num_class", getattr(model.module, "num_class", 0)))
        acc1, acc5 = accuracy(output, target, topk=(1, min(5, int(num_class))))
        losses.update(loss.item(), batch_size)
        top1.update(acc1[0], batch_size)
        top5.update(acc5[0], batch_size)

        # compute gradient and do SGD step
        optimizer.zero_grad()
        if scaler is not None and getattr(scaler, "is_enabled", lambda: False)():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        # measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        global_step = epoch * len(train_loader) + i
        lr = optimizer.param_groups[0].get("lr", None)

        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{loss.item():.4f}',
            'Data Time': f'{data_time.avg:.4f}',
            'Batch Time': f'{batch_time.avg:.4f}',
            'Avg Loss': f'{losses.avg:.4f}',
            'Top1': f'{top1.avg:.2f}',
            'Top5': f'{top5.avg:.2f}',
        })

    return losses.avg, top1.avg, top5.avg

def validate(val_loader, model, criterion, epoch, args, wandb_run, amp_settings: dict | None = None):
    batch_time = AverageMeter('Time', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    top5 = AverageMeter('Acc@5', ':6.2f')
    num_class = int(getattr(model, "num_class", getattr(model.module, "num_class", 0)))
    binary_eval = num_class == 2
    all_outputs = [] if binary_eval else None
    all_targets = [] if binary_eval else None

    # switch to evaluate mode
    model.eval()
    with torch.no_grad():
        end = time.time()
        pbar = tqdm(enumerate(val_loader), total=len(val_loader), desc=f"Validation [{epoch}]")
        for i, batch in pbar:
            amp_settings = amp_settings or {"enabled": False}
            # Two modes:
            # - full input dataset: (jt, js, bt, bs, mt, ms, data, target)
            # - cached shortcut dataset: (repr, target)
            if isinstance(batch, (list, tuple)) and len(batch) == 2:
                short_repr, target = batch
                                
                if isinstance(short_repr, tuple) or isinstance(short_repr, list):
                    short_repr = tuple(t.float().cuda(non_blocking=True) for t in short_repr)
                else:
                    short_repr = short_repr.float().cuda(non_blocking=True)
                
                target = target.long().cuda(non_blocking=True)
                with _autocast_ctx(amp_settings):
                    output = model(None, None, None, None, None, None, None, replace_mask=None, shortcutted_ds_repr=short_repr)
                    loss = criterion(output, target)
                batch_size = target.size(0)
            else:
                jt, js, bt, bs, mt, ms, data, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_org, replace_mask, target = batch # org is unused in downstream validation
                jt = jt.float().cuda(non_blocking=True)
                js = js.float().cuda(non_blocking=True)
                bt = bt.float().cuda(non_blocking=True)
                bs = bs.float().cuda(non_blocking=True)
                mt = mt.float().cuda(non_blocking=True)
                ms = ms.float().cuda(non_blocking=True)
                data = data.float().cuda(non_blocking=True)
                target = target.long().cuda(non_blocking=True)
                
                # compute output
                with _autocast_ctx(amp_settings):
                    output = model(jt, js, bt, bs, mt, ms, data, replace_mask=replace_mask)
                    loss = criterion(output, target)
                batch_size = jt.size(0)
                
            # measure accuracy and record loss
            acc1, acc5 = accuracy(output, target, topk=(1, min(5, num_class)))
            losses.update(loss.item(), batch_size)
            top1.update(acc1[0], batch_size)
            top5.update(acc5[0], batch_size)
            if binary_eval:
                all_outputs.append(output.detach().cpu())
                all_targets.append(target.detach().cpu())

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            global_step = epoch * len(val_loader) + i

            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{losses.avg:.4f}',
                'Top1 Acc': f'{top1.avg:.2f}',
                'Top5 Acc': f'{top5.avg:.2f}',
            })

        val_auc = val_ap = val_f1_025 = val_f1 = val_f1_075 = val_best_f1 = val_best_f1_thr = None
        if binary_eval and all_outputs:
            val_auc, val_ap, val_f1_025, val_f1, val_f1_075, val_best_f1, val_best_f1_thr = compute_binary_auc_ap(all_outputs, all_targets)

        print(
            "\n EVALUATION: "
            + format_classification_summary(losses.avg, top1.avg, top5.avg, auc=val_auc, ap=val_ap, f1_025=val_f1_025, f1=val_f1, f1_075=val_f1_075, best_f1=val_best_f1, best_f1_thr=val_best_f1_thr)
        )
        
    return losses.avg, top1.avg, top5.avg, val_auc, val_ap, val_f1_025, val_f1, val_f1_075, val_best_f1, val_best_f1_thr

if __name__ == '__main__':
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
