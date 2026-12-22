import argparse
import os
import yaml
from pathlib import Path

def read_yaml(path) -> dict:
    assert(path.endswith(".yaml"))
    with open(path) as yaml_file:
        data = yaml.safe_load(Path(path).read_text())
    return data

def write_yaml(dic, path):
    assert(path.endswith(".yaml"))
    with open(path, "w") as outfile:
        yaml.dump(dic, outfile, sort_keys=False, default_flow_style=False)
        
def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain future prediction model")

    # Config argument: path to a YAML file
    parser.add_argument("--config_path", "-cp", type=str, default="configs/action/ntu60_2d_xsub_linear_dste_shortcut.yaml", help="Path to the YAML configuration file")
    
    # Pretrained argument: path to a checkpoint for the backbone
    parser.add_argument("--pretrained", "-p", type=str, default="checkpoints/backbone/ntu60_2d_xs_j_dste.pth.tar", help="Path to the pretrained backbone checkpoint")
    
    # Resume argument: path to a checkpoint directory for the full model (backone, foresight, head)
    parser.add_argument("--resume", "-r", type=str, default=None, help="Path to checkpoint directory to resume from (must contain .pth and matching config)")
    
    # Evaluate only, do not train
    parser.add_argument("--evaluate", "-e", action="store_true", default=False, help="Evaluate only, do not train")

    # Scratch head, do not load the head from the checkpoint
    parser.add_argument("--scratch_head", "-sh", action="store_true", default=False, help="Scratch head, do not load the head from the checkpoint")

    # Scratch foresight, do not load the foresight module from the checkpoint
    parser.add_argument("--scratch_foresight", "-sf", action="store_true", default=False, help="Scratch foresight, do not load the foresight module from the checkpoint, just load the backbone from --pretrained")

    # use wandb or not
    parser.add_argument("--use_wandb", "-uw", action="store_true", default=False, help="Use Weights & Biases logging")
    
    # project name
    parser.add_argument("--project_name", "-pn", type=str, default="", help="Project name")
    
    # number of workers
    parser.add_argument("--num_workers", "-nw", type=int, default=-1, help="Number of workers for dataloader (default: auto)")

    # force resume config
    parser.add_argument("--force_resume_config", "-frc", action="store_true", default=False, help="Force resume config, even if it does not match the current config")

    # disable amp
    parser.add_argument("--disable_amp", "-da", action="store_true", default=False, help="Disable AMP")

    # overwrite arguments
    parser.add_argument('-O', action='append', default=[])
    
    opts = parser.parse_args()
    
    # Validate config_path file exists and is a YAML file
    if not opts.config_path.endswith((".yaml", ".yml")):
        parser.error(f"Config file must be a YAML file (.yaml or .yml): {opts.config_path}")
    if not os.path.isfile(opts.config_path):
        parser.error(f"Config file does not exist: {opts.config_path}")
        
    # check there is a resume checkpoint if evaluate
    if opts.evaluate and opts.resume is None:
        parser.error("Resume checkpoint is required for evaluation")
        
    if opts.scratch_head:
        # assert(opts.resume is not None), "Resume checkpoint is required for scratch head"
        assert("foresight" in opts.pretrained.lower()), "Scratch head is only used with foresight checkpoints"
    
    # Load the specified config_path
    opts.config = read_yaml(opts.config_path)
    
    # Overwrite arguments using -O
    print("Got overwrite arguments: ", opts.O)
    for overwrite_arg in opts.O:
        key, value = overwrite_arg.split("=")
        if "," in value:
            # value cast to list
            value_list_str = value.split(",")
            value_list = []
            for v in value_list_str:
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
            # assert(len(key.split("/")) == 2), f"Invalid key: {key} maximum 1 '/' allowed"
            key,subkey = key.split("/")
            assert(key in opts.config and subkey in opts.config[key]), f"Key {key}/{subkey} not found in config"
            casted_value = cast_value_to_type(value) if cast_value_to_type is not None else type(opts.config[key][subkey])(value) # original type if not specified
            print(f"Overwriting {key}/{subkey} with {casted_value} (original : {opts.config[key][subkey]})")
            opts.config[key][subkey] = casted_value
        
        elif "/" in key and len(key.split("/")) == 3:
            key,subkey,subsubkey = key.split("/")
            assert(key in opts.config and subkey in opts.config[key] and subsubkey in opts.config[key][subkey]), f"Key {key}/{subkey}/{subsubkey} not found in config"
            casted_value = cast_value_to_type(value) if cast_value_to_type is not None else type(opts.config[key][subkey][subsubkey])(value) # original type if not specified
            print(f"Overwriting {key}/{subkey}/{subsubkey} with {casted_value} (original : {opts.config[key][subkey][subsubkey]})")
            opts.config[key][subkey][subsubkey] = casted_value
        
        elif "/" in key and len(key.split("/")) > 3:
            raise ValueError(f"Invalid key: {key} maximum 2 '/' allowed")
        
        else:
            assert(key in opts.config), f"Key {key} not found in config"
            casted_value = cast_value_to_type(value) if cast_value_to_type is not None else type(opts.config[key])(value) # original type if not specified
            print(f"Overwriting {key} with {casted_value} (original : {opts.config[key]})")
            opts.config[key] = casted_value
    
    # Validate pretrained checkpoint if provided
    if opts.pretrained is not None:
        if not os.path.isfile(opts.pretrained):
            parser.error(f"Pretrained checkpoint file does not exist: {opts.pretrained}")

    # Validate resume checkpoint if provided
    if opts.resume is not None:
        # Check directory exists
        if not os.path.isdir(opts.resume) and not os.path.isfile(opts.resume):
            parser.error(f"Resume checkpoint directory or file does not exist: {opts.resume}")
        
        if os.path.isfile(opts.resume):
            resume_split = opts.resume.split("/")
            opts.resume = "/".join(resume_split[:-1])
            pth_file = resume_split[-1]
            
            print(f"Loading checkpoint from directory: {opts.resume} and file: {pth_file}")
        else:
            # Check for .pth file in the directory
            pth_files = [f for f in os.listdir(opts.resume) if f.endswith(".pth")]
            if not pth_files:
                parser.error(f"No .pth checkpoint file found in resume directory: {opts.resume}")
            pth_file = pth_files[0]
            
        # Check for config file in the checkpoint directory
        # checkpoint_config_candidates = [
        #     f for f in os.listdir(opts.resume) 
        #     if f.endswith((".yaml", ".yml"))
        # ]
        # if not checkpoint_config_candidates:
        #     parser.error(f"No config file (.yaml/.yml) found in resume directory: {opts.resume}")
        # elif len(checkpoint_config_candidates) > 1:
        #     parser.error(f"Multiple config files (.yaml/.yml) found in resume directory: {opts.resume}")
            
        # Load checkpoint config and compare with specified config
        # checkpoint_config_path = os.path.join(opts.resume, checkpoint_config_candidates[0])
        # checkpoint_config = read_yaml(checkpoint_config_path)
        
        # Verify all keys match between specified config and checkpoint config
        # mismatched_keys = []
        # for key in opts.config:
        #     if key not in checkpoint_config:
        #         mismatched_keys.append(f"Key '{key}' missing in checkpoint config")
        #     elif opts.config[key] != checkpoint_config[key]:
        #         mismatched_keys.append(
        #             f"Key '{key}': specified={opts.config[key]}, checkpoint={checkpoint_config[key]}"
        #         )
        
        # for key in checkpoint_config:
        #     if key not in opts.config:
        #         mismatched_keys.append(f"Key '{key}' in checkpoint config but missing in specified config")
        
        # if mismatched_keys:
        #     if opts.force_resume_config:
        #         print("Force resume config, even if it does not match the current config")
        #     else:
        #         error_msg = "Config mismatch between specified config and checkpoint config:\n"
        #         error_msg += "\n".join(f"  - {m}" for m in mismatched_keys)
        #         parser.error(error_msg)
            
        # Store the checkpoint path for the .pth file
        opts.resume_checkpoint = os.path.join(opts.resume, pth_file)
        print(f"Resume checkpoint path: {opts.resume_checkpoint}")
    
    return opts
