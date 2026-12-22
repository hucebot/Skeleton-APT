def get_pretraining_set(opts):
    raise NotImplementedError("get_pretraining_set is not implemented")
    if 'uav' in opts.name:
        from feeder.feeder_uav_pretrain import Feeder
        training_data = Feeder(**opts.train_feeder_args)
    elif '2d' in opts.name:
        from feeder.feeder_ntu2d_pretrain import Feeder
        training_data = Feeder(**opts.train_feeder_args)
    elif 'ntu' in opts.name:
        from feeder.feeder_pretraining import Feeder
        training_data = Feeder(**opts.train_feeder_args)
    elif 'pkuv2' in opts.name:
        from feeder.feeder_v2_pretrain import Feeder
        training_data = Feeder(**opts.train_feeder_args)
    return training_data


def get_finetune_training_set(opts):
    if 'hui360' in opts['name'] and '2d' in opts['name']:
        from datasets.hui360_down import HUI360_2D_Dataset
        data = HUI360_2D_Dataset(**opts['train_feeder_args'])

    elif 'ntu' in opts['name'] and '2d' in opts['name']:
        from datasets.ntu2d_down import NTU_2D_Dataset
        data = NTU_2D_Dataset(**opts['train_feeder_args'])

    elif 'ucla' in opts['name']:
        from datasets.ucla_down import UCLA_3D_Dataset
        data = UCLA_3D_Dataset(**opts['train_feeder_args'])

    elif 'uav' in opts['name']:
        raise NotImplementedError("get_finetune_training_set is not implemented for UAV")
        from feeder.feeder_uav_down import Feeder
        data = Feeder(**opts['train_feeder_args'])

    elif 'ntu' in opts['name']:
        from datasets.ntu3d_down import NTU_3D_Dataset
        data = NTU_3D_Dataset(**opts['train_feeder_args'])

    elif 'pkuv2' in opts['name']:
        raise NotImplementedError("get_finetune_training_set is not implemented for PKUV2")
        from feeder.feeder_v2_down import Feeder
        data = Feeder(**opts['train_feeder_args'])
        
    elif 'pkuv1' in opts['name']:
        raise NotImplementedError("get_finetune_training_set is not implemented for PKUV1")
        from feeder.feeder_v1_train import Feeder
        data = Feeder(**opts['train_feeder_args'])
        
    else:
        raise ValueError(f"Invalid dataset name: {opts['name']}")
    
    return data

def get_finetune_validation_set(opts):

    if 'hui360' in opts['name'] and '2d' in opts['name']:
        from datasets.hui360_down import HUI360_2D_Dataset
        data = HUI360_2D_Dataset(**opts['test_feeder_args'])

    elif 'ntu' in opts['name'] and '2d' in opts['name']:
        from datasets.ntu2d_down import NTU_2D_Dataset
        data = NTU_2D_Dataset(**opts['test_feeder_args'])
        
    elif 'ucla' in opts['name']:
        from datasets.ucla_down import UCLA_3D_Dataset
        data = UCLA_3D_Dataset(**opts['test_feeder_args'])

    elif 'uav' in opts['name']:
        raise NotImplementedError("get_finetune_validation_set is not implemented for UAV")
        from feeder.feeder_uav_down import Feeder
        data = Feeder(**opts['test_feeder_args'])

    elif 'ntu' in opts['name']:
        from datasets.ntu3d_down import NTU_3D_Dataset
        data = NTU_3D_Dataset(**opts['test_feeder_args'])

    elif 'pkuv2' in opts['name']:
        raise NotImplementedError("get_finetune_validation_set is not implemented for PKUV2")
        from feeder.feeder_v2_down import Feeder
        data = Feeder(**opts['test_feeder_args'])
        
    elif 'pkuv1' in opts['name']:
        raise NotImplementedError("get_finetune_validation_set is not implemented for PKUV1")
        from feeder.feeder_v1_val import Feeder
        data = Feeder(**opts['test_feeder_args'])
    
    else:
        raise ValueError(f"Invalid dataset name: {opts['name']}")
        
    return data

def get_foresight_training_set(opts):
    if 'hui360' in opts['name'] and '2d' in opts['name']:
        from datasets.hui360_down import HUI360_2D_Dataset
        data = HUI360_2D_Dataset(**opts['train_feeder_args'])

    elif 'ntu' in opts['name'] and '2d' in opts['name']:
        from datasets.ntu2d_down import NTU_2D_Dataset
        data = NTU_2D_Dataset(**opts['train_feeder_args'])
    
    elif 'ucla' in opts['name']:
        from datasets.ucla_down import UCLA_3D_Dataset
        data = UCLA_3D_Dataset(**opts['train_feeder_args'])
    
    elif "h36m" in opts['name']:
        from datasets.h36m_mb import H36M_MB_Dataset
        data = H36M_MB_Dataset(**opts['train_feeder_args'])

    elif "amass" in opts['name']:
        from datasets.amass_mb import AMASS_MB_Dataset
        data = AMASS_MB_Dataset(**opts['train_feeder_args'])
        
    elif 'ntu' in opts['name']:
        from datasets.ntu3d_down import NTU_3D_Dataset
        data = NTU_3D_Dataset(**opts['train_feeder_args'])
    
    else:
        raise ValueError(f"Invalid dataset name: {opts['name']}")
        
    
    return data

def get_foresight_validation_set(opts):
    if 'hui360' in opts['name'] and '2d' in opts['name']:
        from datasets.hui360_down import HUI360_2D_Dataset
        data = HUI360_2D_Dataset(**opts['test_feeder_args'])

    elif 'ntu' in opts['name'] and '2d' in opts['name']:
        from datasets.ntu2d_down import NTU_2D_Dataset
        data = NTU_2D_Dataset(**opts['test_feeder_args'])
    
    elif 'ucla' in opts['name']:
        from datasets.ucla_down import UCLA_3D_Dataset
        data = UCLA_3D_Dataset(**opts['test_feeder_args'])
    
    elif "h36m" in opts['name']:
        from datasets.h36m_mb import H36M_MB_Dataset
        data = H36M_MB_Dataset(**opts['test_feeder_args'])
    
    elif "amass" in opts['name']:
        raise NotImplementedError("get_foresight_validation_set is not implemented for AMASS")
    
    elif 'ntu' in opts['name']:
        from datasets.ntu3d_down import NTU_3D_Dataset
        data = NTU_3D_Dataset(**opts['test_feeder_args'])
    
    else:
        raise ValueError(f"Invalid dataset name: {opts['name']}")
    
    return data
