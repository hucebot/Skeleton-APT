"""
H36M MotionBERT-like (pretraining) dataset. 
Using preprocessed files from MotionBERT pre-procesisng scripts
Input files should be like MB3D_f243s81/H36M-SH/[train-test]/0000000X.pkl
"""
import torch
import numpy as np
import glob
import os
import io
import random
import pickle
from torch.utils.data import Dataset
# from lib.data.augmentation import Augmenter3D
# from lib.utils.tools import read_pkl
# from lib.utils.utils_data import flip_data    
import copy
from datasets.datasets_utils import apply_observation_ratio, h36m2coco, random_move, crop_scale_3d, crop_scale, flip_data
from datasets import augmentations

def read_pkl(data_url):
    file = open(data_url,'rb')
    content = pickle.load(file)
    file.close()
    return content

class H36M_MB_Dataset(Dataset):
    def __init__(self, 
                 split, 
                 version, 
                 padding, # confidence, zero or one (default is confidence for H36M)
                 data_root, 
                 l_ratio,
                 input_size,
                 flip, 
                 multiview,
                 mb_preprocess=False,
                 mb_random_move=False,
                 mb_scale_range=None,
                 observe_ratio=1.0,
                 partial_padding="repeat",
                 partial_load=1.0,
                 training=True
                 ):

        assert version in ["3d", "2d"], f"Version must be 3d or 2d, got {version}"
        assert split in ['train', 'test'], f"Split must be train or test, got {split}"
        assert padding in ['confidence', 'zero', 'one'], f"Padding must be confidence, zero or one, got {padding}"

        assert multiview in ["flipped", "cloned", "none"], f"Multiview must be flipped or cloned or none, got {multiview}"
        
        if mb_preprocess:
            assert padding == "one" or padding == "confidence", f"H36M_MB_Dataset padding should be one or confidence when mb_preprocess is True, got {padding}"

        file_list_all = []
        data_path = os.path.join(data_root, "H36M-SH", split)
        motion_list = sorted(os.listdir(data_path))
        for i in motion_list:
            file_list_all.append(os.path.join(data_path, i))
        self.file_list = file_list_all
        
        self.flip = flip
        self.version = version
        self.mb_preprocess = mb_preprocess
        self.mb_random_move = mb_random_move
        self.mb_scale_range = mb_scale_range
        self.observe_ratio = observe_ratio
        self.partial_padding = partial_padding
        self.partial_load = partial_load
        self.l_ratio = l_ratio
        self.input_size = input_size
        self.padding = padding
        self.multiview = multiview
        self.training = training
        
        if isinstance(observe_ratio, tuple):
            assert len(observe_ratio) == 2, f"observe_ratio must be a tuple of two values got {observe_ratio}"
            assert 0.01 <= observe_ratio[0] <= observe_ratio[1] <= 1.0, f"observe_ratio must be in [0.01, 1.0] got {observe_ratio}"
        elif isinstance(observe_ratio, float):
            assert 0.01 <= observe_ratio <= 1.0, f"observe_ratio must be in [0.01, 1.0] got {observe_ratio}"
        else:
            raise ValueError(f"Invalid observe_ratio: {observe_ratio}, expected tuple or float")
        
        # these are COCO bones, copied from ntu2d_down.py not H36M bones !
        self.Bone = [(1, 2), (2, 4), (3,5), (4,6), (5,7), (7,9), (8,10), (9, 11), (10, 8), (11, 9), (12, 14), (13,15), (14, 16), (15, 17), (16,14), (17,15)]
        M = 2 if multiview != "none" else 1
        self.M, self.V, self.C = M, 17, 3 # number of views, number of joints, number of channels
        
        print(len(self.file_list))
        print("l_ratio",self.l_ratio)
        print(f"Observe Ratio = {self.observe_ratio} , l_ratio = {self.l_ratio}")
    
    def __len__(self):
        return int(len(self.file_list) * self.partial_load)

    def get_joint_representation(self, data_numpy, timesteps):
        """
        Get the joint representation of the data.
        Input: data_numpy (C, T, V, M)
        Output: jt (T, M*V*C) i.e (64, 102)
        Output: js (M*V, T*C) i.e (34, 192)
        """
        jt = data_numpy.transpose(1,3,2,0) # T, M, V, C
        jt = jt.reshape(timesteps,self.M*self.V*self.C).astype('float32') # (T, M*V*C) i.e (64, 102)
        js = data_numpy.transpose(3,2,1,0) # M, V, T, C
        js = js.reshape(self.M*self.V, timesteps*self.C).astype('float32') # (M*V, T*C) i.e (34, 192)
        return jt, js
    
    def get_bone_representation(self, data_numpy, timesteps):
        """
        Get the bone representation of the data.
        Input: data_numpy (C, T, V, M)
        Output: bt (T, M*V*C) i.e (64, 102)
        Output: bs (M*V, T*C) i.e (34, 192)
        """
        bone = np.zeros_like(data_numpy)
        for v1,v2 in self.Bone:
            bone[:,:,v1-1,:] = data_numpy[:,:,v1-1,:] - data_numpy[:,:,v2-1,:]
        bt = bone.transpose(1,3,2,0)
        bt = bt.reshape(timesteps,self.M*self.V*self.C).astype('float32')
        bs = bone.transpose(3,2,1,0)
        bs = bs.reshape(self.M*self.V, timesteps*self.C).astype('float32')
        return bt, bs
    
    def get_motion_representation(self, data_numpy, timesteps):
        """
        Get the motion representation of the data.
        Input: data_numpy (C, T, V, M)
        Output: mt (T, M*V*C) i.e (64, 102)
        Output: ms (M*V, T*C) i.e (34, 192)
        """
        motion = np.zeros_like(data_numpy) 
        motion[:,:-1,:,:] = data_numpy[:,1:,:,:] - data_numpy[:,:-1,:,:]  
        mt = motion.transpose(1,3,2,0)
        mt = mt.reshape(timesteps,self.M*self.V*self.C).astype('float32')
        ms = motion.transpose(3,2,1,0)
        ms = ms.reshape(self.M*self.V, timesteps*self.C).astype('float32')
        return mt, ms

    def __getitem__(self, index):
        'Generates one sample of data'
        # Select sample
        file_path = self.file_list[index]
        motion_file = read_pkl(file_path)
        motion_3d = motion_file["data_label"]  
        motion_2d = motion_file["data_input"]
        motion = motion_3d if self.version == "3d" else motion_2d
        label = 0 # fake label


        if self.flip and random.random() > 0.5:     # Training augmentation - random flipping
            motion = flip_data(motion) 
        
        motion = motion[None, ...] # M, T, V, C (add M dimension with M=1)
        
        if self.multiview == "flipped":
            motion = np.concatenate((motion, flip_data(motion)), axis=0)
        elif self.multiview == "cloned":
            motion = np.concatenate((motion, motion), axis=0)
        elif self.multiview != "none":
            raise ValueError(f"Invalid multiview, expected 'flipped', 'cloned' or 'none', got {self.multiview}")

        if not self.mb_preprocess:
            # convert to coco, when used with something else than MotionBERT (like FoundSkel)
            motion = h36m2coco(motion)
        
        if self.padding == "confidence" or self.version == "3d":
            pass
        elif self.padding == "zero":
            motion[..., 2] = 0 # confidence
        elif self.padding == "one":
            motion[..., 2] = 1 # confidence
        else:
            raise ValueError(f"Invalid padding, expected 'confidence', 'zero' or 'one', got {self.padding}")
                
        data_numpy = motion.transpose(3, 1, 2, 0) # (M, T, V, C) -> (C, T, V, M)

        if isinstance(self.observe_ratio, tuple):
            if self.training:
                current_observe_ratio = np.random.uniform(low=self.observe_ratio[0], high=self.observe_ratio[1])
            else:
                observe_ratio_steps = np.linspace(self.observe_ratio[0], self.observe_ratio[1], 10)
                current_observe_ratio = observe_ratio_steps[index % len(observe_ratio_steps)]
        else:
            current_observe_ratio = self.observe_ratio
                
        # do the resampling here for both FoundSkel and MotionBERT like loading
        number_of_frames = data_numpy.shape[1]
        data_numpy = augmentations.crop_subsequence(data_numpy, number_of_frames, self.l_ratio, self.input_size) # (3, number_of_frames, 17, 2) to (3, input_size, 17, 2) ie C, T, V, M 

        if self.mb_preprocess and self.mb_random_move:
            # do it before the observation ratio so that it is the same movement in data and data_org
            data_numpy = data_numpy.transpose([3, 1, 2, 0]) # (C, T, V, M) -> (M, T, V, C)
            data_numpy = random_move(data_numpy)
            data_numpy = data_numpy.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M)

        # save the original data for later use
        data_numpy_org = data_numpy.copy() # (C, T, V, M)
        Torg = data_numpy_org.shape[1]
        Tpast = int(Torg * current_observe_ratio)
        
        data_numpy = apply_observation_ratio(data_numpy, current_observe_ratio, self.partial_padding) # (C, Tcut, V, M) Tcut can be shorter than T if rawcrop is used
        Tcut = data_numpy.shape[1]

        if self.mb_preprocess:
            data_numpy = data_numpy.transpose([3, 1, 2, 0]) # (C, T, V, M) -> (M, T, V, C)
            data_numpy_org = data_numpy_org.transpose([3, 1, 2, 0]) # (C, T, V, M) -> (M, T, V, C)
            if self.mb_scale_range:
                ratio = np.random.uniform(low=self.mb_scale_range[0], high=self.mb_scale_range[1], size=1)[0]
                if self.version == "3d":
                    data_numpy = crop_scale_3d(data_numpy, scale_range=self.mb_scale_range)
                    data_numpy_org = crop_scale_3d(data_numpy_org, scale_range=self.mb_scale_range)
                else:
                    data_numpy = crop_scale(data_numpy, scale_range=self.mb_scale_range, force_ratio=ratio)
                    data_numpy_org = crop_scale(data_numpy_org, scale_range=self.mb_scale_range, force_ratio=ratio)
            data_numpy = data_numpy.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M)
            data_numpy_org = data_numpy_org.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M)

        self.T = Tcut # should not change but just in case
        jt, js = self.get_joint_representation(data_numpy, timesteps = Tcut)
        bt, bs = self.get_bone_representation(data_numpy, timesteps = Tcut)
        mt, ms = self.get_motion_representation(data_numpy, timesteps = Tcut)
        
        self.T = Torg # should not change but just in case
        jt_org, js_org = self.get_joint_representation(data_numpy_org, timesteps = Torg)
        bt_org, bs_org = self.get_bone_representation(data_numpy_org, timesteps = Torg)
        mt_org, ms_org = self.get_motion_representation(data_numpy_org, timesteps = Torg)

        replace_mask = np.zeros((self.input_size,), dtype=bool)
        replace_mask[:Tpast] = False
        replace_mask[Tpast:] = True
        replace_mask[-1] = True

        return jt, js, bt, bs, mt, ms, data_numpy, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_numpy_org, replace_mask, label