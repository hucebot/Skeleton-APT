# sys
import pickle

# torch
import torch
from torch.autograd import Variable
from torchvision import transforms
import numpy as np
np.set_printoptions(threshold=np.inf)

from datasets import augmentations
from datasets.datasets_utils import apply_observation_ratio, coco2h36m, random_move, crop_scale
from datasets.infogcn_feeder_utils import random_rot as infogcn_random_rot
from datasets.infogcn_feeder_utils import valid_crop_resize



class NTU_3D_Dataset(torch.utils.data.Dataset):
    """ 
    Arguments:
        data_path: the path to '.npy' data, the shape of data should be (N, C, T, V, M)
    """

    def __init__(self,
                 data_path,
                 label_path,
                 num_frame_path,
                 l_ratio,
                 input_size,
                 mmap=True,
                 observe_ratio=1,
                 partial_padding="repeat",
                 partial_load=1.0,
                 training=True,
                 infogcn_style=False,
                 p_interval=None,
                 random_rot=False):

        self.data_path = data_path
        self.label_path = label_path
        self.num_frame_path= num_frame_path
        self.input_size=input_size
     
        self.l_ratio = l_ratio
        
        self.training = training

        self.load_data(mmap)
        self.N, self.C, self.T, self.V, self.M = self.data.shape
        self.S = self.V
        self.B = self.V
        self.Bone = [(1, 2), (2, 21), (3, 21), (4, 3), (5, 21), (6, 5), (7, 6), (8, 7), (9, 21),
                     (10, 9), (11, 10), (12, 11), (13, 1), (14, 13), (15, 14), (16, 15), (17, 1),
                     (18, 17), (19, 18), (20, 19), (21, 21), (22, 23), (23, 8), (24, 25), (25, 12)]

        N = self.N
        print('origin ',self.data.shape,len(self.number_of_frames),len(self.label))
        print(f"Observe Ratio = {observe_ratio} , l_ratio = {self.l_ratio}")

        # idx = np.arange(N)
        # print(f"idx.shape : {idx.shape}")
        # np.random.shuffle(idx)
        # print(f"idx.shape : {idx.shape}")
        #np.random.shuffle(idx)
        # N_used = int(N * self.semi)
        # N_used = N
        # print(f"N_used : {N_used}")
        # idx_used = idx[: N_used]
        # print(f"idx_used.shape : {idx_used.shape}")
        # self.data = self.data[idx_used]
        # print(f"self.data.shape : {self.data.shape}")
        # self.label = np.array(self.label)[idx_used]
        # print(f"self.label.shape : {self.label.shape}")
        # self.number_of_frames = self.number_of_frames[idx_used]
        # print('used ', self.data.shape,len(self.number_of_frames),len(self.label))
        
        self.data = self.data
        self.label = np.array(self.label)
        self.number_of_frames = self.number_of_frames
        
        if isinstance(observe_ratio, tuple):
            assert len(observe_ratio) == 2, f"observe_ratio must be a tuple of two values got {observe_ratio}"
            assert 0.01 <= observe_ratio[0] <= observe_ratio[1] <= 1.0, f"observe_ratio must be in [0.01, 1.0] got {observe_ratio}"
        elif isinstance(observe_ratio, float):
            assert 0.01 <= observe_ratio <= 1.0, f"observe_ratio must be in [0.01, 1.0] got {observe_ratio}"
        else:
            raise ValueError(f"Invalid observe_ratio: {observe_ratio}, expected tuple or float")
        
        self.observe_ratio = observe_ratio # use the specified observe ratio for early-action prediction
        
        self.partial_padding = partial_padding # use the specified partial padding strategy for early-action prediction
        self.partial_load = partial_load # load only partially the dataset (for semi-supervised training)

        if self.partial_load < 1.0:
            print(f"Shuffling the dataset since using partial_load < 1.0 (={self.partial_load})")
            self.shuffle()

        self.infogcn_style = infogcn_style
        self.p_interval = p_interval
        self.random_rot = random_rot
        if self.infogcn_style and self.p_interval is None:
            self.p_interval = [0.5, 1.0] if training else [0.95]

    def load_data(self, mmap):
        # data: N C V T M

        # load data
        if mmap:
            self.data = np.load(self.data_path, mmap_mode='r')
        else:
            self.data = np.load(self.data_path)

        # load num of valid frame length
        self.number_of_frames= np.load(self.num_frame_path)

        # load label
        if '.pkl' in self.label_path:
            with open(self.label_path, 'rb') as f:
                self.sample_name, self.label = pickle.load(f)
        elif '.npy' in self.label_path:
                self.label = np.load(self.label_path).tolist()
    
    def shuffle(self):
        permutation = np.random.permutation(len(self.data))
        self.data = self.data[permutation]
        self.label = self.label[permutation]
        self.number_of_frames = self.number_of_frames[permutation]

    def __len__(self):
        return int(self.N * self.partial_load)
 
    def __iter__(self):
        return self
    
    def get_joint_representation(self, data_numpy, timesteps):
        """
        Get the joint representation of the data.
        Input: data_numpy (C, T, V, M)
        Output: jt (T, M*V*C) i.e (64, 102)
        Output: js (M*V, T*C) i.e (34, 192)
        """
        jt = data_numpy.transpose(1,3,2,0) # T, M, V, C
        jt = jt.reshape(timesteps,self.M*self.V*self.C).astype('float32') # (T, M*V*C) i.e (64, 150)
        js = data_numpy.transpose(3,2,1,0) # M, V, T, C
        js = js.reshape(self.M*self.V, timesteps*self.C).astype('float32') # (M*V, T*C) i.e (34, 192)
        return jt, js
    
    def get_bone_representation(self, data_numpy, timesteps):
        """
        Get the bone representation of the data.
        Input: data_numpy (C, T, V, M)
        Output: bt (T, M*V*C) i.e (64, 150)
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
        Output: mt (T, M*V*C) i.e (64, 150)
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
        
        # get raw input

        # input: C, T, V, M
        data_numpy = np.array(self.data[index])
        label = self.label[index]
        
        if isinstance(self.observe_ratio, tuple):
            if self.training:
                current_observe_ratio = np.random.uniform(low=self.observe_ratio[0], high=self.observe_ratio[1])
                # print(f"[training mode] current_observe_ratio : {current_observe_ratio:.2f}")
            else:
                # have a different but consistent observe ratio for each sample when validating
                observe_ratio_steps = np.linspace(self.observe_ratio[0], self.observe_ratio[1], 10)
                current_observe_ratio = observe_ratio_steps[index % len(observe_ratio_steps)]
                # print(f"[validation mode] current_observe_ratio : {current_observe_ratio:.2f}")
        else:
            current_observe_ratio = self.observe_ratio
        
        if self.partial_padding != "fskelbase":
            number_of_frames = self.number_of_frames[index] # int(max(3,(self.number_of_frames[index] * self.observe_ratio) // 1))

            if self.infogcn_style:
                data_numpy = valid_crop_resize(
                    data_numpy,
                    number_of_frames,
                    self.p_interval,
                    self.input_size,
                )
                if self.random_rot and self.training:
                    data_numpy = infogcn_random_rot(data_numpy)
            else:
                # crop a sub-sequnce
                data_numpy = augmentations.crop_subsequence(
                    data_numpy, number_of_frames, self.l_ratio, self.input_size
                )
            
            # save the original data for later use
            data_numpy_org = data_numpy.copy() # (C, T, V, M)
            Torg = data_numpy_org.shape[1]
            
            data_numpy = apply_observation_ratio(data_numpy, current_observe_ratio, self.partial_padding) # (C, Tcut, V, M) Tcut can be shorter than T if rawcrop is used
            Tcut = data_numpy.shape[1]
            Tpast = int(Torg * current_observe_ratio)
            
        else:
            # apply the exact same padding strategy as FoundSkel
            data_numpy_org = data_numpy.copy()

            number_of_frames_org = self.number_of_frames[index]
            number_of_frames = int(max(3,(self.number_of_frames[index] * current_observe_ratio) // 1))
            Tpast = number_of_frames
            

            data_numpy_org = augmentations.crop_subsequence(data_numpy_org, number_of_frames_org, self.l_ratio, self.input_size)
            Torg = data_numpy_org.shape[1]
            
            data_numpy = augmentations.crop_subsequence(data_numpy, number_of_frames, self.l_ratio, self.input_size)            
            Tcut = data_numpy.shape[1]            

        replace_mask = np.zeros((self.input_size,), dtype=bool) # [B, T] mask of the tokens to replace [False,False,...,False,True,True,True,...,True]
        replace_mask[:Tpast] = False
        replace_mask[Tpast:] = True
        
        # TODO : either change the frame calculation to use round, or keep this as a workaround
        replace_mask[-1] = True # ensure at least the last frame is masked, because of rounding issues, it happened that some models are never trained with 100% observe ratio
        
        # print(f"Tcut = {Tcut} , Torg = {Torg} , Tpast = {Tpast} , replace_mask : {replace_mask}")

        # return data_numpy, label
          
        # # joint representation
        # jt = data_numpy.transpose(1,3,2,0)
        # jt = jt.reshape(self.input_size,self.M*self.V*self.C).astype('float32')
        # js = data_numpy.transpose(3,2,1,0)
        # js = js.reshape(self.M*self.V, self.input_size*self.C).astype('float32')
        # # bone representation
        # bone = np.zeros_like(data_numpy)
        # for v1,v2 in self.Bone:
        #     bone[:,:,v1-1,:] = data_numpy[:,:,v1-1,:] - data_numpy[:,:,v2-1,:]
        # bt = bone.transpose(1,3,2,0)
        # bt = bt.reshape(self.input_size,self.M*self.V*self.C).astype('float32')
        # bs = bone.transpose(3,2,1,0)
        # bs = bs.reshape(self.M*self.V, self.input_size*self.C).astype('float32')

        # # motion representation
        # motion = np.zeros_like(data_numpy) 
        # motion[:,:-1,:,:] = data_numpy[:,1:,:,:] - data_numpy[:,:-1,:,:]  
        # mt = motion.transpose(1,3,2,0)
        # mt = mt.reshape(self.input_size,self.M*self.V*self.C).astype('float32')
        # ms = motion.transpose(3,2,1,0)
        # ms = ms.reshape(self.M*self.V, self.input_size*self.C).astype('float32')

        self.T = Tcut # should not change but just in case
        jt, js = self.get_joint_representation(data_numpy, timesteps = Tcut)
        bt, bs = self.get_bone_representation(data_numpy, timesteps = Tcut)
        mt, ms = self.get_motion_representation(data_numpy, timesteps = Tcut)
        
        self.T = Torg # should not change but just in case
        jt_org, js_org = self.get_joint_representation(data_numpy_org, timesteps = Torg)
        bt_org, bs_org = self.get_bone_representation(data_numpy_org, timesteps = Torg)
        mt_org, ms_org = self.get_motion_representation(data_numpy_org, timesteps = Torg)

        return jt, js, bt, bs, mt, ms, data_numpy, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_numpy_org, replace_mask, label
        
      
