# sys
import pickle

# torch
import torch
import random
from torch.autograd import Variable
from torchvision import transforms
import torch.nn.functional as F
import numpy as np
np.set_printoptions(threshold=np.inf)
import copy
from datasets import augmentations
from datasets.datasets_utils import apply_observation_ratio, coco2h36m, random_move, crop_scale

## MotionBERT Utils functions ##
def human_tracking(x):
    M, T = x.shape[:2]
    if M==1:
        return x
    else:
        diff0 = np.sum(np.linalg.norm(x[0,1:] - x[0,:-1], axis=-1), axis=-1)        # (T-1, V, C) -> (T-1)
        diff1 = np.sum(np.linalg.norm(x[0,1:] - x[1,:-1], axis=-1), axis=-1)
        x_new = np.zeros(x.shape)
        sel = np.cumsum(diff0 > diff1) % 2
        sel = sel[:,None,None]
        x_new[0][0] = x[0][0]
        x_new[1][0] = x[1][0]
        x_new[0,1:] = x[1,1:] * sel + x[0,1:] * (1-sel)
        x_new[1,1:] = x[0,1:] * sel + x[1,1:] * (1-sel)
        return x_new
    
def make_cam(x, img_shape):
    '''
        Input: x (M x T x V x C)
               img_shape (height, width)
    '''
    h, w = img_shape
    if w >= h:
        x_cam = x / w * 2 - 1
    else:
        x_cam = x / h * 2 - 1
    return x_cam

# def resample(ori_len, target_len, replay=False, randomness=True):
#     if replay:
#         if ori_len > target_len:
#             st = np.random.randint(ori_len-target_len)
#             return range(st, st+target_len)  # Random clipping from sequence
#         else:
#             return np.array(range(target_len)) % ori_len  # Replay padding
#     else:
#         if randomness:
#             even = np.linspace(0, ori_len, num=target_len, endpoint=False)
#             if ori_len < target_len:
#                 low = np.floor(even)
#                 high = np.ceil(even)
#                 sel = np.random.randint(2, size=even.shape)
#                 result = np.sort(sel*low+(1-sel)*high)
#             else:
#                 interval = even[1] - even[0]
#                 result = np.random.random(even.shape)*interval + even
#             result = np.clip(result, a_min=0, a_max=ori_len-1).astype(np.uint32)
#         else:
#             result = np.linspace(0, ori_len, num=target_len, endpoint=False, dtype=int)
#         return result
###########################



class NTU_2D_Dataset(torch.utils.data.Dataset):
    """ 
    Arguments:
        data_path: the path to '.npy' data, the shape of data should be (N, C, T, V, M)
    """

    def __init__(self,
                 split, 
                 protocol, 
                 padding,
                 pkl_path,
                 l_ratio,
                 input_size,
                 mb_preprocess=False,
                 mb_random_move=False,
                 mb_scale_range=None,
                 observe_ratio=1.0,
                 partial_padding="repeat",
                 partial_load=1.0,
                 training=True):
        
        assert split in ['train', 'val']
        assert padding in ['confidence', 'zero']
        assert protocol in ['xsub', 'xview', 'xset']
        self.split = split 
        self.pkl_path = pkl_path
        self.input_size=input_size
        self.mb_preprocess = mb_preprocess # apply MotionBERT like preprocessing instead of FoundSkel like preprocessing
        self.mb_random_move = mb_random_move # apply random move to the data
        self.mb_scale_range = mb_scale_range # apply scale range to the data
        
        # assert 0.01 <= observe_ratio <= 1.0, "observe_ratio must be in [0.01, 1.0]"
        self.observe_ratio = observe_ratio # use the specified observe ratio for early-action prediction
        self.partial_padding = partial_padding # use the specified partial padding strategy for early-action prediction

        self.partial_load = partial_load # load only partially the dataset (for semi-supervised training)
        
        self.padding = padding
        self.crop_resize =True
        self.l_ratio = l_ratio
        self.load_pkl(pkl_path=pkl_path, padding=padding, protocol=protocol, split=split)
        self.protocol = protocol 

        if self.partial_load < 1.0:
            print(f"Shuffling the dataset since using partial_load < 1.0 (={self.partial_load})")
            self.shuffle()

        self.N, self.C, self.T, self.V, self.M = len(self.data), 3, 64, 17, 2 #self.data.shape
        self.S = self.V
        self.B = self.V
        self.Bone = [(1, 2), (2, 4), (3,5), (4,6), (5,7), (7,9), (8,10), (9, 11), (10, 8), (11, 9), (12, 14), (13,15), (14, 16), (15, 17), (16,14), (17,15)]

        self.training = training

        if isinstance(observe_ratio, tuple):
            assert len(observe_ratio) == 2, f"observe_ratio must be a tuple of two values got {observe_ratio}"
            assert 0.01 <= observe_ratio[0] <= observe_ratio[1] <= 1.0, f"observe_ratio must be in [0.01, 1.0] got {observe_ratio}"
        elif isinstance(observe_ratio, float):
            assert 0.01 <= observe_ratio <= 1.0, f"observe_ratio must be in [0.01, 1.0] got {observe_ratio}"
        else:
            raise ValueError(f"Invalid observe_ratio: {observe_ratio}, expected tuple or float")
        
        print(len(self.data),len(self.number_of_frames))
        print("l_ratio",self.l_ratio)
        print(f"Observe Ratio = {self.observe_ratio} , l_ratio = {self.l_ratio}")

    def load_pkl(self, pkl_path, padding, protocol, split):
        
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        _split = set(data['split'][f'{protocol}_{split}'])

        self.data = []
        self.label = []
        self.number_of_frames = []
        for item in data['annotations']:
            file_name = item['frame_dir']
            if file_name not in _split:
                continue
            
            
            if self.mb_preprocess:
                # MotionBERT like preprocessing
                # resample_id = resample(ori_len=item['total_frames'], target_len=self.input_size, randomness=(self.split == 'train')) # do the resampling, with a form of interpolation (by repetition) here
                motion_cam = make_cam(x=item['keypoint'], img_shape=item['img_shape'])
                motion_cam = human_tracking(motion_cam)
                motion_cam = coco2h36m(motion_cam)
                motion_conf = item['keypoint_score'][..., None]
                # motion = np.concatenate((motion_cam[:,resample_id], motion_conf[:,resample_id]), axis=-1) # removed resampling here
                motion = np.concatenate((motion_cam, motion_conf), axis=-1)
                if motion.shape[0]==1:  
                    # Single person, make a fake zero person
                    fake = np.zeros(motion.shape)
                    motion = np.concatenate((motion, fake), axis=0)
                    
                motion = motion.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M) to uniformize with FoundSkel
                self.data.append(motion.astype(np.float32)) 
                self.label.append(item['label'])
                self.number_of_frames.append(motion.shape[1])
            else:
                # FoundSkel like preprocessing
                height, width = item['img_shape']
                
                keypoint = np.array(item['keypoint'])
                conf = np.array(item['keypoint_score'])
                
                ## seems like an issue in original FoundSkel loader ! keypoints shape is (1, T, 17, 2) so we should divide by height and widht on the last dimension !     
                # keep it as is in the original FoundSkel for now       
                keypoint = np.array(item['keypoint'])
                conf = np.array(item['keypoint_score'])
                keypoint[:, :, 0] /= height
                keypoint[:, :, 1] /= width

                ## Possible fix ?
                # keypoint = np.array(item['keypoint'])
                # conf = np.array(item['keypoint_score'])
                # keypoint[:, :, :, 0] /= height
                # keypoint[:, :, :, 1] /= width
                
                conf = conf[:, :, :, np.newaxis]
                if padding == 'confidence':
                    motion = np.concatenate([keypoint, conf], axis=3)# M T V C
                elif padding == 'zero':
                    motion = np.concatenate([keypoint, np.zeros_like(conf, dtype=np.float32)], axis=3)# M T V C
                    
                motion = motion.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M)
                if motion.shape[-1] == 1:
                    # Single person, make a fake zero person
                    zero = np.zeros_like(motion)
                    motion = np.concatenate([motion, zero], axis=3)
                self.data.append(motion)
                self.label.append(item['label'])
                self.number_of_frames.append(conf.shape[1])
                
        self.number_of_frames = np.array(self.number_of_frames)
        self.label = np.array(self.label, dtype=np.int32)

    def shuffle(self):
        permutation = np.random.permutation(len(self.data))
        self.data = [self.data[i] for i in permutation]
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
        
        # get raw input

        # input: C, T, V, M
        data_numpy = np.array(self.data[index])
        number_of_frames = self.number_of_frames[index]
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



        # do the actual resampling here... for both FoundSkel and MotionBERT like loading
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
                ratio = np.random.uniform(low=self.mb_scale_range[0], high=self.mb_scale_range[1], size=1)[0] # apply the same scale ratio to both data and data_org but the min/max of data themselves can be different depending on the observation ratio
                data_numpy = crop_scale(data_numpy, scale_range=self.mb_scale_range, force_ratio=ratio) 
                data_numpy_org = crop_scale(data_numpy_org, scale_range=self.mb_scale_range, force_ratio=ratio)
            else:
                data_numpy = data_numpy
                data_numpy_org = data_numpy_org
            data_numpy = data_numpy.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M) back as original same as FoundSkel
            data_numpy_org = data_numpy_org.transpose([3, 1, 2, 0]) # (M, T, V, C) -> (C, T, V, M) back as original same as FoundSkel
            
        # else:
        #     # do the actual resampling here for FoundSkel like loading only
        #     data_numpy = augmentations.crop_subsequence(data_numpy, number_of_frames, self.l_ratio, self.input_size) # (3, number_of_frames, 17, 2) to (3, input_size, 17, 2) ie C, T, V, M 

        self.T = Tcut # should not change but just in case
        jt, js = self.get_joint_representation(data_numpy, timesteps = Tcut)
        bt, bs = self.get_bone_representation(data_numpy, timesteps = Tcut)
        mt, ms = self.get_motion_representation(data_numpy, timesteps = Tcut)
        
        self.T = Torg # should not change but just in case
        jt_org, js_org = self.get_joint_representation(data_numpy_org, timesteps = Torg)
        bt_org, bs_org = self.get_bone_representation(data_numpy_org, timesteps = Torg)
        mt_org, ms_org = self.get_motion_representation(data_numpy_org, timesteps = Torg)

        # add data_numpy to return
        # if data_numpy.shape[-1] != 2:
            # print(f"data_numpy.shape : {data_numpy.shape}")

        replace_mask = np.zeros((self.input_size,), dtype=bool) # [B, T] mask of the tokens to replace [False,False,...,False,True,True,True,...,True]
        replace_mask[:Tpast] = False
        replace_mask[Tpast:] = True            

        # TODO : either change the frame calculation to use round, or keep this as a workaround
        replace_mask[-1] = True # ensure at least the last frame is masked, because of rounding issues, it happened that some models are never trained with 100% observe ratio

        # print(f"replace_mask.shape: {replace_mask.shape}")
        # print(f"observe_ratio: {current_observe_ratio} , replace_mask: {replace_mask}")

        return jt, js, bt, bs, mt, ms, data_numpy, jt_org, js_org, bt_org, bs_org, mt_org, ms_org, data_numpy_org, replace_mask, label
        
      
