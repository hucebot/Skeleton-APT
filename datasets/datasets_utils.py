import numpy as np
import torch
import torch.nn.functional as F
import random
import copy

def apply_observation_ratio(data_numpy: np.ndarray, observe_ratio: float, method: str = "repeat"):
    """
    Apply the observation ratio to the data.
    Args:
        data_numpy: the data to apply the observation ratio to (C, T, V, M)
        observe_ratio: the observation ratio to apply
        method: the method to apply the observation ratio
            - "repeat": repeat the last available frame to the input size
            - "interpolate": reduce data to the observation ratio and expand back to the input size using interpolation
            - "nearest": reduce data to the observation ratio and expand back to the input size using nearest neighbor
            - "zeropad": crop the data to the observation ratio and pad with zeros to the input size
            - "rawcrop": crop the data to the input size and return the raw cropped data (shorter T then original)
    """
    
    C, T, V, M = data_numpy.shape
    
    assert isinstance(observe_ratio, (float, np.floating)), "observe_ratio must be a float"
    assert 0.01 <= observe_ratio <= 1.0, "observe_ratio must be in [0.01, 1.0]"

    # Fast paths / basic validation
    if observe_ratio == 1.0:
        return data_numpy

    obs_T = int(T * observe_ratio)
    obs_T = max(1, min(T, obs_T))

    x = data_numpy[:, :obs_T, :, :]

    if method == "rawcrop":
        return x

    if method == "zeropad":
        out = np.zeros_like(data_numpy)
        out[:, :obs_T, :, :] = x
        return out

    if method == "repeat":
        out = np.empty_like(data_numpy)
        out[:, :obs_T, :, :] = x
        out[:, obs_T:, :, :] = x[:, obs_T - 1:obs_T, :, :]
        return out

    if method in ("interpolate", "nearest"):
        # Use torch interpolation for a vectorized 1D time resize.
        # Shape: (N=1, C*V*M, T_obs) -> (1, C*V*M, T)
        flat = np.ascontiguousarray(x.transpose(0, 2, 3, 1).reshape(C * V * M, obs_T))
        t = torch.from_numpy(flat)
        if t.dtype != torch.float32 and t.dtype != torch.float64:
            t = t.float()
        t = t.unsqueeze(0)  # (1, CVM, obs_T)

        mode = "linear" if method == "interpolate" else "nearest"
        t_resized = F.interpolate(t, size=T, mode=mode, align_corners=False if mode == "linear" else None)
        resized = t_resized.squeeze(0).cpu().numpy()

        out = resized.reshape(C, V, M, T).transpose(0, 3, 1, 2)
        # Preserve original dtype when possible
        if out.dtype != data_numpy.dtype:
            out = out.astype(data_numpy.dtype, copy=False)
        return out

    raise ValueError(f"Invalid method: {method}")


def ucla2h36m(x):
    '''
        Input: x (M x T x V x C), V=20 in NW-UCLA order (0-indexed):
        0 spine base, 1 mid spine, 2 neck, 3 head,
        4 lsho, 5 lelb, 6 lwri, 7 lhand,
        8 rsho, 9 relb, 10 rwri, 11 rhand,
        12 lhip, 13 lkne, 14 lank, 15 lfoot,
        16 rhip, 17 rkne, 18 rank, 19 rfoot

        H36M (same layout as coco2h36m):
        0 root, 1 rhip, 2 rkne, 3 rank, 4 lhip, 5 lkne, 6 lank,
        7 belly, 8 neck, 9 nose, 10 head,
        11 lsho, 12 lelb, 13 lwri, 14 rsho, 15 relb, 16 rwri
    '''
    y = np.zeros((*x.shape[:-2], 17, x.shape[-1]), dtype=x.dtype)
    y[..., 1, :] = x[..., 16, :]
    y[..., 2, :] = x[..., 17, :]
    y[..., 3, :] = x[..., 18, :]
    y[..., 4, :] = x[..., 12, :]
    y[..., 5, :] = x[..., 13, :]
    y[..., 6, :] = x[..., 14, :]
    y[..., 0, :] = (x[..., 12, :] + x[..., 16, :]) * 0.5
    y[..., 8, :] = x[..., 2, :]
    y[..., 9, :] = x[..., 3, :]
    y[..., 10, :] = x[..., 3, :]
    y[..., 11, :] = x[..., 4, :]
    y[..., 12, :] = x[..., 5, :]
    y[..., 13, :] = x[..., 6, :]
    y[..., 14, :] = x[..., 8, :]
    y[..., 15, :] = x[..., 9, :]
    y[..., 16, :] = x[..., 10, :]
    y[..., 7, :] = (y[..., 0, :] + y[..., 8, :]) * 0.5
    return y


def coco2h36m(x):
    '''
        Input: x (M x T x V x C)
        
        COCO: {0-nose 1-Leye 2-Reye 3-Lear 4Rear 5-Lsho 6-Rsho 7-Lelb 8-Relb 9-Lwri 10-Rwri 11-Lhip 12-Rhip 13-Lkne 14-Rkne 15-Lank 16-Rank}
        
        H36M:
        0: 'root',
        1: 'rhip',
        2: 'rkne',
        3: 'rank',
        4: 'lhip',
        5: 'lkne',
        6: 'lank',
        7: 'belly',
        8: 'neck',
        9: 'nose',
        10: 'head',
        11: 'lsho',
        12: 'lelb',
        13: 'lwri',
        14: 'rsho',
        15: 'relb',
        16: 'rwri'
    '''
    y = np.zeros(x.shape)
    y[:,:,0,:] = (x[:,:,11,:] + x[:,:,12,:]) * 0.5
    y[:,:,1,:] = x[:,:,12,:]
    y[:,:,2,:] = x[:,:,14,:]
    y[:,:,3,:] = x[:,:,16,:]
    y[:,:,4,:] = x[:,:,11,:]
    y[:,:,5,:] = x[:,:,13,:]
    y[:,:,6,:] = x[:,:,15,:]
    y[:,:,8,:] = (x[:,:,5,:] + x[:,:,6,:]) * 0.5
    y[:,:,7,:] = (y[:,:,0,:] + y[:,:,8,:]) * 0.5
    y[:,:,9,:] = x[:,:,0,:]
    y[:,:,10,:] = (x[:,:,1,:] + x[:,:,2,:]) * 0.5
    y[:,:,11,:] = x[:,:,5,:]
    y[:,:,12,:] = x[:,:,7,:]
    y[:,:,13,:] = x[:,:,9,:]
    y[:,:,14,:] = x[:,:,6,:]
    y[:,:,15,:] = x[:,:,8,:]
    y[:,:,16,:] = x[:,:,10,:]
    return y

def h36m2coco(x):
    '''
        Input: x (M x T x V x C), V=17 in H36M order (same layout as coco2h36m output).

        Exact inverse for all joints that appear in coco2h36m. COCO eyes (1,2) are
        underdetermined because forward uses head = (Leye+Reye)/2 only; both are set
        to that head position. COCO ears (3,4) are unused in coco2h36m; they are set
        equal to the eye positions so round-trip keeps a consistent 17-joint COCO pose.
    '''
    y = np.zeros(x.shape)
    y[:, :, 11, :] = x[:, :, 4, :]   # lhip
    y[:, :, 12, :] = x[:, :, 1, :]   # rhip
    y[:, :, 14, :] = x[:, :, 2, :]   # rkne
    y[:, :, 16, :] = x[:, :, 3, :]   # rank
    y[:, :, 13, :] = x[:, :, 5, :]   # lkne
    y[:, :, 15, :] = x[:, :, 6, :]   # lank
    y[:, :, 5, :] = x[:, :, 11, :]   # lsho
    y[:, :, 7, :] = x[:, :, 12, :]   # lelb
    y[:, :, 9, :] = x[:, :, 13, :]   # lwri
    y[:, :, 6, :] = x[:, :, 14, :]   # rsho
    y[:, :, 8, :] = x[:, :, 15, :]   # relb
    y[:, :, 10, :] = x[:, :, 16, :]  # rwri
    y[:, :, 0, :] = x[:, :, 9, :]   # nose
    y[:, :, 1, :] = x[:, :, 10, :]  # leye (convention: split midpoint)
    y[:, :, 2, :] = x[:, :, 10, :]  # reye
    y[:, :, 3, :] = y[:, :, 1, :]   # lear (not fixed by forward map)
    y[:, :, 4, :] = y[:, :, 2, :]   # rear
    return y

def crop_scale_3d(motion, scale_range=[1, 1], force_ratio=None):
    '''
        Motion: [(M),T, 17, 3]. (x, y, z)
        Normalize to [-1, 1]
        Z is relative to the first frame's root.
    '''
    result = copy.deepcopy(motion)
    if motion.ndim == 3:
        result[:,:,2] = result[:,:,2] - result[0,0,2]
    elif motion.ndim == 4:
        result[:,:,:,2] = result[:,:,:,2] - result[0,0,0,2]
    else:
        raise ValueError(f"Invalid motion shape, expected (T, 17, 3) or (M, T, 17, 3), got {motion.shape}")
    xmin = np.min(motion[...,0])
    xmax = np.max(motion[...,0])
    ymin = np.min(motion[...,1])
    ymax = np.max(motion[...,1])
    if force_ratio is not None:
        ratio = force_ratio
    else:
        ratio = np.random.uniform(low=scale_range[0], high=scale_range[1], size=1)[0]
    scale = max(xmax-xmin, ymax-ymin) / ratio
    if scale==0:
        return np.zeros(motion.shape)
    xs = (xmin+xmax-scale) / 2
    ys = (ymin+ymax-scale) / 2
    result[...,:2] = (motion[..., :2]- [xs,ys]) / scale
    result[...,2] = result[...,2] / scale
    result = (result - 0.5) * 2
    return result


def crop_scale(motion, scale_range=[1, 1], force_ratio=None):
    '''
        Motion: [(M), T, 17, 3].
        Normalize to [-1, 1]
    '''
    result = copy.deepcopy(motion)
    valid_coords = motion[motion[..., 2]!=0][:,:2]
    if len(valid_coords) < 4:
        return np.zeros(motion.shape)
    xmin = min(valid_coords[:,0])
    xmax = max(valid_coords[:,0])
    ymin = min(valid_coords[:,1])
    ymax = max(valid_coords[:,1])
    if force_ratio is not None:
        ratio = force_ratio
    else:
        ratio = np.random.uniform(low=scale_range[0], high=scale_range[1], size=1)[0]
    scale = max(xmax-xmin, ymax-ymin) * ratio
    if scale==0:
        return np.zeros(motion.shape)
    xs = (xmin+xmax-scale) / 2
    ys = (ymin+ymax-scale) / 2
    result[...,:2] = (motion[..., :2]- [xs,ys]) / scale
    result[...,:2] = (result[..., :2] - 0.5) * 2
    result = np.clip(result, -1, 1)
    return result

def random_move(data_numpy,
                angle_range=[-10., 10.],
                scale_range=[0.9, 1.1],
                transform_range=[-0.1, 0.1],
                move_time_candidate=[1]):
    data_numpy = np.transpose(data_numpy, (3,1,2,0)) # M,T,V,C-> C,T,V,M
    C, T, V, M = data_numpy.shape
    move_time = random.choice(move_time_candidate)
    node = np.arange(0, T, T * 1.0 / move_time).round().astype(int)
    node = np.append(node, T)
    num_node = len(node)
    A = np.random.uniform(angle_range[0], angle_range[1], num_node)
    S = np.random.uniform(scale_range[0], scale_range[1], num_node)
    T_x = np.random.uniform(transform_range[0], transform_range[1], num_node)
    T_y = np.random.uniform(transform_range[0], transform_range[1], num_node)
    a = np.zeros(T)
    s = np.zeros(T)
    t_x = np.zeros(T)
    t_y = np.zeros(T)
    # linspace
    for i in range(num_node - 1):
        a[node[i]:node[i + 1]] = np.linspace(
            A[i], A[i + 1], node[i + 1] - node[i]) * np.pi / 180
        s[node[i]:node[i + 1]] = np.linspace(S[i], S[i + 1], node[i + 1] - node[i])
        t_x[node[i]:node[i + 1]] = np.linspace(T_x[i], T_x[i + 1], node[i + 1] - node[i])
        t_y[node[i]:node[i + 1]] = np.linspace(T_y[i], T_y[i + 1], node[i + 1] - node[i])
    theta = np.array([[np.cos(a) * s, -np.sin(a) * s],
                      [np.sin(a) * s, np.cos(a) * s]])
    # perform transformation
    for i_frame in range(T):
        xy = data_numpy[0:2, i_frame, :, :]
        new_xy = np.dot(theta[:, :, i_frame], xy.reshape(2, -1))
        new_xy[0] += t_x[i_frame]
        new_xy[1] += t_y[i_frame]
        data_numpy[0:2, i_frame, :, :] = new_xy.reshape(2, V, M)
    data_numpy = np.transpose(data_numpy, (3,1,2,0)) # C,T,V,M -> M,T,V,C
    return data_numpy   

def flip_data(data):
    """
    horizontal flip
        data: [N, F, 17, D] or [F, 17, D]. X (horizontal coordinate) is the first channel in D.
        Joints ordered in H36M convention.
    Return
        result: same
    """
    left_joints = [4, 5, 6, 11, 12, 13]
    right_joints = [1, 2, 3, 14, 15, 16]
    flipped_data = copy.deepcopy(data)
    flipped_data[..., 0] *= -1                                               # flip x of all joints
    flipped_data[..., left_joints+right_joints, :] = flipped_data[..., right_joints+left_joints, :]
    return flipped_data