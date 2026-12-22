"""InfoGCN-compatible sampling utilities (ported from infogcn/feeders/tools.py)."""

import math
import random

import numpy as np
import torch
import torch.nn.functional as F


def valid_crop_resize(data_numpy, valid_frame_num, p_interval, window):
    """Temporal crop + bilinear resize to a fixed window (C, T, V, M)."""
    C, T, V, M = data_numpy.shape
    begin = 0
    end = valid_frame_num
    valid_size = end - begin

    if len(p_interval) == 1:
        p = p_interval[0]
        bias = int((1 - p) * valid_size / 2)
        data = data_numpy[:, begin + bias:end - bias, :, :]
        cropped_length = data.shape[1]
    else:
        p = np.random.rand(1) * (p_interval[1] - p_interval[0]) + p_interval[0]
        cropped_length = np.minimum(
            np.maximum(int(np.floor(valid_size * p)), 64), valid_size
        )
        bias = np.random.randint(0, valid_size - cropped_length + 1)
        data = data_numpy[:, begin + bias:begin + bias + cropped_length, :, :]

    data = torch.tensor(data, dtype=torch.float)
    data = data.permute(0, 2, 3, 1).contiguous().view(C * V * M, cropped_length)
    data = data[None, None, :, :]
    data = F.interpolate(
        data, size=(C * V * M, window), mode="bilinear", align_corners=False
    ).squeeze()
    data = data.contiguous().view(C, V, M, window).permute(0, 3, 1, 2).contiguous().numpy()
    return data


def _rot(rot):
    cos_r, sin_r = rot.cos(), rot.sin()
    zeros = torch.zeros(rot.shape[0], 1)
    ones = torch.ones(rot.shape[0], 1)

    r1 = torch.stack((ones, zeros, zeros), dim=-1)
    rx2 = torch.stack((zeros, cos_r[:, 0:1], sin_r[:, 0:1]), dim=-1)
    rx3 = torch.stack((zeros, -sin_r[:, 0:1], cos_r[:, 0:1]), dim=-1)
    rx = torch.cat((r1, rx2, rx3), dim=1)

    ry1 = torch.stack((cos_r[:, 1:2], zeros, -sin_r[:, 1:2]), dim=-1)
    r2 = torch.stack((zeros, ones, zeros), dim=-1)
    ry3 = torch.stack((sin_r[:, 1:2], zeros, cos_r[:, 1:2]), dim=-1)
    ry = torch.cat((ry1, r2, ry3), dim=1)

    rz1 = torch.stack((cos_r[:, 2:3], sin_r[:, 2:3], zeros), dim=-1)
    r3 = torch.stack((zeros, zeros, ones), dim=-1)
    rz2 = torch.stack((-sin_r[:, 2:3], cos_r[:, 2:3], zeros), dim=-1)
    rz = torch.cat((rz1, rz2, r3), dim=1)

    return rz.matmul(ry).matmul(rx)


def random_rot(data_numpy, theta=0.3):
    """Rotate skeleton around xyz axes (C, T, V, M) -> numpy array."""
    data_torch = torch.from_numpy(data_numpy)
    C, T, V, M = data_torch.shape
    data_torch = data_torch.permute(1, 0, 2, 3).contiguous().view(T, C, V * M)
    rot = torch.zeros(3).uniform_(-theta, theta)
    rot = torch.stack([rot] * T, dim=0)
    rot = _rot(rot)
    data_torch = torch.matmul(rot, data_torch)
    data_torch = data_torch.view(T, C, V, M).permute(1, 0, 2, 3).contiguous()
    return data_torch.numpy()


def ucla_rand_view_transform(value, agx, agy, s):
    agx = math.radians(agx)
    agy = math.radians(agy)
    rx = np.asarray(
        [[1, 0, 0], [0, math.cos(agx), math.sin(agx)], [0, -math.sin(agx), math.cos(agx)]]
    )
    ry = np.asarray(
        [[math.cos(agy), 0, -math.sin(agy)], [0, 1, 0], [math.sin(agy), 0, math.cos(agy)]]
    )
    ss = np.asarray([[s, 0, 0], [0, s, 0], [0, 0, s]])
    x0 = np.dot(np.reshape(value, (-1, 3)), np.dot(ry, np.dot(rx, ss)))
    return np.reshape(x0, value.shape)


def ucla_infogcn_preprocess(skeleton, train, window_size=52):
    """
    InfoGCN NW-UCLA preprocessing.
    skeleton: (T, 20, 3) -> (C, window_size, 20, 1) with xyz channels.
    """
    value = np.array(skeleton, dtype=np.float32)

    if train:
        agx = random.randint(-60, 60)
        agy = random.randint(-60, 60)
        s = random.uniform(0.5, 1.5)
    else:
        agx = 0
        agy = 0
        s = 1.0

    center = value[0, 1, :]
    value = value - center
    scaler_value = ucla_rand_view_transform(value, agx, agy, s)

    flat = np.reshape(scaler_value, (-1, 3))
    denom = np.max(flat, axis=0) - np.min(flat, axis=0)
    denom[denom == 0] = 1.0
    flat = (flat - np.min(flat, axis=0)) / denom
    flat = flat * 2 - 1
    scaler_value = np.reshape(flat, (-1, 20, 3))

    data = np.zeros((window_size, 20, 3), dtype=np.float32)
    length = scaler_value.shape[0]

    if train:
        random_idx = random.sample(list(np.arange(length)) * 100, window_size)
        random_idx.sort()
    else:
        random_idx = np.linspace(0, length - 1, window_size).astype(np.int32)

    data[:, :, :] = scaler_value[random_idx, :, :]
    data = np.transpose(data, (2, 0, 1))
    return np.reshape(data, (3, window_size, 20, 1)).astype(np.float32)
