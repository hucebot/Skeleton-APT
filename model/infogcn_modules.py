import math

import numpy as np
import torch
from einops import rearrange
from torch import einsum, nn

from model.infogcn_ms_tcn import MultiScale_TemporalConv as MS_TCN


def bn_init(bn, scale):
    nn.init.constant_(bn.weight, scale)
    nn.init.constant_(bn.bias, 0)


def conv_branch_init(conv, branches):
    weight = conv.weight
    n = weight.size(0)
    k1 = weight.size(1)
    k2 = weight.size(2)
    nn.init.normal_(weight, 0, math.sqrt(2.0 / (n * k1 * k2 * branches)))
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


def conv_init(conv):
    if conv.weight is not None:
        nn.init.kaiming_normal_(conv.weight, mode="fan_out")
    if conv.bias is not None:
        nn.init.constant_(conv.bias, 0)


class UnitTCN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=5, stride=1):
        super().__init__()
        pad = int((kernel_size - 1) / 2)
        self.conv = nn.Conv2d(
            in_channels, out_channels, kernel_size=(kernel_size, 1), padding=(pad, 0), stride=(stride, 1)
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        conv_init(self.conv)
        bn_init(self.bn, 1)

    def forward(self, x):
        return self.bn(self.conv(x))


class SelfAttention(nn.Module):
    def __init__(self, in_channels, hidden_dim, n_heads):
        super().__init__()
        self.scale = hidden_dim ** -0.5
        inner_dim = hidden_dim * n_heads
        self.to_qk = nn.Linear(in_channels, inner_dim * 2)
        self.n_heads = n_heads
        self.ln = nn.LayerNorm(in_channels)
        nn.init.normal_(self.to_qk.weight, 0, 1)

    def forward(self, x):
        y = rearrange(x, "n c t v -> n t v c").contiguous()
        y = self.ln(y)
        y = self.to_qk(y)
        qk = y.chunk(2, dim=-1)
        q, k = map(lambda t: rearrange(t, "b t v (h d) -> (b t) h v d", h=self.n_heads), qk)
        dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
        return dots.softmax(dim=-1).float()


class SA_GC(nn.Module):
    def __init__(self, in_channels, out_channels, a):
        super().__init__()
        self.out_c = out_channels
        self.in_c = in_channels
        self.num_head = a.shape[0]
        self.shared_topology = nn.Parameter(torch.from_numpy(a.astype(np.float32)), requires_grad=True)
        self.conv_d = nn.ModuleList([nn.Conv2d(in_channels, out_channels, 1) for _ in range(self.num_head)])
        if in_channels != out_channels:
            self.down = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1), nn.BatchNorm2d(out_channels))
        else:
            self.down = lambda x: x
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                conv_init(m)
            elif isinstance(m, nn.BatchNorm2d):
                bn_init(m, 1)
        bn_init(self.bn, 1e-6)
        for i in range(self.num_head):
            conv_branch_init(self.conv_d[i], self.num_head)
        rel_channels = in_channels // 8
        self.attn = SelfAttention(in_channels, rel_channels, self.num_head)

    def forward(self, x, attn=None):
        _, _, t, _ = x.size()
        out = None
        if attn is None:
            attn = self.attn(x)
        a = attn * self.shared_topology.unsqueeze(0)
        for h in range(self.num_head):
            a_h = a[:, h, :, :]
            feature = rearrange(x, "n c t v -> (n t) v c")
            z = a_h @ feature
            z = rearrange(z, "(n t) v c-> n c t v", t=t).contiguous()
            z = self.conv_d[h](z)
            out = z + out if out is not None else z
        out = self.bn(out)
        out += self.down(x)
        return self.relu(out)


class EncodingBlock(nn.Module):
    def __init__(self, in_channels, out_channels, a, stride=1, residual=True):
        super().__init__()
        self.agcn = SA_GC(in_channels, out_channels, a)
        self.tcn = MS_TCN(out_channels, out_channels, kernel_size=5, stride=stride, dilations=[1, 2], residual=False)
        self.relu = nn.ReLU(inplace=True)
        if not residual:
            self.residual = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual = lambda x: x
        else:
            self.residual = UnitTCN(in_channels, out_channels, kernel_size=1, stride=stride)

    def forward(self, x, attn=None):
        return self.relu(self.tcn(self.agcn(x, attn)) + self.residual(x))
