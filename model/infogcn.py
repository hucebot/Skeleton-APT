from typing import Optional

import einops
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from model.attention_masked import MaskTransformer
from model.DSTE import PositionalEncoding
from model.DSTFormer import DownstreamFromRepr, SkelFsReprAdapter
from model.infogcn_graph import get_graph
from model.infogcn_modules import EncodingBlock, bn_init
from model.masking_utils import (
    apply_temporal_repeat_fill,
    combine_replace_mask,
    sample_block_mask,
)


def load_infogcn_state_dict(checkpoint_path: str) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        else:
            state_dict = checkpoint
    else:
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    return {k.replace("module.", ""): v for k, v in state_dict.items()}


def _feature_to_btvd(x: torch.Tensor) -> torch.Tensor:
    """(B*M, D, T, V) -> (B*M, T, V, D)."""
    return rearrange(x, "bm d t v -> bm t v d")


class InfoGCN(nn.Module):
    """
    InfoGCN encoder adapted as a SkPr backbone.

    Input ``x``: (B, C, T, V, M)
    Final representation ``z``: (B, dim_rep)
    Foresight main repr ``y_t``: (B*M, T, V, 4*dim_feat) from layer l9
    Optional intermediates (l1–l9): (depth, B*M, T, V, 4*dim_feat), padded to a
    common width; ``select_ids`` indexes layers (0=l1 … 8=l9).
    """

    INTERM_LAYER_NAMES = ("l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9")
    LAYER_CHANNEL_MULT = (1, 1, 1, 2, 2, 2, 4, 4, 4)

    def __init__(
        self,
        num_point: int = 25,
        num_person: int = 2,
        in_channels: int = 3,
        graph: str = "ntu_rgb_d",
        num_head: int = 3,
        drop_out: float = 0.0,
        noise_ratio: float = 0.1,
        k: int = 1,
        gain: float = 1.0,
        num_class: int = 60,
        dim_feat: int = 64,
        dim_rep: int = 256,
        bb_learnable_future_masks: bool = False,
    ) -> None:
        
        super().__init__()
        self.num_point = num_point
        self.num_person = num_person
        self.dim_feat = dim_feat
        self.dim_rep = dim_rep
        self.num_joints = num_point
        self.bb_learnable_future_masks = bb_learnable_future_masks

        graph_obj = get_graph(graph)
        a = np.stack([np.eye(num_point)] * num_head, axis=0)
        self.register_buffer("A_vector", self._get_a_vector(graph_obj, k), persistent=False)

        base_channel = dim_feat
        self.data_bn = nn.BatchNorm1d(num_person * base_channel * num_point)
        self.noise_ratio = noise_ratio
        self.z_prior = nn.Parameter(torch.empty(num_class, dim_rep))
        self.to_joint_embedding = nn.Linear(in_channels, base_channel)
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_point, base_channel))

        self.l1 = EncodingBlock(base_channel, base_channel, a)
        self.l2 = EncodingBlock(base_channel, base_channel, a)
        self.l3 = EncodingBlock(base_channel, base_channel, a)
        self.l4 = EncodingBlock(base_channel, base_channel * 2, a, stride=2)
        self.l5 = EncodingBlock(base_channel * 2, base_channel * 2, a)
        self.l6 = EncodingBlock(base_channel * 2, base_channel * 2, a)
        self.l7 = EncodingBlock(base_channel * 2, base_channel * 4, a, stride=2)
        self.l8 = EncodingBlock(base_channel * 4, base_channel * 4, a)
        self.l9 = EncodingBlock(base_channel * 4, base_channel * 4, a)
        self.fc = nn.Linear(base_channel * 4, base_channel * 4)
        self.fc_mu = nn.Linear(base_channel * 4, base_channel * 4)
        self.fc_logvar = nn.Linear(base_channel * 4, base_channel * 4)

        nn.init.orthogonal_(self.z_prior, gain=gain)
        nn.init.xavier_uniform_(self.fc.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_uniform_(self.fc_mu.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.xavier_uniform_(self.fc_logvar.weight, gain=nn.init.calculate_gain("relu"))
        bn_init(self.data_bn, 1)
        self.drop_out = nn.Dropout(drop_out) if drop_out else nn.Identity()

        if self.bb_learnable_future_masks:
            raise NotImplementedError("bb_learnable_future_masks is not supported for InfoGCN yet")

    @staticmethod
    def _get_a_vector(graph_obj, k: int) -> torch.Tensor:
        a_outward = graph_obj.A_outward_binary
        eye = np.eye(graph_obj.num_node)
        return torch.from_numpy(eye - np.linalg.matrix_power(a_outward, k)).to(torch.float32)

    def latent_sample(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = logvar.mul(self.noise_ratio).exp()
            std = torch.clamp(std, max=100)
            eps = torch.empty_like(std).normal_()
            return eps.mul(std) + mu
        return mu

    @property
    def interm_dim(self) -> int:
        """Channel width used for stacked intermediate layer returns."""
        return self.dim_feat * 4

    @staticmethod
    def _upsample_temporal(x: torch.Tensor, target_t: int) -> torch.Tensor:
        """Repeat along time so (BM, C, t, V) matches the input sequence length T."""
        t = x.shape[2]
        if t == target_t:
            return x
        if target_t % t != 0:
            raise ValueError(
                f"Cannot upsample temporal dimension {t} -> {target_t} by repetition"
            )
        return x.repeat_interleave(target_t // t, dim=2)

    def _layer_to_btvd(self, x: torch.Tensor, target_t: int) -> torch.Tensor:
        x = self._upsample_temporal(x, target_t)
        x = _feature_to_btvd(x)
        channels = x.shape[-1]
        if channels < self.interm_dim:
            x = F.pad(x, (0, self.interm_dim - channels))
        return x

    def _layers_to_btvd(self, layers: list[torch.Tensor], target_t: int) -> torch.Tensor:
        return torch.stack([self._layer_to_btvd(feat, target_t) for feat in layers], dim=0)

    def _pool_y_t_to_mu_logvar(
        self, y_t: torch.Tensor, batch_size: int, num_views: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = rearrange(y_t, "(b m) t v d -> b m d (t v)", b=batch_size, m=num_views)
        x = x.mean(dim=3).mean(dim=1)  # (B, 4D)
        x = F.relu(self.fc(x))
        x = self.drop_out(x)
        return self.fc_mu(x), self.fc_logvar(x)

    def y_t_to_z(self, y_t: torch.Tensor, batch_size: int, num_views: int) -> torch.Tensor:
        """Map l9-style `(B*M, T, V, D)` features back to latent `z`."""
        z_mu, z_logvar = self._pool_y_t_to_mu_logvar(y_t, batch_size, num_views)
        return self.latent_sample(z_mu, z_logvar)

    def _encode(self, x: torch.Tensor):
        # x: (B, C, T, V, M)
        n, _, t, v, m = x.size()
        x = rearrange(x, "n c t v m -> (n m t) v c", m=m, v=v).contiguous()
        x = self.A_vector.to(x.device).expand(n * m * t, -1, -1) @ x
        x = self.to_joint_embedding(x)
        x += self.pos_embedding[:, : self.num_point]
        x = rearrange(x, "(n m t) v c -> n (m v c) t", m=m, t=t).contiguous()
        x = self.data_bn(x)
        x = rearrange(x, "n (m v c) t -> (n m) c t v", m=m, v=v).contiguous()

        layers = []
        for block in (self.l1, self.l2, self.l3, self.l4, self.l5, self.l6, self.l7, self.l8, self.l9):
            x = block(x)
            layers.append(x)

        c_new = x.size(1)
        x = x.view(n, m, c_new, -1)
        x = x.mean(3).mean(1)  # (B, 4D)
        x = F.relu(self.fc(x))
        x = self.drop_out(x)
        z_mu = self.fc_mu(x)
        z_logvar = self.fc_logvar(x)
        z = self.latent_sample(z_mu, z_logvar)  # (B, dim_rep)
        return z, layers, t

    def forward(
        self,
        x: torch.Tensor,
        return_intermediates: bool = False,
        interm_layers_config: Optional[dict] = None,
        replace_mask=None,
    ):
        interm_layers_config = interm_layers_config or {}
        z, layers, seq_len = self._encode(x)

        if not return_intermediates:
            return z

        stacked = self._layers_to_btvd(layers, seq_len)  # (9, B*M, T, V, interm_dim)
        y_t = stacked[8]  # l9, temporally aligned to input T

        select_ids = interm_layers_config.get("select_ids", [])
        if len(select_ids) > 0:
            stacked = stacked[select_ids]
        return y_t, stacked


class InfoGCNForesight(nn.Module):
    """Foresight wrapper for InfoGCN, mirroring DSTformerForesight."""

    def __init__(
        self,
        backbone: InfoGCN,
        modality: str,
        fs_dim: int = 1024,
        fs_depth: int = 8,
        fs_mlp_ratio: float = 2.0,
        seq_len: int = 64,
        fs_interm_layers_config: Optional[dict] = None,
        fs_use_repr_adapter: bool = False,
        fs_repr_adapter_mlp_ratio: float = 2.0,
        fs_seperable_attention: bool = True,
        fs_masking_mode: str = "replace",
        fs_block_mask_prob: float = 0.0,
        fs_block_mask_num_blocks=(1, 3),
        fs_block_mask_size=(2, 6),
        fs_block_mask_mode: str = "add",
    ) -> None:
        super().__init__()
        self.modality = modality
        self.backbone = backbone
        self.fs_dim = fs_dim
        self.seq_len = seq_len
        self.fs_depth = fs_depth
        self.fs_interm_layers_config = fs_interm_layers_config or {"select_ids": []}
        self.fs_use_repr_adapter = fs_use_repr_adapter
        self.fs_masking_mode = str(fs_masking_mode)
        self.fs_block_mask_prob = float(fs_block_mask_prob)
        self.fs_block_mask_num_blocks = list(fs_block_mask_num_blocks)
        self.fs_block_mask_size = list(fs_block_mask_size)
        self.fs_block_mask_mode = str(fs_block_mask_mode)

        assert "select_ids" in self.fs_interm_layers_config
        self.fs_interm_n_layers = len(self.fs_interm_layers_config["select_ids"])
        self.backbone_dim = self.backbone.interm_dim * (1 + self.fs_interm_n_layers)
        self.skip_fs = self.fs_depth == 0

        if not self.skip_fs:
            self.skel_fs_repr_adapter = (
                SkelFsReprAdapter(self.backbone_dim, mlp_ratio=fs_repr_adapter_mlp_ratio)
                if fs_use_repr_adapter
                else nn.Identity()
            )
            self.skel_fs_embed = nn.Linear(self.backbone_dim, self.fs_dim, bias=True)
            self.skel_fs_temporal_pos = PositionalEncoding(self.fs_dim)
            self.skel_fs_replace_vector = nn.Parameter(torch.zeros(1, 1, 1, self.fs_dim))
            nn.init.normal_(self.skel_fs_replace_vector, std=0.02)
            self.skel_fs_maskvit = MaskTransformer(
                shape=[self.seq_len, self.backbone.num_joints],
                embedding_dim=self.backbone_dim,
                hidden_dim=self.fs_dim,
                mlp_dim=self.fs_dim * fs_mlp_ratio,
                depth=self.fs_depth,
                need_weights=False,
                seperable_attention=fs_seperable_attention,
            )

    def _maybe_apply_input_block_mask(self, data, replace_mask, is_training: bool):
        if not (is_training and self.training and self.fs_block_mask_prob > 0.0):
            return data, replace_mask
        B, _, T, _, _ = data.shape
        block_mask = sample_block_mask(
            B, T,
            self.fs_block_mask_num_blocks,
            self.fs_block_mask_size,
            self.fs_block_mask_prob,
            data.device,
        )
        replace_mask = combine_replace_mask(replace_mask, block_mask, self.fs_block_mask_mode)
        data = apply_temporal_repeat_fill(data, replace_mask, time_dim=2)
        return data, replace_mask

    def get_mask_tokens(self, x_embedded: torch.Tensor, replace_mask: torch.Tensor, is_training: bool = True):
        b, t, j, d = x_embedded.shape
        del is_training
        if replace_mask.sum() == 0:
            return x_embedded

        nviews = b // replace_mask.shape[0]
        replace_mask_repeated = replace_mask.unsqueeze(-1).unsqueeze(-1).repeat(nviews, 1, j, 1)
        if self.fs_masking_mode == "replace":
            future_masks = self.skel_fs_replace_vector.expand(b, t, j, -1)
            return torch.where(replace_mask_repeated, future_masks, x_embedded)
        if self.fs_masking_mode == "edit":
            return x_embedded + replace_mask_repeated * self.skel_fs_replace_vector
        raise ValueError(f"Invalid fs_masking_mode={self.fs_masking_mode!r}")

    def forward(
        self,
        jt,
        js,
        bt,
        bs,
        mt,
        ms,
        data,
        replace_mask,
        is_training: bool = True,
    ):
        data, replace_mask = self._maybe_apply_input_block_mask(data, replace_mask, is_training=is_training)

        y_t, intermediates = self.backbone(
            data,
            return_intermediates=True,
            interm_layers_config=self.fs_interm_layers_config,
            replace_mask=replace_mask,
        )
        dim_main = y_t.shape[-1]
        intermediates = einops.rearrange(intermediates, "depth B T J D -> B T J (D depth)")

        if self.fs_interm_n_layers > 0:
            full_repr = torch.cat([y_t, intermediates], dim=-1)
        else:
            full_repr = y_t

        if self.skip_fs:
            y_t_out = full_repr[:, :, :, :dim_main]
            if self.fs_interm_n_layers > 0:
                intermediates_out = full_repr[:, :, :, dim_main:]
                intermediates_out = einops.rearrange(
                    intermediates_out, "B T J (D depth) -> depth B T J D", depth=self.fs_interm_n_layers
                )
            else:
                intermediates_out = None
            return y_t_out, intermediates_out

        full_repr = self.skel_fs_repr_adapter(full_repr)
        full_repr = self.skel_fs_embed(full_repr)
        masked_repr = self.get_mask_tokens(full_repr, replace_mask=replace_mask, is_training=is_training)
        masked_repr = rearrange(masked_repr, "b t j d -> (b j) t d")
        masked_repr = self.skel_fs_temporal_pos(masked_repr)
        masked_repr = rearrange(masked_repr, "(b j) t d -> b t j d", j=self.backbone.num_joints)
        x_pred, _ = self.skel_fs_maskvit(masked_repr, return_attn=False)
        full_repr_out = einops.rearrange(x_pred, "B (T J) D -> B T J D", T=self.seq_len, J=self.backbone.num_joints)

        if self.fs_interm_n_layers > 0:
            y_t_out = full_repr_out[:, :, :, :dim_main]
            intermediates_out = full_repr_out[:, :, :, dim_main:]
            intermediates_out = einops.rearrange(
                intermediates_out, "B T J (D depth) -> depth B T J D", depth=self.fs_interm_n_layers
            )
        else:
            y_t_out = full_repr_out
            intermediates_out = None
        return y_t_out, intermediates_out


class Downstream(nn.Module):
    def __init__(
        self,
        num_class: int = 60,
        modality=None,
        use_embed=None,
        use_intermediate_repr: bool = False,
        interm_layers_config: Optional[dict] = None,
        handle_views: str = "avg",
        handle_time: str = "avg",
        bb_learnable_future_masks: bool = False,
        **encoder_args,
    ) -> None:
        super().__init__()
        self.backbone = InfoGCN(bb_learnable_future_masks=bb_learnable_future_masks, **encoder_args)
        if use_intermediate_repr:
            raise NotImplementedError("InfoGCN downstream does not support use_intermediate_repr; use it only in pretraining.")
        self.use_intermediate_repr = use_intermediate_repr
        self.interm_layers_config = interm_layers_config or {}
        self.dim_model = self.backbone.dim_rep
        self.handle_views = handle_views
        self.handle_time = handle_time
        self.num_class = num_class
        self.fc = nn.Linear(self.dim_model, num_class)

    def forward(self, jt, js, bt, bs, mt, ms, data, replace_mask=None, ret_repr=False, shortcutted_ds_repr=None):
        if shortcutted_ds_repr is not None:
            return self.fc(shortcutted_ds_repr)

        y_rep = self.backbone(data)

        if ret_repr:
            return y_rep
        return self.fc(y_rep)


class DownstreamWithForesight(nn.Module):
    def __init__(
        self,
        fs_dim,
        seq_len,
        fs_depth,
        fs_mlp_ratio,
        fs_interm_layers_config,
        fs_use_repr_adapter: bool = False,
        fs_repr_adapter_mlp_ratio: float = 2.0,
        fs_seperable_attention: bool = True,
        fs_masking_mode: str = "replace",
        fs_block_mask_prob: float = 0.0,
        fs_block_mask_num_blocks=(1, 3),
        fs_block_mask_size=(2, 6),
        fs_block_mask_mode: str = "add",
        num_class: int = 60,
        modality=None,
        use_embed=None,
        handle_views: str = "avg",
        handle_time: str = "avg",
        use_intermediate_repr: bool = False,
        interm_layers_config: Optional[dict] = None,
        bb_learnable_future_masks: bool = False,
        **encoder_args,
    ) -> None:

        super().__init__()
        encoder_args["num_class"] = num_class
        bb = InfoGCN(bb_learnable_future_masks=bb_learnable_future_masks, **encoder_args)
        if use_intermediate_repr:
            raise NotImplementedError("InfoGCN downstream does not support use_intermediate_repr; use it only in pretraining.")
        self.foresight = InfoGCNForesight(
            bb,
            modality=modality,
            fs_dim=fs_dim,
            seq_len=seq_len,
            fs_depth=fs_depth,
            fs_mlp_ratio=fs_mlp_ratio,
            fs_interm_layers_config=fs_interm_layers_config,
            fs_use_repr_adapter=fs_use_repr_adapter,
            fs_repr_adapter_mlp_ratio=fs_repr_adapter_mlp_ratio,
            fs_seperable_attention=fs_seperable_attention,
            fs_masking_mode=fs_masking_mode,
            fs_block_mask_prob=fs_block_mask_prob,
            fs_block_mask_num_blocks=fs_block_mask_num_blocks,
            fs_block_mask_size=fs_block_mask_size,
            fs_block_mask_mode=fs_block_mask_mode,
        )
        self.handle_time = handle_time
        self.seq_len = seq_len
        self.handle_views = handle_views
        self.use_intermediate_repr = use_intermediate_repr
        self.interm_layers_config = interm_layers_config or {}
        self.dim_model = bb.dim_rep
        self.num_class = num_class
        self.fc = nn.Linear(self.dim_model, num_class)

    def forward(
        self,
        jt,
        js,
        bt,
        bs,
        mt,
        ms,
        data,
        replace_mask,
        ret_repr=False,
        shortcutted_ds_repr=None,
    ):

        if shortcutted_ds_repr is not None:
            return self.fc(shortcutted_ds_repr)

        b, _, _, _, m = data.shape
        fs_main, fs_interm = self.foresight(
            jt, js, bt, bs, mt, ms, data, replace_mask
        )  # fs_main corresponds to predicted y_t after foresight

        # Recover the latent representation exactly from the predicted l9-style
        # features, then classify from z.
        y_rep_foresight = self.foresight.backbone.y_t_to_z(fs_main, batch_size=b, num_views=m)
        if ret_repr:
            return y_rep_foresight
        return self.fc(y_rep_foresight)


__all__ = [
    "InfoGCN",
    "InfoGCNForesight",
    "Downstream",
    "DownstreamWithForesight",
    "DownstreamFromRepr",
    "load_infogcn_state_dict",
]
