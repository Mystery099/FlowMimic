import math

import torch
import torch.cuda.amp as amp
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from .attention import flash_attention
from common.distributed.advanced_wan import is_unified_parallel_initialized
from common.mlao import gradient_checkpointing
import types
from typing import Any, Dict, List, Optional, Tuple, Union
from einops import rearrange
from models.dit import na
from common.distributed import get_device, get_local_rank, get_world_size
from common.distributed.ops import (
    gather_heads_scatter_seq,
    gather_seq_scatter_heads_qkv,
    gather_seq_scatter_heads,
    remove_seqeunce_parallel_padding,
)

from .model import (
    sinusoidal_embedding_1d,
    rope_params,
    rope_apply,
    WanRMSNorm,
    WanLayerNorm,
    MLPProj,
    WanModel,
    WanSelfAttention,
    WanT2VCrossAttention,
    Head,
)
from models.dit.attention import FlashAttentionVarlen

__all__ = ['WanModel']

T5_CONTEXT_TOKEN_NUMBER = 512
FIRST_LAST_FRAME_CONTEXT_TOKEN_NUMBER = 257 * 2


@amp.autocast(enabled=False)
def na_rope_apply(x, seq_lens, grid_sizes, freqs):
    """
        x: [total_lens, num_heads, head_dim]
        seq_lens(Tensor): [B]
        grid_sizes(Tensor): [B, 3]
    """
    n, c = x.size(1), x.size(2) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    start_ = 0
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = int(f * h * w)
        end_ = start_ + seq_len
        x_i = x[start_: end_]
        x_i = torch.view_as_complex(
            x_i.to(torch.float64).reshape((seq_len, n, -1, 2))
        )
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(-2)
        output.append(x_i)

        start_ += seq_len
    
    return torch.cat(output, dim=0).float()


class NaHead(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        with amp.autocast(dtype=torch.float32, enabled=True):
            e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)         
            e = [ei.squeeze(1) for ei in e]
            x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class NaWanSelfAttention(WanSelfAttention):
    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.attn = FlashAttentionVarlen()

    def forward(self, x, seq_lens, grid_sizes, freqs):
        r"""
        x(Tensor): [total_lens, C]
        seq_lens: 1d tensor [B]
        Return(Tensor): [total_lens, C]
        """

        q = self.norm_q(self.q(x))  # [total_lens, C]  in wan, norm comes before .view
        k = self.norm_k(self.k(x))  # [total_lens, C]
        v = self.v(x)  # [total_lens, C]

        q = rearrange(q, "l (h d) -> l h d", h=self.num_heads, d=self.head_dim)
        k = rearrange(k, "l (h d) -> l h d", h=self.num_heads, d=self.head_dim)
        v = rearrange(v, "l (h d) -> l h d", h=self.num_heads, d=self.head_dim)

        # support sequence parallel
        q = gather_seq_scatter_heads(q, seq_dim=0, head_dim=1)
        k = gather_seq_scatter_heads(k, seq_dim=0, head_dim=1)
        v = gather_seq_scatter_heads(v, seq_dim=0, head_dim=1)

        # remove padding if sequence parallel
        q = remove_seqeunce_parallel_padding(q, dim=0, unpad_dim_size=seq_lens.sum())
        k = remove_seqeunce_parallel_padding(k, dim=0, unpad_dim_size=seq_lens.sum())
        v = remove_seqeunce_parallel_padding(v, dim=0, unpad_dim_size=seq_lens.sum())

        # apply rope
        q = na_rope_apply(q, seq_lens, grid_sizes, freqs)
        k = na_rope_apply(k, seq_lens, grid_sizes, freqs)

        x = self.attn(
            q=q.bfloat16(),
            k=k.bfloat16(),
            v=v.bfloat16(),
            cu_seqlens_q=na.cu_seqlens(seq_lens),
            cu_seqlens_k=na.cu_seqlens(seq_lens),
            max_seqlen_q=na.max_seqlen(seq_lens),
            max_seqlen_k=na.max_seqlen(seq_lens),
        ).type_as(q)

        x = rearrange(x, "l h d -> l (h d)")
        x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside

        x = self.o(x)
        return x


class NaWanT2VCrossAttention(WanT2VCrossAttention):
    def __init__(
        self,
        dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6
    ):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)
        self.attn = FlashAttentionVarlen()

    def forward(self, x, seq_lens, context, context_lens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=None, n_layer=None, layer_num=None, attn_mask_layer_lst=None):
        r"""
        x(Tensor): [total_lens, C]
        context(Tensor): [total_lens, C]
        context_lens(Tensor): [B]
        Return(Tensor): [total_lens, C]
        """
        n, d = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(-1, n, d)
        k = self.norm_k(self.k(context)).view(-1, n, d)
        v = self.v(context).view(-1, n, d)

        # support sequence parallel here
        q = gather_seq_scatter_heads(q, seq_dim=0, head_dim=1)
        k = gather_seq_scatter_heads(k, seq_dim=0, head_dim=1)
        v = gather_seq_scatter_heads(v, seq_dim=0, head_dim=1)
        # remove padding if sequence parallel
        q = remove_seqeunce_parallel_padding(q, dim=0, unpad_dim_size=seq_lens.sum())
        k = remove_seqeunce_parallel_padding(k, dim=0, unpad_dim_size=context_lens.sum())
        v = remove_seqeunce_parallel_padding(v, dim=0, unpad_dim_size=context_lens.sum())

        x = self.attn(
            q=q.bfloat16(),
            k=k.bfloat16(),
            v=v.bfloat16(),
            cu_seqlens_q=na.cu_seqlens(seq_lens),
            cu_seqlens_k=na.cu_seqlens(context_lens),
            max_seqlen_q=na.max_seqlen(seq_lens),
            max_seqlen_k=na.max_seqlen(context_lens),
        )
        
        if layer_num in attn_mask_layer_lst and 19 in sample_task_ids:
            
            attn_weight = torch.zeros(x.shape[0]).to(device=x.device, dtype=x.dtype)
            cur_seq_lens = cur_context_lens = cur_num_item_sum = 0
            for num_item, task_id, sense_text_token_start_idx, sense_text_token_end_idx in zip(num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx):
                if task_id == 19:
                    ref_num_item = num_item - 1
                    ref_seq_lens = cur_seq_lens + seq_lens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                    ref_context_lens = cur_context_lens + context_lens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                    tar_seq_lens = seq_lens[cur_num_item_sum + ref_num_item]
                    tar_context_lens = context_lens[cur_num_item_sum + ref_num_item]

                    sample_grid_size_lst = grid_sizes[cur_num_item_sum: cur_num_item_sum + num_item].tolist()
                    f_ref, h_ref, w_ref = sample_grid_size_lst[0]
                    ref_seq_lens_first_frame = 1 * h_ref * w_ref

                    q_ref = q[cur_seq_lens: cur_seq_lens + ref_seq_lens_first_frame].clone()
                    k_tar = k[ref_context_lens: ref_context_lens + tar_context_lens].clone()
                    v_tar = v[ref_context_lens: ref_context_lens + tar_context_lens].clone()
                    q_reshape = q_ref.unsqueeze(0).transpose(1, 2)
                    k_reshape = k_tar.unsqueeze(0).transpose(1, 2)
                    value_ones = torch.eye(k_tar.shape[0], device=k_tar.device, dtype=k_tar.dtype) 
                    attn_weight_tar = torch.nn.functional.scaled_dot_product_attention(
                        q_reshape, k_reshape, value_ones, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
                    attn_weight_tar = attn_weight_tar.mean(1)[0, :, sense_text_token_start_idx: sense_text_token_end_idx].mean(-1).clone()

                    attn_weight[ref_seq_lens: ref_seq_lens + ref_seq_lens_first_frame] = attn_weight_tar.clone()
                cur_seq_lens += seq_lens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
                cur_context_lens += context_lens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
                cur_num_item_sum += num_item
        else:
            attn_weight = None
        x = x.flatten(1)
        x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside
        x = self.o(x)

        return x, attn_weight


class NaWanI2VCrossAttention(nn.Module):
    def forward(self):
        raise NotImplementedError


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': NaWanT2VCrossAttention,
    'i2v_cross_attn': NaWanI2VCrossAttention,
}


class NaWanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)

        self.self_attn = NaWanSelfAttention(dim, num_heads, window_size, qk_norm, eps)

        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x: List[torch.Tensor],
        e: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor,
        context: torch.BoolTensor,
        context_lens,
        **kwargs,
    ):
        r"""
        Args:
            x(List): each with [1, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W), shape after patchify
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
            context(Tensor): Shape [total_context_len, C]
            context_lens(Tensor): Shape [B]
        """

        with amp.autocast(dtype=torch.float32, enabled=True):
            e = (self.modulation + e).chunk(6, dim=1)
            e = [ei.squeeze(1) for ei in e]
            assert e[0].dtype == torch.float32

        # self-attention 
        y = self.self_attn(
            self.norm1(x).float() * (1 + e[1]) + e[0],
            seq_lens,
            grid_sizes,
            freqs,
        )

        with amp.autocast(dtype=torch.float32, enabled=True):
            x = x + y * e[2]
        
        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), seq_lens, context, context_lens)
            y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
            with amp.autocast(dtype=torch.float32, enabled=True):
                x = x + y * e[5]
            return x
    
        x = cross_attn_ffn(x, context, context_lens, e)
        return x

class NaWanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']

    gradient_checkpointing = False

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 txt_in_dim=3584,
                 gradient_checkpoint=False,
                 **kwargs,
    ):
        super().__init__()

        assert model_type in ['t2v', 'i2v', 'flf2v', 'vace']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            NaWanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = NaHead(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ], dim=1)

        if model_type == 'i2v' or model_type == 'flf2v':
            self.img_emb = MLPProj(1280, dim, flf_pos_emb=model_type == 'flf2v')

        self.gradient_checkpointing = gradient_checkpoint

        # initialize weights
        self.init_weights()

    def set_gradient_checkpointing(self, enable: bool):
        self.gradient_checkpointing = enable

    def forward(
        self,
        x: List[torch.Tensor],
        t: torch.Tensor,
        context: List[torch.Tensor],
        seq_len: int,  # max sample length
        clip_fea: Optional[torch.Tensor] = None,
        y: Optional[List[torch.Tensor]] = None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode or first-last-frame-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v' or self.model_type == 'flf2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]  # each [1,c,f,h_patchify,w_patchify]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])  # [b, 3] shape after patchify
        x = [u.flatten(2).transpose(1, 2) for u in x]  # List with each [1, seqlen, c]

        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long, device=x[0].device)
        assert seq_lens.max() <= seq_len, f"{seq_lens.max()} > {seq_len}"

        # time embeddings
        with amp.autocast(dtype=torch.float32, enabled=True):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float()
            )  # [b, c]
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))  # [b, 6, c]
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        e = e.repeat_interleave(seq_lens, dim=0)    # [total_lens, c]
        e0 = e0.repeat_interleave(seq_lens, dim=0)  # [total_lens, 6, c]

        # context in na-format
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))  # [b, 512, c]
        context = torch.split(context, split_size_or_sections=1, dim=0)
        context = [c.squeeze(0) for c in context]

        context_lens = torch.tensor([u.size(0) for u in context], dtype=torch.long, device=context[0].device)
        context = torch.cat(context, dim=0)  # [total_context_lens, c]

        if clip_fea is not None:
            raise NotImplementedError

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens)

        x = torch.cat(x, dim=1).squeeze(0)  # [total_lens, C]

        for block in self.blocks:
            x = gradient_checkpointing(
                enabled=(self.gradient_checkpointing and self.training),
                module=block,
                x=x,
                **kwargs,
            )

        # head
        x = self.head(x, e)

        # unflatten to a list
        x = na.unflatten(x, grid_sizes)  # list of [t, h, w, c]

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        return [u.float() for u in x]

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u.view(*v, *self.patch_size, c)
            # u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)