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
from common.distributed.ops import slice_inputs
from common.distributed.ops import (
    gather_heads_scatter_seq,
    gather_seq_scatter_heads_qkv,
    gather_seq_scatter_heads,
    remove_seqeunce_parallel_padding,
    gather_outputs,
)
from common.cache import Cache

from .na_model import (
    NaWanModel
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

from .rope_func import edit_na_rope_apply, edit_na_separate_3d_rope
from .attn_func import edit_self_attn_forward

def edit_self_attn_forward_original(self, x, sample_seqlens, grid_sizes, num_items, sample_task_ids, freqs, **kwargs):
    cache = kwargs.get("cache", None)

    x = x.to(dtype=torch.bfloat16)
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
    q = remove_seqeunce_parallel_padding(q, dim=0, unpad_dim_size=sample_seqlens.sum())
    k = remove_seqeunce_parallel_padding(k, dim=0, unpad_dim_size=sample_seqlens.sum())
    v = remove_seqeunce_parallel_padding(v, dim=0, unpad_dim_size=sample_seqlens.sum())

    if self.rope_method == "default":
        q = edit_na_rope_apply(q, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope"))
        k = edit_na_rope_apply(k, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope"))
    elif self.rope_method == "rope3d_by_item":
        abs_pos_emb = kwargs["item_abs_pos_emb"].unsqueeze(1)
        q += abs_pos_emb
        k += abs_pos_emb
        q = edit_na_separate_3d_rope(q, sample_seqlens, grid_sizes, num_items, freqs)
        k = edit_na_separate_3d_rope(k, sample_seqlens, grid_sizes, num_items, freqs)

    x = self.attn(
        q=q.bfloat16(),
        k=k.bfloat16(),
        v=v.bfloat16(),
        cu_seqlens_q=na.cu_seqlens(sample_seqlens),
        cu_seqlens_k=na.cu_seqlens(sample_seqlens),
        max_seqlen_q=na.max_seqlen(sample_seqlens),
        max_seqlen_k=na.max_seqlen(sample_seqlens),
    ).type_as(q)

    x = rearrange(x, "l h d -> l (h d)")
    x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside

    x = self.o(x)
    return x

def edit_block_forward(self, x, n_layer, layer_num, attn_mask_layer_lst, e, sample_seqlens, item_seqlens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, freqs, context, context_lens, cache, item_abs_pe_once=False, attn_weight=None, **kwargs):             
    with amp.autocast(dtype=torch.float32, enabled=True):
        e = (self.modulation + e).chunk(6, dim=1)
        e = [ei.squeeze(1) for ei in e]
        assert e[0].dtype == torch.float32
    
    # self-attention
    y = self.self_attn(
        self.norm1(x) * (1 + e[1]) + e[0],
        sample_seqlens,
        grid_sizes,   # grid_sizes by item here
        num_items,
        sample_task_ids,
        freqs,
        item_seqlens=item_seqlens,
        cache=cache,
        item_abs_pe_once=item_abs_pe_once,
        **kwargs,
    )

    with amp.autocast(dtype=torch.float32, enabled=True):
        x = x + y * e[2]
    
    # cross-attention & ffn function
    # cross_attn in a item, no-change
    def cross_attn_ffn(x, context, context_lens, e, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=None, n_layer=None, layer_num=None, attn_mask_layer_lst=None):
        x_cross, attn_weight = self.cross_attn(self.norm3(x), item_seqlens, context, context_lens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=attn_weight, n_layer=n_layer, layer_num=layer_num, attn_mask_layer_lst=attn_mask_layer_lst)
        x = x + x_cross
        y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
        with amp.autocast(dtype=torch.float32, enabled=True):
            x = x + y * e[5]
        return x, attn_weight

    x, attn_weight = cross_attn_ffn(x, context, context_lens, e, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=attn_weight, n_layer=n_layer, layer_num=layer_num, attn_mask_layer_lst=attn_mask_layer_lst)
    return x, attn_weight

class EditNaWanModel(NaWanModel):

    @register_to_config
    def __init__(self, *args, **kwargs):    
        super().__init__(*args, **kwargs)

        self.start_checkpoint = kwargs.get("start_checkpoint", 2)

        self.rope_method = kwargs.get("rope_method", "default")
        assert self.rope_method in ["default", "rope3d_by_item"]

        self.self_attn_method = kwargs.get("self_attn_method", "full")
        assert self.self_attn_method in ["full", "reference_inject"]

        if kwargs.get("use_abs_item_pe"):
            # per-item absolute position embedding
            dim = kwargs["dim"]
            num_heads = kwargs["num_heads"]
            self.item_abs_pe_once = kwargs.get("item_abs_pe_once", False)
            if self.item_abs_pe_once:
                self.item_abs_pe = nn.Embedding(32, dim)
            else:
                self.item_abs_pe = nn.Embedding(32, dim // num_heads)
            self.only_ref_item_abs_pe = kwargs.get("only_ref_item_abs_pe", False)
        else:
            self.item_abs_pe = None

        # hack edit block forward
        for block in self.blocks:
            block.forward = types.MethodType(edit_block_forward, block)
            if self.self_attn_method == "full":
                block.self_attn.forward = types.MethodType(edit_self_attn_forward_original, block.self_attn)
            elif self.self_attn_method == "reference_inject": # True
                block.self_attn.forward = types.MethodType(edit_self_attn_forward, block.self_attn)
            
            block.self_attn.rope_method = self.rope_method # "rope3d_by_item"

        # cache
        self.cache = Cache(kwargs.get("cache_precompute", False))
        self.enable_cache = kwargs.get("enable_dit_cache", False)

        self.init_weights_derived()

    def forward(
        self,
        x: List[torch.Tensor],
        t: torch.Tensor,
        context: List[torch.Tensor],
        sample_seqlens: torch.Tensor = None,
        num_items: torch.Tensor = None,
        sample_task_ids: torch.Tensor = None,
        gt_sense_text_token_start_idx: torch.Tensor = None,
        gt_sense_text_token_end_idx: torch.Tensor = None,
        **kwargs,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input item tensors, each item with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [total_items]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            sample_seqlens (Tensor):
                sequence length of each sample (patchified). shape = [B]
            item_seqlens (Tensor):
                sequence length of each item. shape = [total_items]
            num_items (Tensor):
                num of items in each sample. shape = [B]
        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        cache = self.cache
        cache.reset(disable_cache=not self.enable_cache)

        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if num_items is None:
            num_items = torch.tensor([1] * len(x), dtype=torch.long, device=device)
        if sample_task_ids is None:
            sample_task_ids = torch.tensor([1] * len(x), dtype=torch.long, device=device)
        if gt_sense_text_token_start_idx is None:
            gt_sense_text_token_start_idx = torch.tensor([0] * len(x), dtype=torch.long, device=device)
        if gt_sense_text_token_end_idx is None:
            gt_sense_text_token_end_idx = torch.tensor([0] * len(x), dtype=torch.long, device=device)

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]  # each [1,c,f,h_patchify,w_patchify]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])  # [num_items, 3] shape after patchify
        x = [u.flatten(2).transpose(1, 2) for u in x]  # List with each [1, seqlen, c]

        item_seqlens = torch.tensor([u.size(1) for u in x], dtype=torch.long, device=x[0].device)
        if sample_seqlens is None:
            # patchify
            sample_seqlens = item_seqlens

        with amp.autocast(dtype=torch.float32, enabled=True):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float()
            )  # [b, c]
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))  # [num_items, 6, c]
            assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # timestep repeat by sample
        # e = e.repeat_interleave(sample_seqlens, dim=0)    # [total_lens, c]
        # e0 = e0.repeat_interleave(sample_seqlens, dim=0)  # [total_lens, 6, c]
        # timestep repeat by item
        e = e.repeat_interleave(item_seqlens, dim=0)
        e0 = e0.repeat_interleave(item_seqlens, dim=0)

        # timestep_emb sequence slice
        e = slice_inputs(e, dim=0)
        e0 = slice_inputs(e0, dim=0)

        # context in na-format
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))  # [b, 512, c]
        context = torch.split(context, split_size_or_sections=1, dim=0)
        context = [c.squeeze(0) for c in context]

        # context_lens by each item
        context_lens = torch.tensor([u.size(0) for u in context], dtype=torch.long, device=context[0].device)
        context = torch.cat(context, dim=0)  # [total_context_lens, c]
        # context sequence slice context
        context = slice_inputs(context, dim=0)

        # arguments
        kwargs = dict(
            e=e0,
            sample_seqlens=sample_seqlens,
            item_seqlens=item_seqlens,
            num_items=num_items,
            sample_task_ids=sample_task_ids,
            gt_sense_text_token_start_idx=gt_sense_text_token_start_idx,
            gt_sense_text_token_end_idx=gt_sense_text_token_end_idx,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            cache=cache,
            item_abs_pe_once=self.item_abs_pe_once,
            attn_weight=None,
        )

        if self.item_abs_pe:
            batch_item_abs_pe = []
            if self.only_ref_item_abs_pe:
                for num_item in num_items:
                    # not added for the target item
                    item_abs_pos_emb = torch.zeros((1, self.dim // self.num_heads), device=x[0].device)
                    if num_item > 1:
                        # absolute position embedding of the ref items
                        ref_item_abs_pos_emb = self.item_abs_pe(torch.arange(num_item - 1, device=x[0].device))
                        item_abs_pos_emb = torch.cat([ref_item_abs_pos_emb, item_abs_pos_emb], dim=0)

                    batch_item_abs_pe.append(item_abs_pos_emb)
            else:
                for num_item in num_items:
                    item_abs_pos_emb = self.item_abs_pe(torch.arange(0, 1, device=x[0].device))
                    if num_item > 1:
                        ref_item_abs_pos_emb = self.item_abs_pe(torch.arange(1, num_item, device=x[0].device))
                        item_abs_pos_emb = torch.cat([ref_item_abs_pos_emb, item_abs_pos_emb], dim=0)

                    batch_item_abs_pe.append(item_abs_pos_emb)
            
            batch_item_abs_pe = torch.cat(batch_item_abs_pe, dim=0)
            batch_item_abs_pe = batch_item_abs_pe.repeat_interleave(item_seqlens, dim=0)  # [total_seqlens, head_dim]
            kwargs["item_abs_pos_emb"] = batch_item_abs_pe

        x = torch.cat(x, dim=1).squeeze(0)  # [total_lens, C]
        if self.item_abs_pe_once:
            x = x + batch_item_abs_pe

        # vid sequence slice x
        x = slice_inputs(x, dim=0)

        n_layer = len(self.blocks)
        layer_num = 0

        self.attn_mask_layer_lst = [i for i in range(n_layer)]
        self.attn_weight_lst = []
        for i_layer, block in enumerate(self.blocks):
            x, attn_weight = gradient_checkpointing(
                enabled=(self.gradient_checkpointing and self.training and i_layer >= self.start_checkpoint),
                module=block,
                x=x,
                n_layer=n_layer,
                layer_num=layer_num,
                attn_mask_layer_lst=self.attn_mask_layer_lst,
                **kwargs,
            )
            layer_num += 1
            if attn_weight is not None:
                attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
                self.attn_weight_lst.append(attn_weight)

        # head
        x = self.head(x, e)

        x = gather_outputs(x, gather_dim=0, padding_dim=None)
        x = remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=sample_seqlens.sum())

        # if attn_weight is not None:
        #     attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
        if len(self.attn_weight_lst) > 0:
            attn_weight = torch.stack(self.attn_weight_lst, dim=0).mean(dim=0)


        # unflatten to a item list
        x = na.unflatten(x, grid_sizes)  # list of [t, h, w, c]
        if attn_weight is not None:
            attn_weight = na.unflatten(attn_weight, grid_sizes)  # list of [t, h, w, c]
    
        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        if attn_weight is not None:
            return [u.float() for u in x], [u.float() for u in attn_weight]
        else:
            return [u.float() for u in x], None

    def init_weights_derived(self):
        if self.item_abs_pe:
            nn.init.constant_(self.item_abs_pe.weight, 0)