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
from .rope_func import edit_na_rope_apply, edit_na_separate_3d_rope

def get_target_ref_item_len(item_seqlens, num_items):
    device = item_seqlens.device
    item_offset = 0

    item_ref_seqlens = []
    sample_target_seqlens = []
    sample_ref_seqlens = []

    ref_item_index = []
    target_item_index = (torch.cumsum(num_items, dim=0) - 1).tolist()
    for n_item in (num_items.tolist()):
        item_ref_seqlens.append(item_seqlens[item_offset: item_offset + n_item - 1])
        sample_target_seqlens.append(item_seqlens[item_offset + n_item - 1])
        sample_ref_seqlens.append(item_seqlens[item_offset: item_offset + n_item - 1].sum())

        ref_item_index.extend(list(range(item_offset, item_offset + n_item - 1)))

        item_offset += n_item

    # ref_item_index = torch.cat(ref_item_index, dim=0)
    item_ref_seqlens = torch.cat(item_ref_seqlens, dim=0)
    sample_target_seqlens = torch.tensor(sample_target_seqlens, device=device)
    sample_ref_seqlens = torch.tensor(sample_ref_seqlens, device=device)
    return item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index


def edit_self_attn_forward(self, x, sample_seqlens, grid_sizes, num_items, sample_task_ids, freqs, item_seqlens, item_abs_pe_once=False, **kwargs):
    # all ref items compute attention with itself while no attention with any other items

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
        if not item_abs_pe_once:
            abs_pos_emb = kwargs["item_abs_pos_emb"].unsqueeze(1)
            q += abs_pos_emb
            k += abs_pos_emb
        q = edit_na_separate_3d_rope(q, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope3d_by_item"))
        k = edit_na_separate_3d_rope(k, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope3d_by_item"))

    # 1. split ref and target
    ref_items_q, ref_items_k, ref_items_v = [], [], []
    target_items_q, target_items_k, target_items_v = [], [], []

    # list, each is a single item
    all_items_q, all_items_k, all_items_v = \
        list(q.split(item_seqlens.tolist(), dim=0)), \
        list(k.split(item_seqlens.tolist(), dim=0)), \
        list(v.split(item_seqlens.tolist(), dim=0)),

    if cache is not None:
        item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index = \
            cache("get_target_ref_item_len", get_target_ref_item_len, item_seqlens, num_items)
    else:
        item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index = get_target_ref_item_len(item_seqlens, num_items)

    ref_items_q = [all_items_q[i] for i in ref_item_index]
    ref_items_k = [all_items_k[i] for i in ref_item_index]
    ref_items_v = [all_items_v[i] for i in ref_item_index]
    target_items_q = [all_items_q[i] for i in target_item_index]

    x_ref = None
    if len(ref_items_q) > 0:
        ref_items_q = torch.cat(ref_items_q, dim=0)
        ref_items_k = torch.cat(ref_items_k, dim=0)
        ref_items_v = torch.cat(ref_items_v, dim=0)

        # 2. ref items self attention by item
        x_ref = self.attn(
            q=ref_items_q,
            k=ref_items_k,
            v=ref_items_v,
            cu_seqlens_q=na.cu_seqlens(item_ref_seqlens),
            cu_seqlens_k=na.cu_seqlens(item_ref_seqlens),
            max_seqlen_q=na.max_seqlen(item_ref_seqlens),
            max_seqlen_k=na.max_seqlen(item_ref_seqlens),
        )

    # 3. target items full attention
    target_items_q = torch.cat(target_items_q, dim=0)
    x_tar = self.attn(
        q=target_items_q,
        k=k,
        v=v,
        cu_seqlens_q=na.cu_seqlens(sample_target_seqlens),
        cu_seqlens_k=na.cu_seqlens(sample_seqlens),
        max_seqlen_q=na.max_seqlen(sample_target_seqlens),
        max_seqlen_k=na.max_seqlen(sample_seqlens),
    )

    # merge ref and target
    if x_ref is not None:
        x_ref_by_sample = list(x_ref.split(sample_ref_seqlens.tolist(), dim=0))
        x_tar_by_sample = list(x_tar.split(sample_target_seqlens.tolist(), dim=0))

        x = []
        for ref_seq, tar_seq in zip(x_ref_by_sample, x_tar_by_sample):
            x.append(torch.cat([ref_seq, tar_seq], dim=0))
        x = torch.cat(x, dim=0)
    else:
        x = x_tar

    x = rearrange(x, "l h d -> l (h d)")
    x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside

    x = self.o(x)
    return x