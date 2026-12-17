"""Reference-inject Self-attention Mask (paper §3.5) core code.

Each editing sample packs reference elements followed by one target element. In
self-attention the references may only attend within themselves (each
reference element attends to its own tokens), while the target element attends to
all tokens of its sample. This is implemented by splitting the packed
queries/keys/values into reference elements and the target element, running two
variable-length attention passes, and merging the outputs back in the
original order.

Extracted from the edited Wan2.1 modules (``utils/dependencies/Wan2_1/wan/modules/attn_func.py``,
``edit_self_attn_forward``), with the sequence-parallel helpers
replaced by the public identity stubs used across this repository.
"""

import torch
from einops import rearrange


# --------------------------
# Sequence-parallel helpers
# --------------------------

def gather_seq_scatter_heads(x, seq_dim=0, head_dim=1):
    return x


def remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=0):
    size = int(unpad_dim_size)
    return x.narrow(dim, 0, min(size, x.shape[dim])) if size else x


def gather_heads_scatter_seq(x, seq_dim=0, head_dim=1):
    return x


# ---------------------------------------------------------------------------
# Packed-sequence helpers (from the packed ``na`` utilities)
# ---------------------------------------------------------------------------

def cu_seqlens(seqlens):
    return torch.cat([torch.zeros(1, dtype=seqlens.dtype, device=seqlens.device), seqlens.cumsum(dim=0)])


def max_seqlen(seqlens):
    return int(seqlens.max().item())


# ---------------------------------------------------------------------------
# Reference / target token partition
# ---------------------------------------------------------------------------

def get_target_ref_item_len(item_seqlens, num_items):
    """Split per-element sequence lengths into reference elements and target elements.

    Returns:
        item_ref_seqlens: concatenated reference-element lengths
        sample_ref_seqlens: per-sample reference length
        sample_target_seqlens: per-sample target length
        ref_item_index / target_item_index: flat element indices
    """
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

    item_ref_seqlens = torch.cat(item_ref_seqlens, dim=0)
    sample_target_seqlens = torch.tensor(sample_target_seqlens, device=device)
    sample_ref_seqlens = torch.tensor(sample_ref_seqlens, device=device)
    return item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index


# ---------------------------------------------------------------------------
# Reference-inject self-attention forward
# ---------------------------------------------------------------------------

def edit_self_attn_forward(
    self,
    x,
    sample_seqlens,
    grid_sizes,
    num_items,
    freqs,
    item_seqlens,
    item_abs_pe_once=False,
    rope_fn=None,
    **kwargs,
):
    """Reference-inject self-attention (paper §3.5).

    Each reference element's visual tokens are constrained to attend
    exclusively to tokens of that same element, and the visual tokens
    of the target element are constrained to attend to the complete
    set of visual tokens in the sample.
    """
    cache = kwargs.get("cache", None)

    x = x.to(dtype=torch.bfloat16)
    q = self.norm_q(self.q(x))  # [total_lens, C]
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

    if not item_abs_pe_once:
        abs_pos_emb = kwargs["item_abs_pos_emb"].unsqueeze(1)
        q += abs_pos_emb
        k += abs_pos_emb
    q = rope_fn(q, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope3d_by_item"))
    k = rope_fn(k, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope3d_by_item"))
   

    # 1. split ref and target
    all_items_q = list(q.split(item_seqlens.tolist(), dim=0))
    all_items_k = list(k.split(item_seqlens.tolist(), dim=0))
    all_items_v = list(v.split(item_seqlens.tolist(), dim=0))

    item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index = (
        get_target_ref_item_len(item_seqlens, num_items)
    )

    ref_items_q = [all_items_q[i] for i in ref_item_index]
    ref_items_k = [all_items_k[i] for i in ref_item_index]
    ref_items_v = [all_items_v[i] for i in ref_item_index]
    target_items_q = [all_items_q[i] for i in target_item_index]

    x_ref = None
    if len(ref_items_q) > 0:
        ref_items_q = torch.cat(ref_items_q, dim=0)
        ref_items_k = torch.cat(ref_items_k, dim=0)
        ref_items_v = torch.cat(ref_items_v, dim=0)

        # 2. ref elements self attention by element
        x_ref = self.attn(
            q=ref_items_q,
            k=ref_items_k,
            v=ref_items_v,
            cu_seqlens_q=cu_seqlens(item_ref_seqlens),
            cu_seqlens_k=cu_seqlens(item_ref_seqlens),
            max_seqlen_q=max_seqlen(item_ref_seqlens),
            max_seqlen_k=max_seqlen(item_ref_seqlens),
        )

    # 3. target elements full attention
    target_items_q = torch.cat(target_items_q, dim=0)
    x_tar = self.attn(
        q=target_items_q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens(sample_target_seqlens),
        cu_seqlens_k=cu_seqlens(sample_seqlens),
        max_seqlen_q=max_seqlen(sample_target_seqlens),
        max_seqlen_k=max_seqlen(sample_seqlens),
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