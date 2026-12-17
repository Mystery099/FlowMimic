"""Element Identity Encoding (paper §3.5) core code.

Each element (reference image/video or the target) of an editing sample gets a
learned identity embedding. The per-element embeddings are gathered by the
element index, expanded over the element's tokens, and added to the packed
queries/keys inside the reference-inject self-attention (before RoPE), so the
model can tell which element a token belongs to.

Extracted from the edited Wan2.1 modules (``utils/dependencies/Wan2_1/wan/modules/na_model_edit.py``,
``item_abs_pe`` construction and ``single-use`` injection) and
``Wan2_1/wan/modules/attn_func.py`` (the per-block Q/K addition).
"""

import torch
import torch.nn as nn


def make_item_abs_pe(
    dim,
    num_heads,
    use_abs_item_pe=True,
    item_abs_pe_once=False,
    only_ref_item_abs_pe=False,
    max_elements=32,
):
    """Build the element identity embedding table (paper §3.5).

    ``item_abs_pe_once=True`` embeds at the full model width ``dim`` and is
    injected once before the blocks; otherwise the embedding lives in the
    per-head space ``dim // num_heads`` and is added per block before RoPE.
    ``only_ref_item_abs_pe`` adds identity embeddings to reference elements
    only (the target element gets a zero vector). The table is
    zero-initialized (as in the source's ``init_weights_derived``), so the
    identity embeddings start as additive zeros. Returns
    ``(embedding, item_abs_pe_once, only_ref_item_abs_pe)``; the embedding
    is ``None`` when ``use_abs_item_pe`` is false.
    """
    if not use_abs_item_pe:
        return None, item_abs_pe_once, only_ref_item_abs_pe
    if item_abs_pe_once:
        item_abs_pe = nn.Embedding(max_elements, dim)
    else:
        item_abs_pe = nn.Embedding(max_elements, dim // num_heads)
    nn.init.constant_(item_abs_pe.weight, 0)
    return item_abs_pe, item_abs_pe_once, only_ref_item_abs_pe


def gather_item_abs_pe(item_abs_pe, num_items, dim, num_heads, item_seqlens, only_ref_item_abs_pe, device):
    """Gather per-item identity embeddings for the batch (paper §3.5).

    Reference elements take identity ids ``1..n-1`` (``0..n-2`` in
    ``only_ref_item_abs_pe`` mode, matching the source); the target element
    takes id 0 (a learned embedding row, also when it is the only element)
    or a zero vector entirely with ``only_ref_item_abs_pe``. The gathered
    embeddings are expanded over each element's tokens with ``item_seqlens``
    and returned as ``[total_seqlens, dim]``.
    """
    batch_item_abs_pe = []
    if only_ref_item_abs_pe:
        for num_item in num_items:
            item_abs_pos_emb = torch.zeros((1, dim // num_heads), device=device)
            if num_item > 1:
                ref_item_abs_pos_emb = item_abs_pe(torch.arange(num_item - 1, device=device))
                item_abs_pos_emb = torch.cat([ref_item_abs_pos_emb, item_abs_pos_emb], dim=0)

            batch_item_abs_pe.append(item_abs_pos_emb)
    else:
        for num_item in num_items:
            item_abs_pos_emb = item_abs_pe(torch.arange(0, 1, device=device))
            if num_item > 1:
                ref_item_abs_pos_emb = item_abs_pe(torch.arange(1, num_item, device=device))
                item_abs_pos_emb = torch.cat([ref_item_abs_pos_emb, item_abs_pos_emb], dim=0)

            batch_item_abs_pe.append(item_abs_pos_emb)

    batch_item_abs_pe = torch.cat(batch_item_abs_pe, dim=0)
    batch_item_abs_pe = batch_item_abs_pe.repeat_interleave(item_seqlens, dim=0)  # [total_seqlens, head_dim]
    return batch_item_abs_pe


def inject_item_abs_pe_single_use(x, batch_item_abs_pe):
    """Single-use injection: add the identity once, before the DiT blocks."""
    return x + batch_item_abs_pe
