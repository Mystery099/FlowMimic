"""Separate 3D RoPE with Frame Correspondence (paper §3.5) core code.

Each packed element of an editing sample rotates its own tokens against its own
3D RoPE coordinate table (``separate_3d_rope``): every element's frequency table
starts from temporal offset 0 and spatial offsets 0 — references and the
target each get independent coordinates, which is the frame-correspondence
convention used by the editing model. The per-element frequency tables are
looked up with ``get_freqs``, assembled across elements with
``get_sample_freqs_separate_3d_rope``, and applied to the packed queries/keys
as a vectorized complex rotation in ``edit_na_separate_3d_rope``.

Extracted from
``utils/dependencies/Wan2_1/wan/modules/rope_func.py``.
"""

from functools import lru_cache

import torch


@lru_cache(maxsize=128)
def get_freqs(f, h, w, freqs_cache, f_offset=0, h_offset=0, w_offset=0):
    """Look up one element's 3D frequency table with optional coordinate offsets."""
    item_freqs = torch.cat([
        freqs_cache[0][f_offset: f_offset + f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs_cache[1][h_offset: h_offset + h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs_cache[2][w_offset: w_offset + w].view(1, 1, w, -1).expand(f, h, w, -1)
    ], dim=-1).reshape(f * h * w, 1, -1)
    return item_freqs


def get_sample_freqs_separate_3d_rope(sample_seqlens, num_items, grid_sizes, c, freqs_cache):
    """Assemble the packed frequency table with independent per-element RoPE.

    Every element uses temporal offset 0 and spatial offsets 0: each element
    rotates against its own 3D coordinates (all starting from 0).
    """
    # Independent per-element RoPE: every element starts from coordinate 0
    freqs = freqs_cache.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    start_ = 0
    item_offset = 0

    sample_freqs = []
    for seqlen, num_item in zip(sample_seqlens.tolist(), num_items.tolist()):
        end_ = start_ + seqlen

        freqs_i = []
        item_grid_sizes = grid_sizes[item_offset: item_offset + num_item].tolist()
        f_offset = 0
        for item_i in range(num_item):
            item_shape = item_grid_sizes[item_i]
            f, h, w = item_shape

            item_freqs = get_freqs(f, h, w, freqs, f_offset=0)  # [f*h*w, 1, c]
            freqs_i.append(item_freqs)
            f_offset += f

        sample_freqs.append(torch.cat(freqs_i, dim=0))

        start_ = end_
        item_offset += num_item

    return torch.cat(sample_freqs, dim=0)  # [total_seq_len, 1, c]


def edit_na_separate_3d_rope(x, sample_seqlens, grid_sizes, num_items, freqs, cache=None):
    """Apply the per-element separate 3D RoPE to packed tokens (paper §3.5).

    ``x`` has shape [total_lens, num_heads, head_dim]; the head dimension is
    viewed as complex pairs and multiplied by the per-element frequency table
    from ``get_sample_freqs_separate_3d_rope``, then projected back to real.
    """
    n, c = x.size(1), x.size(2) // 2

    if cache is not None:
        sample_freqs = cache("sample_freqs", get_sample_freqs_separate_3d_rope, sample_seqlens, num_items, grid_sizes, c, freqs)
    else:
        sample_freqs = get_sample_freqs_separate_3d_rope(sample_seqlens, num_items, grid_sizes, c, freqs)

    x_rope = torch.view_as_complex(x.to(torch.float32).reshape(x.size(0), n, -1, 2))
    x_rope = torch.view_as_real(x_rope * sample_freqs).flatten(-2)

    return x_rope.type_as(x)
