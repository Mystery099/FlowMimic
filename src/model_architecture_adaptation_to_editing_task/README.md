# Model Architecture Adaptation to Editing Task

Core code of the three model-side methods of paper §3.5 (**Model
Architecture Adaptation to Editing Task**), one file per method. The
Reference Position Select Task data pipeline lives in
[`src/data_paradigm/datasets/reference_position_select.py`](../data_paradigm/datasets/reference_position_select.py).

These contents are refactored for now:

1. **Reference-inject Self-attention Mask** — each reference element's
   visual tokens are constrained to attend exclusively to tokens of that
   same element, while the target element's visual tokens attend to the
   complete set of visual tokens in the sample.
2. **Separate 3D RoPE with Frame Correspondence** — every packed element
   rotates its own tokens against its own 3D RoPE coordinate table, all
   starting from temporal and spatial offset 0.
3. **Element Identity Encoding (abs-PE)** — each element gets a learned
   identity embedding, gathered per element, expanded over its tokens and
   added to the packed queries/keys before RoPE.

More methods to be organized and refactored.

## Files

[`reference_inject_self_attention_mask.py`](reference_inject_self_attention_mask.py) — Reference-inject Self-attention Mask

- `get_target_ref_item_len` — splits per-element sequence lengths into the
  concatenated reference-element lengths, the per-sample reference length, the
  per-sample target length, and the flat reference/target element indices.
- `edit_self_attn_forward` — the reference-inject self-attention forward. It
  splits the packed queries/keys/values into reference elements and the target
  element, runs the reference elements through a per-element self-attention
  (`self.attn` with `cu_seqlens(item_ref_seqlens)`), runs the target element
  against the full packed sequence (`k`, `v` over `sample_seqlens`), and
  merges the outputs back in the original order.
- The packed-sequence helpers `cu_seqlens` / `max_seqlen`, and the
  sequence-parallel identity stubs `gather_seq_scatter_heads` /
  `remove_seqeunce_parallel_padding` / `gather_heads_scatter_seq`.

[`separate_3d_rope_frame_correspondence.py`](separate_3d_rope_frame_correspondence.py) — Separate 3D RoPE with Frame Correspondence

- `get_freqs` — looks up one element's 3D frequency table (temporal + spatial
  frequencies) with optional coordinate offsets.
- `get_sample_freqs_separate_3d_rope` — assembles the packed frequency table
  with independent per-element RoPE: every element uses temporal offset 0 and
  spatial offsets 0, so each element rotates against its own coordinates.
- `edit_na_separate_3d_rope` — applies the per-element frequency table to the
  packed queries/keys as a vectorized complex rotation (`torch.view_as_complex`
  / `torch.view_as_real`), then projects back to real.

[`element_identity_encoding_abs_pe.py`](element_identity_encoding_abs_pe.py) — Element Identity Encoding (abs-PE)

- `make_item_abs_pe` — builds the element identity embedding table. With
  `item_abs_pe_once=True` it embeds at the full model width `dim` and is
  injected once before the blocks; otherwise it lives in the per-head space
  `dim // num_heads` and is added per block before RoPE.
- `gather_item_abs_pe` — gathers the per-element identity embeddings for the
  batch: reference elements take identity ids `1..n-1`, the target element
  takes id 0 (or a zero vector with `only_ref_item_abs_pe`), then each
  element's identity is repeated over its packed tokens
  (`repeat_interleave(item_seqlens)`).
- `inject_item_abs_pe_single_use` — the single-use injection before the DiT
  blocks (`x + batch_item_abs_pe`).

The code are extracted from the edited Wan2.1 modules under
`utils/dependencies/Wan2_1/wan/modules/`: the Separate 3D RoPE from
`rope_func.py` (`edit_na_separate_3d_rope` and its dependencies); the
reference-inject mask from `attn_func.py` (`edit_self_attn_forward`); the
element identity encoding from `na_model_edit.py` (`item_abs_pe` construction
and single-use injection) and `attn_func.py` (the per-block Q/K addition).