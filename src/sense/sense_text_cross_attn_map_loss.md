# Sense Text Cross Attention Map Loss

Core code of the **Sense Text Cross Attention Map Loss** (paper §3.4,
"Sense Losses"). Only the code paths that implement this loss are
kept, from the token-range lookup through the map capture to the
per-step loss; everything else is omitted.

## Objective

For a referring-expression segmentation (RES) editing sample, let `A` be the
target element's first-frame text cross-attention map — the reference
first-frame visual tokens serve as queries, the target text tokens as keys,
and the scores are averaged over attention heads and over the
referring-expression token range. Let `M` be the ground-truth editing-region
mask. The loss is the outside-minus-inside objective:

```text
L = mean(A * (1 - M)) - mean(A * M)
```

Attention inside the editing region is rewarded and attention outside it is
penalized, so the model learns to localize the region referenced by the
editing instruction.

## Pipeline thread

The full thread is visible in the file, top to bottom: the token-range
matcher (`T5EncoderModel.find_specific_word`) → the map capture inside
the full cross-attention forward (`NaWanT2VCrossAttention.forward`) →
the per-step loss (`sense_text_cross_attn_map_loss_step`, whose necessary
parts of `edit_training_step` include the DiT call and keep only the
target element's map per sample) → the
model-side plumbing (`EditDiTBlock` / `EditNaWanModelForward`) → the collate-loop
call site (`sense_text_token_range_lookup`, where `find_specific_word`
is called to locate the referring expression and promote the first
three valid RES samples to task id 19).

## File

[`sense_text_cross_attn_map_loss.py`](sense_text_cross_attn_map_loss.py) contains:

- `flatten` / `unflatten` / `cu_seqlens` / `max_seqlen` — the
  nested-attention utilities verbatim from `models/dit/na.py`
  (`flatten` / `unflatten`) and `models/dit/na.py`
  (`cu_seqlens` / `max_seqlen`, their only definition in the repository;
  the `na` module of the cross-attention forward); the
  sequence-parallel helpers `gather_seq_scatter_heads` /
  `remove_seqeunce_parallel_padding` / `gather_heads_scatter_seq` are the
  `common/distributed/ops.py` forms (identity pass-throughs without a
  sequence-parallel group).
- `T5EncoderModel.find_specific_word` — locates the token
  range of the referring word in the caption.
- `NaWanT2VCrossAttention.forward` — the full Wan2.1 cross-attention
  forward (q/k/v projections, sequence-parallel gather and padding
  removal, `FlashAttentionVarlen`, output projection) with the
  `layer_num in attn_mask_layer_lst and 19 in sample_task_ids` branch:
  the reference first-frame × target text scores are recomputed with
  `scaled_dot_product_attention`, averaged over heads and the
  referring-token range, and returned as the per-layer map.
- `sense_text_cross_attn_map_loss_step` — the necessary parts of
  `edit_training_step` kept verbatim (the unflatten / rearrange preamble,
  the DiT call returning `pred, sense_text_cross_attn_map_lst`, the `pred`
  flattening and the per-sample target-map extraction, which keeps only
  the target element's map per sample), followed by the per-sample
  outside-minus-inside objective for the sense-task samples (task id
  `9` / `19`; the `19` branch uses the captured map, with
  the ×2 bilinear upsample of the half-resolution map) and the averaging
  over the sense-positive samples of the batch.
- `EditDiTBlock.edit_block_forward` — the
  DiT block pass that threads `gt_sense_text_token_start_idx/end_idx` into
  the cross-attention and returns the captured map.
- `EditNaWanModelForward.forward_block_loop` — every layer is placed in
  `attn_mask_layer_lst`, per-layer maps are expanded along the channel dim,
  averaged across layers, and unflattened to per-element `[t, h, w, c]` lists.
- `sense_text_token_range_lookup` — the collate-loop call site: for each
  task-9 sample, `find_specific_word` locates the referring-expression
  token range in the output caption; the first (at most) three valid hits
  are promoted to task id 19, and the sample's task-9 `ori_mask` is
  collected. (The same call site is `sense_contour_mask_lookup` in
  `sense_contour_loss.py`.)

## Pipeline

1. **Token range** — `sense_text_token_range_lookup` calls
   `find_specific_word`, which matches the referring word inside the
   caption token sequence, and promotes the valid RES samples to
   task id 19.
2. **Map capture** — on the selected layers (`attn_mask_layer_lst`) and
   sense-task samples (task id `19`), `NaWanT2VCrossAttention.forward`
   records the reference first-frame × target text scores, averaged over
   heads and referring tokens; the block loop collects and averages the
   per-layer maps.
3. **Loss** — the training step upsamples the target first-frame map to the
   mask resolution, forms `mean(A*(1-M)) - mean(A*M)` per sample, averages
   the sense-positive samples, and adds the result to the training objective
   with `loss_sense_text_cross_attn_map_weight`.
