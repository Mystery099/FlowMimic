# Sense Text Cross Attention Map Loss

Core code of the **Sense Text Cross Attention Map Loss** (paper §3.4,
"Sense Losses"). Only the three code paths that implement this loss
are kept; everything else is omitted.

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
lookup call site (`sense_text_token_range_lookup`, where
`find_specific_word` is called to locate the referring expression and
promote the first three valid RES samples to task id 19) → the DiT forward
and target-map assembly (`dit_forward_sense_text_cross_attn_maps`) → the
model-side capture (`EditDiTBlock` / `EditNaWanModelForward`) → the
per-step loss.

## File

[`sense_text_cross_attn_map_loss.py`](sense_text_cross_attn_map_loss.py) contains:

- `T5EncoderModel.find_specific_word` — locates the token
  range of the referring word in the caption.
- `sense_text_cross_attn_map_capture` — the
  `layer_num in attn_mask_layer_lst and 19 in sample_task_ids` branch of the
  cross-attention forward. Captures the first-frame attention map over the
  referring-token range for sense-task samples (task id `19`).
- `EditDiTBlock.edit_block_forward` — the
  DiT block pass that threads `gt_sense_text_token_start_idx/end_idx` into
  the cross-attention and returns the captured map.
- `EditNaWanModelForward.forward_block_loop` — every layer is placed in
  `attn_mask_layer_lst`, per-layer maps are expanded along the channel dim,
  averaged across layers, and unflattened to per-item `[t, h, w, c]` lists.
- `sense_text_cross_attn_map_loss_step` — computes the per-sample
  outside-minus-inside objective (with
  the ×2 bilinear upsample of the half-resolution map) and averages over the
  sense-positive samples of the batch.
- `dit_forward_sense_text_cross_attn_maps` — the training-step call of the
  DiT that
  receives the per-item maps and keeps only the target item's map per sample.

## Pipeline

1. **Token range** — `find_specific_word` matches the referring word inside
   the caption token sequence.
2. **Map capture** — on the selected layers and sense-task samples, the
   cross-attention forward records the reference first-frame × target text
   scores, averaged over heads and referring tokens.
3. **Loss** — the training step upsamples the target first-frame map to the
   mask resolution, forms `mean(A*(1-M)) - mean(A*M)` per sample, averages
   the sense-positive samples, and adds the result to the training objective
   with `loss_sense_text_cross_attn_map_weight`.
