# Editing-region-aware Sense Contour Loss

Core code of the **Editing-region-aware Sense Contour Loss** (paper §3.4,
"Sense Losses") under `src/sense`.

## Objective

For referring-expression-segmentation (RES) editing samples (task ids 9 /
19), the flow-matching velocity residual is computed only inside the
ground-truth editing-region mask `M`:

```text
L_FM,S = mean_sample( || (v_hat - v) * M ||^2 )
```

Both branches — prediction (`z_hat_0`, `z_hat_T`) and ground truth
(`z_0`, `z_T`) — are multiplied by the mask before `schedule.convert_to_pred`
forms the velocity target, and the per-sample losses are averaged over the
sense-positive samples only.

## File

[`sense_contour_loss.py`](sense_contour_loss.py) contains
`editing_region_aware_sense_contour_loss` — the necessary parts of
`edit_training_step` kept verbatim (the unflatten / rearrange preamble,
the DiT call returning `pred, sense_text_cross_attn_map_lst`, the `pred`
flattening, the per-sample target assembly with `convert_from_pred` →
z_0, and the `loss_sense_contour` block: init and weight, mask
application, masked MSE, per-sample averaging over the sense-positive
samples only) — and its collate-loop call site
`sense_contour_mask_lookup` (the task-9 `ori_mask` collection, the
referring-token range lookup with promotion to task id 19, and the
per-sample task-id collection). The interleaved sense-text
cross-attention-map block is omitted here; it lives in
`sense_text_cross_attn_map_loss.py`. The total-objective term is
`loss_sense_contour_weight * loss_sense_contour`.

## Related files under `src/sense`

- [`sense_text_cross_attn_map_loss.py`](sense_text_cross_attn_map_loss.py)
  and [its notes](sense_text_cross_attn_map_loss.md) — the Sense Text Cross
  Attention Map Loss implementation.
