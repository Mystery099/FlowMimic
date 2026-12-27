# Spatial-temporal Decoupled Self-attention Loss

Core code of the **Spatial-temporal Decoupled Self-attention Loss** (paper
§C.6). An attention-level auxiliary loss for the editing training step that
explicitly decouples the spatial and temporal attention flows within the
self-attention score map of a V2V sample (introduced in
January 2026). It is computed at the same training step and under the same
sample configurations as the modality mimic editing loss, and is applied to
editing samples outside the referring expression segmentation task
(`sample["task_id"] != 9`).

At each editing training step a single DiT block is sampled uniformly at
random from the blocks ℓ ∈ {2, …, N_b}; the queries are the first frame
visual tokens of the target element, and the keys/values are the visual
tokens of the entire V2V sample. The score map's key positions are
partitioned into K_1st — the first frame positions of every element in the
sample, which carry the spatially corresponding editing information across
elements — and K_sub — the remaining positions of the subsequent frames,
which carry the temporal dynamics. The loss is the difference of the two
average attention scores, which encourages the first frame of the target
element to attend comparatively more to the first frames of the sample than
to the subsequent frames. Within a batch, the loss is averaged over the
samples whose contribution is non-zero, with the config weight
`self_attn_score_average_loss_weight` (default 1.0).

The per-sample `s_sub − s_1st` is computed inside the DiT (Wan2_1
submodule), which returns `self_attn_score_average_loss_lst` instead of the
raw score map. The code is extracted from the main-repository commit
`6bda19b` (2026-01-16) paired with the Wan2_1 submodule commit
`b2c886b` (2026-01-15), which precedes it and introduces the
per-sample decoupling computation.

| main-repo commit | submodule commit | change |
| --- | --- | --- |
| `6bda19b` (2026-01-16) | `b2c886b` (2026-01-15) | the DiT returns the per-sample `self_attn_score_average_loss_lst` (K_1st / K_sub partitioning, `s_sub − s_1st`) and the training step aggregates it into `self_attn_score_average_loss` |

## Files

[`spatial_temporal_decoupled_self_attention_loss.py`](spatial_temporal_decoupled_self_attention_loss.py) — Spatial-temporal Decoupled Self-attention Loss, ordered along the training pipeline

- `prepare_decoupled_self_attn_loss_sample_6bda19b` — the training-step
  sample construction (commit `6bda19b`, paired with Wan2_1 `b2c886b`): for
  `task_id != 9` samples the `task_id` is set to 10, all sample latents are
  truncated to `attn_max_frame_num` (default 6) frames under
  `use_self_attn_weight_loss`, and the second batch position is rebuilt from
  the VAE-encoded first frames (with `sample_replace["task_id"] = 1`).
- `spatial_temporal_decoupled_self_attn_loss_6bda19b` — the necessary parts
  of `edit_training_step` of commit `6bda19b` (paired with Wan2_1
  `b2c886b`), kept verbatim: the DiT call returning
  `self_attn_score_average_loss_lst` alongside `pred` (the per-sample
  `s_sub − s_1st` values) and the per-batch aggregation
  `sum(self_attn_score_average_loss_lst) / n_pos` over the samples whose
  contribution is non-zero. The rest of the training step is omitted
  and the parameters are reduced accordingly.
- `edit_self_attn_forward_b2c886b` — the whole Wan2_1
  `edit_self_attn_forward` function (commit `b2c886b`, adopted by
  main `6bda19b`), kept verbatim: after the RoPE application, for task 9/10
  samples the score map is computed with `scaled_dot_product_attention`
  against a `value_ones` tensor, its key positions are partitioned per
  element into the first frame positions and the subsequent frame positions,
  and the per-sample loss is `s_sub − s_1st`; the function returns
  `x, self_attn_score_average_loss_lst`. The ref/target item length helper
  `get_target_ref_item_len` is imported from the vendored
  `core_files_for_training.utils.dependencies.Wan2_1.wan.modules.attn_func`.
- `edit_block_forward_b2c886b` — the block forward plumbing (same commit):
  the self-attention module returns `(y, self_attn_score_average_loss_lst)`.
- `edit_model_forward_collect_self_attn_score_average_loss_b2c886b` — the
  model-forward sampling and collection (same commit): a single block
  sampled uniformly at random per forward (`random.randint(1, n_layer - 1)`),
  the last non-empty per-block list returned as the model output.

The training objective line was

```text
total_loss = loss.mean() + mimic_latent_edit_loss
    + attn_mask_outside_loss_weight * attn_mask_outside_loss
    + loss_edit_contour_weight * loss_edit_contour
    + loss_sense_contour_weight * loss_sense_contour
    + self_attn_score_average_loss_weight * self_attn_score_average_loss
```

## Objective sketch

```text
L_editing,decoupling = s_sub - s_1st
```
