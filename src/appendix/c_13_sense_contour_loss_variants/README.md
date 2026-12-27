# Sense Contour Loss Variants

Core code of the **Sense Contour Loss Variants** (paper §C.13). The variants
of the editing-region-aware sense contour loss of Sec. 3.4:
with the latent editing region mask M and its complement 1 − M, the flow
matching loss is computed inside the mask and outside the mask separately
and summed with different weights, with the inside and outside
weights set to w_in = 2.0 and w_out = 1.0; a lighter configuration with
both weights set to 0.1 was also experimented with. In the code the mask M
is the ground-truth first frame sense contour mask of the task 9 samples
(the RES / RVOS samples of Sec. 3.4, whose mask is the sample's
`ori_mask`); the masked estimated clean latents / noises and the masked
ground-truth clean latents / noises are converted back to the velocity
prediction and compared with an MSE per sample.

Both forms are trainer-side only — no Wan2_1 submodule change belongs to
this loss. The code is extracted from the main-repository commits
`9cd3622` (2026-01-04, the main weighted form) and `38f98c8`
(2026-01-07, the lighter configuration).

| main-repo commit | change |
| --- | --- |
| `9cd3622` (2026-01-04) | the main weighted form: `loss_sense_contour_weight` (default 2.0) + `loss_non_sense_contour_weight` (default 1.0); for the non-task-9 samples the inside terms are zeroed while the outside terms keep the full latents / noises clone |
| `38f98c8` (2026-01-07) | the lighter configuration: `loss_sense_contour_weight` (default 0.1) + `loss_sense_contour_outside_weight` (default 0.1); for the non-task-9 samples both terms are zeroed, and each loss is averaged over the task 9 samples only before the total-loss line |

## Files

[`sense_contour_loss_variants.py`](sense_contour_loss_variants.py) — Sense
Contour Loss Variants, ordered along the training pipeline

- `sense_contour_mask_lookup` — the training-step ground-truth mask
  collection (commit `9cd3622`, unchanged at `38f98c8`): for the task 9
  samples the ground-truth first frame sense contour mask is taken from
  `sample["ori_mask"]` into the per-batch `gt_sense_contour_mask_lst`
  list.
- `sense_contour_loss_weighted_9cd3622` — the necessary parts of
  `edit_training_step` of commit `9cd3622`, kept verbatim: the DiT call
  (with the unflatten / rearrange preamble, the target-position extraction
  and the `convert_from_pred` conversion) and the whole task 9 branch of
  the `loss_sense_contour` block. In the block the estimated /
  ground-truth clean latents and noises are unflattened per sample,
  multiplied by M (inside) and 1 − M (outside), flattened, converted to
  the velocity prediction and compared with `F.mse_loss`
  (reduction="none") per sample; the per-sample mean is applied at the
  total-loss line (`loss_sense_contour.mean()` /
  `loss_non_sense_contour.mean()`); returns the two losses and the
  weighted sum `loss`. The rest of the training step is omitted and the
  parameters are reduced accordingly.
- `sense_contour_loss_lighter_38f98c8` — the necessary parts of
  `edit_training_step` of commit `38f98c8`, kept verbatim: the DiT /
  target-position / conversion section (identical to the `9cd3622` version
  above) and the whole task 9 branch of the `loss_sense_contour` block:
  the same inside / outside construction with the outside terms renamed
  `sense_contour_outside`, both terms zeroed for the non-task-9 samples,
  and each per-sample MSE loss filtered to the task 9 samples and
  mean-reduced here; returns `loss_sense_contour` and
  `loss_sense_contour_outside`. The rest of the training step is omitted
  and the parameters are reduced accordingly.

The training objective lines were

```text
# 9cd3622
total_loss = mimic_latent_edit_loss
    + attn_mask_outside_loss_weight * attn_mask_outside_loss
    + loss_edit_contour_weight * loss_edit_contour
    + loss_sense_contour_weight * loss_sense_contour.mean()
    + loss_non_sense_contour_weight * loss_non_sense_contour.mean()

# 38f98c8
total_loss = loss.mean() + mimic_latent_edit_loss
    + attn_mask_outside_loss_weight * attn_mask_outside_loss
    + loss_edit_contour_weight * loss_edit_contour
    + loss_sense_contour_weight * loss_sense_contour
    + loss_sense_contour_outside_weight * loss_sense_contour_outside
```

## Objective sketch

```text
L_FM,SC-w = w_in  ||(v_hat_v2v,tar,t - v_v2v,tar,t) * M||_2^2
          + w_out ||(v_hat_v2v,tar,t - v_v2v,tar,t) * (1 - M)||_2^2
```
