# Editing Contour Loss

Core code of the **Editing Contour Loss** (appendix).
The editing-region mask itself supervises the flow matching loss, so the
model's modifications are confined to the editing contour. For object
addition/removal/replacement samples (task id 3), the estimated and
ground-truth clean latents and noises are masked before the velocity residual
is formed. In the release paper this loss is implementation-only (it is
documented here in the appendix).

Trainer-side only — no Wan2_1 submodule change belongs to this loss. The
code is extracted from the main-repository commit `9cd3622` (2026-01-04);
the config weight is `loss_edit_contour_weight` (default 1.0) and the
training objective line was

```text
total_loss = mimic_latent_edit_loss
    + attn_mask_outside_loss_weight * attn_mask_outside_loss
    + loss_edit_contour_weight * loss_edit_contour
    + loss_sense_contour_weight * loss_sense_contour.mean()
    + loss_non_sense_contour_weight * loss_non_sense_contour.mean()
```

## Files

[`editing_contour_loss.py`](editing_contour_loss.py) — Editing Contour Loss

- `editing_contour_loss` — the necessary parts of `edit_training_step` of
  commit `9cd3622`, kept verbatim: the DiT call (with the unflatten /
  rearrange preamble, the target-position extraction and the
  `convert_from_pred` conversion) and the whole `loss_edit_contour` block.
  Only samples whose task id is 3 (object addition/removal/replacement)
  contribute: their estimated clean latent z_0, estimated noise z_T,
  ground-truth clean latent and ground-truth noise are each multiplied by
  the editing-region mask `M` (`latents_pred * gt_edit_mask`, ...); other
  samples are zeroed. The masked tensors are passed through
  `convert_to_pred_fn` to form the velocity residual, then `F.mse_loss`
  (per-sample `.mean()` via `unflatten` → `torch.stack([x.mean() ...])`),
  and the per-sample losses are averaged (`loss_edit_contour.mean()`).
  The rest of the training step is omitted and the parameters are reduced
  accordingly.
- `edit_contour_mask_lookup` — the training-step call site (commit
  `9cd3622`): walks the batch, moving each task-3 sample's `ori_mask` to
  the training device into the per-sample mask list `gt_edit_mask_lst`.

The companion dataset classes live in
[`src/data_paradigm/datasets/edit_contour.py`](../../data_paradigm/datasets/edit_contour.py)
(`EditImageShotsDataset_edit_contour` / `EditImageShotsDatasetNf_edit_contour`).
The code is extracted from `projects/wan2_1/train_wan_uive.py`: the
`loss_edit_contour` block, plus the mask collection of the training-step
sample loop (`prepare_edit_shots_input`).

## Objective sketch

```text
L_FM,EC = E[ ||(z_hat_T o M - z_hat_0 o M) - (z_T o M - z_0 o M)||_2^2 ]
```
