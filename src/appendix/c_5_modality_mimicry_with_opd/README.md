# Modality Mimicry with On-policy Distillation

Core code of **Modality Mimicry with On-policy Distillation** (paper §C.5): the
frozen-teacher modality mimicry. A frozen copy of the pretrained DiT serves as
the teacher. At the same flow state (identical noise, timestep, caption and
latent configuration) the teacher's prediction is converted to the estimated
clean latent z_0, and the student is aligned to it: the T2I branch against
the teacher's video first-frame z_0 (the latent guide loss), with an optional
teacher-vs-student video z_0 MSE preserving T2V quality.

## Files

[`modality_mimicry_with_opd.py`](modality_mimicry_with_opd.py) — the
frozen-teacher modality mimicry, ordered along the repository commit
history

- `frozen_teacher_create` — commit `0712d5a`: the deep-copied frozen teacher
  (`deepcopy` under `torch.no_grad()`).
- `frozen_teacher_fsdp_freeze` — commit `0712d5a`: FSDP-wrap and freeze the
  teacher (`requires_grad_(False)`, `eval()`).
- `elementwise_mse` — commit `0712d5a` (from `projects/unicorn/helper.py`):
  elementwise MSE between teacher and student tensors.
- `frozen_teacher_guide_forward` — commit `0712d5a`: the teacher forward at
  the same flow state (cloned text embeddings, `torch.no_grad()`), prediction
  → z_0 via `convert_from_pred`.
- `latent_guide_losses_0712d5a` — commit `0712d5a` "latent loss with
  dit_frozen": the two guide losses — `mimic_latent_loss_guide` (teacher
  video first-frame z_0 vs image z_0) and `video_latent_loss_guide`
  (teacher vs student video z_0), summed unconditionally.
- `latent_guide_losses_b61454b` — commit `b61454b` "image latent guide
  loss": still the single `use_dit_guide` flag; the guide loss gains the
  `video_latent_loss_guide_weight` gate (default 0.0).
- `latent_guide_losses_d8adee8` — commit `d8adee8` "first frame of dits as
  gui": the `use_dit_guide_for_first_image` /
  `use_dit_guide_for_first_frame` flags select the student branch (image
  z_0 or student video first-frame z_0), and the guide loss is mixed with
  the direct MSE, `(1 - w_guide) * mimic_latent_loss + w_guide *
  mimic_latent_loss_guide_all`, with `mimic_latent_loss_guide_weight`
  (default 0.36).

The April-2025 pretrained T2IV model was based on a different
DiT architecture, and its DiT inputs differed from Wan2.1's; for
consistency, the DiT inputs and output handling in
`frozen_teacher_guide_forward` follow the unified convention of
`dit_model_forward_pred_to_z0` (`x` / `t` / `sample_seqlens` /
`num_items` / `sample_task_ids` / `context`).

The z_0 pipeline (`dit_model_forward_pred_to_z0`, `convert_from_pred`,
`schedule_forward`, `expand_dims`) is imported from
[`src/modality_mimicry/modality_mimic_generation_loss.py`](../../modality_mimicry/modality_mimic_generation_loss.py).

The code follows the repository commit history in order:

- `0712d5a` "chore: latent loss with dit_frozen" (2025-04-21)
- `56b4572` "fix: latent loss with dit_frozen" (2025-04-21)
- `b61454b` "chore: image latent guide loss" (2025-04-22)
- `d8adee8` "chore: first frame of dits as gui" (2025-04-23)

Extracted from `projects/video_diffusion/train.py` (frozen-teacher
creation), `projects/unicorn/train.py` (guide losses) and
`projects/unicorn/helper.py` (`elementwise_mse`).

## Objective sketch

```text
L_opsd                  = MSE(student_z0_video_first_frame, student_z0_image)
L_opd_image             = MSE(stopgrad(teacher_z0_video_first_frame), student_z0_image)
L_opd_video_first_frame = MSE(stopgrad(teacher_z0_video_first_frame), student_z0_video_first_frame)
L_opd_video             = elementwise_mse(teacher_z0_video, student_z0_video)
```

where `L_opsd` is the pre-existing first-frame MSE without frozen teacher model.