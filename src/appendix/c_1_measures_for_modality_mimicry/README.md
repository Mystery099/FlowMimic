# Measures for Modality Mimicry

Core code of the **Modality Mimic Generation MSE** (paper §C.1). The MSE
measure of the modality mimic generation loss: the estimated clean latent z_0
of the T2V first frame is aligned with the estimated clean latent z_0 of the
paired T2I sample through mean squared error, where the T2I sample shares the
video first frame's original latent, noise, timestep, noisy latent and caption
(shared conditioning), optionally rescaled by the inverse-Gaussian timestep
weight (default `False`).

The file mirrors the main-text generation loss
[`src/modality_mimicry/modality_mimic_generation_loss.py`](../../modality_mimicry/modality_mimic_generation_loss.py)
(paper §3.3) — same pipeline, same helpers — with only the measure changed:
softmax KL (optionally JS / Hellinger) there, MSE here. This is
extracted from the repository (`projects/unicorn/train.py`,
commits `866127b` / `e1164e1` "chore: add mimic latent loss", 2025-04-14).

## Files

[`modality_mimic_generation_mse.py`](modality_mimic_generation_mse.py) — Modality Mimic Generation MSE, ordered along the training pipeline

- `modality_mimic_generation_sample_replace` — rebuilds only the first image
  item (index `video_batch_size`): its latent becomes the video first frame
  (`sample["latent"] = video_batch[0]["latent"][:1]`) and its caption becomes
  the video's first-frame caption.
- `diffusion_noise_timestep_noising` — after the timestep transform, the
  first `mimic_latent_kl_num` image timesteps are cloned from
  `timesteps[0]`; after the noising call, the first `mimic_latent_kl_num`
  image noised latents and noises are replaced with the video first frame's,
  so the pairs are queried at the same flow state.
- `modality_mimic_generation_mse` — prediction → z_0 via `convert_from_pred`,
  unflattens into video items followed by image items, and aligns the video
  first-frame z_0 with the first image z_0 through `F.mse_loss` (`reduction
  "none"` then `.mean()`), weighted by
  `config.training.get("mimic_latent_weight", 1.0)`.

The pipeline functions shared verbatim with the §3.3 file
(`dit_model_forward_pred_to_z0`, `convert_from_pred`, `schedule_forward`,
`expand_dims`) are imported from
[`src/modality_mimicry/modality_mimic_generation_loss.py`](../../modality_mimicry/modality_mimic_generation_loss.py);
the packed-sequence `flatten` / `unflatten` helpers come from
`appendix.utils`.

## Objective sketch

```text
L_mimic,gen,mse = || z_hat^1_t2v-f,0 - z_hat^1_t2i,0 ||_2^2
```
