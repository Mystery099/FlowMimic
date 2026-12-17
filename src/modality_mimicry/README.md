# Modality Mimicry Losses

Core code of the **First Frame Modality Mimic Loss** (paper §3.3). The image
modality is treated as
a particular form of the video modality: the T2V branch's estimated
first-frame latent is aligned with the paired T2I branch's estimated latent,
so the two modalities imitate each other's output distributions.

Two objectives are implemented:

1. **Modality Mimic Generation Loss** — the distributional alignment
   between the estimated first-frame video latent and the estimated image
   latent of the paired T2V/T2I samples, where the T2I sample shares the
   video first frame's original latent, noise, timestep, noisy latent and
   caption text embeddings (shared conditioning), with `batchmean`
   reduction.
2. **Modality Mimic Editing Loss** — the same distributional alignment for
   editing, between the estimated first-frame target latent of the V2V
   sample and the estimated target latent of the paired I2I sample, where
   the I2I elements share the first target's original latent, noise,
   timestep, noisy latent and caption text embeddings (shared
   conditioning), with `batchmean` reduction.

## Files

The core code is split into two files, one per objective, each ordered along
the training pipeline:

[`modality_mimic_generation_loss.py`](modality_mimic_generation_loss.py) — Modality Mimic Generation Loss

- `modality_mimic_generation_sample_replace` — the generation branch's
  batch is ordered
  `video_batch + image_batch`; when a T2I sample falls in the mimicry
  positions (config default `mimic_latent_kl_num = 1`) and the loss is due,
  the paired video's latent is trimmed to a random short clip, the T2I
  latent becomes the video first frame
  (`sample["latent"] = video_batch[0]["latent"][:1]`), and both share the
  video's first-frame text embedding `text_emb_first_frame`. The second
  video item branch (motion clip via `lim`) is omitted.
- `diffusion_noise_timestep_noising` — the generation branch's noise
  sampling, timestep sampling
  and transform, with the mimicry image timesteps cloned from the video
  timestep after the transform (`timesteps[num] = timesteps[0].clone()`).
  After the noising call, every mimicry image's noised latent and noise are
  replaced with the video first frame's
  (`latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1]`,
  `noises_unflatten_lst[num] = noises_unflatten_lst[0][:1]`).
- `dit_model_forward_pred_to_z0` — the generation branch's DiT forward
  (bfloat16 autocast),
  output reshape/flatten, and the `convert_from_pred` call whose first
  return value is the estimated z_0 fed to the generation loss.
- `modality_mimic_generation_loss` — prediction → z_0 via
  `convert_from_pred`, then the loss and its weights. Unflattens the
  predictions into
  `video_batch_size` video items followed by the image items, concatenates
  the first `mimic_latent_kl_num` image latents, samples the same number of
  video first frames, and applies the softmax KL (optionally JS /
  Hellinger), returning the losses and their configured weights.

[`modality_mimic_editing_loss.py`](modality_mimic_editing_loss.py) — Modality Mimic Editing Loss

- `modality_mimic_edit_sample_replace` — decides the mimicry step
  (`edit_step_num % mimic_latent_edit_loss_interval == 0`), rebuilds the
  flagged V2V sample into an I2I-style sample (first-frame latents of
  reference and target, `online_caption_ori`, `task_id = 1`) and swaps it
  into the batch position right after the video target.
- `modality_mimic_text_embeddings` — encodes all batch captions together
  and slices them back per
  sample by `num_items`, so the replaced sample uses the shared
  `online_caption_ori` text embeddings.
- `edit_noise_timestep_noising` — the editing branch's target/reference
  noise sampling,
  timestep selection (reference items: zero timestep by default), and the
  noising calls.
- `modality_mimic_edit_pair_prep` — inside the per-item loop, the first
  target item's
  noise/timestep/noised latent is cloned, and the following `kl_num` items
  reuse them; together with the first-frame latents and the shared caption
  text embeddings, this gives the I2I targets the same conditioning as the
  V2V target. `kl_num` defaults to 1 (`mimic_latent_edit_kl_num`).
- `edit_dit_model_forward_pred_to_z0` — the editing
  branch's DiT forward, per-sample target assembly, and the
  `convert_from_pred` call whose first return value is the estimated z_0
  fed to the editing loss.
- `modality_mimic_edit_loss` — prediction → z_0 via `convert_from_pred`,
  then the loss itself. Unflattens the target predictions, takes item 0 as
  the video
  edit target and items `1..kl_num` as the image edit targets, samples
  `kl_num` first frames from the video target, and applies MSE or a softmax
  KL (`log_softmax` image input, `softmax` video target, `batchmean`), plus
  optional JS / Hellinger.
- `modality_mimic_edit_loss_combination` — the weighted sum added to
  `loss.mean()`
  in the total training objective.

Both files also include the called helper implementations:

- `JensenShannonDivergence` / `HellingerDistance` — the `self.jskl_loss` /
  `self.hellinger_loss` helpers used by both losses.
- `schedule_forward` — the called noising function
  `x_t = A(t) x_0 + B(t) x_T`.
- `convert_from_pred` (+ `expand_dims`) — the called convert function.
  Both mimicry
  losses operate on its first return value, the estimated clean latent z_0.
- Defaults follow the training config
  `projects/wan2_1/configs/posttrain_edit_wan2_1_1.3B_mix.yaml`:
  the editing mimicry uses KL only (`use_latent_edit_kl_loss: true`, JS /
  Hellinger / MSE off); the generation mimicry uses KL only
  (`use_latent_kl_loss: true`, `use_latent_jskl_loss` /
  `use_latent_hellinger_loss: false`).

## Objective sketch

```text
L_gen  = KL(softmax(v_hat_first_frame) || softmax(i_hat))
L_edit = KL(softmax(v_hat_v2v_tar_first_frames) || softmax(i_hat_i2i_tar))
L_mimic = w_kl * L_kl + w_js * L_js + w_h * L_h
```

where the generation pair shares noise, timestep and noised latent between
the T2V sample and the T2I sample built from its first frame, and the editing
pair shares them between the V2V target and the I2I targets.
