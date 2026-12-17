# Mimicry on Visual Perceptual Feature Scores

Core code of the **Modality Mimic Generation Feature Score Loss** (paper
§C.2), including its cinematic aesthetic (movie aes) and HPSv2 variants. The
estimated original images of the T2I sample and of the T2V first frame are
decoded into the image space and scored by a visual perceptual feature score
model; the L1/MSE score loss is active only when the T2V (teacher) score is
higher than the T2I score — a hinge that pulls the image branch toward the
video branch's perceptual quality without penalizing it when the video score
is not better.

## Files

The core code is split into two files, the loss itself and the score models:

[`feature_score_loss.py`](feature_score_loss.py) — the feature score loss, ordered along the training pipeline

- `feature_score_timestep_restrict` — sets the pair's timestep to a shared
  random low-noise value so the decoded first-frame predictions are clear
  enough to score. Both the HPSv2 (`436b9c1`) and the movie-aes
  (`96ff2e0`) variants used `[80, 390)` (default `low=80`, `high=390`).
- `predictions_to_first_frame_latents` — `convert_from_pred` → z_0 →
  unflatten → the video first-frame / first image z_0 pair.
- `decode_first_frame_predictions` — `vae_decode` of the two z_0 latents into
  the image space.
- `score_first_frame_predictions` — HPSv2 / movie-aes scoring of the decoded
  pair, gated by `config.use_hps` / `config.use_movie_aes`; returns the
  `(hps_scores, movie_aes_scores)` pairs (`None` when a scorer is disabled).
- `feature_score_loss_hps` / `feature_score_loss_movie_aes` — the two score
  variants.
- `total_loss` — the total-loss assembly with the historical
  if/elif flags: the score loss **replaces** the mimic latent loss (exactly
  one extra term is attached, never both; `use_latent_first_frame` /
  `use_dit_guide_*` → mimic latent term, `use_hps` → HPS term,
  `use_movie_aes` → movie-aes term).
- `vae_decode` — the called decoder (the trainer's `vae_decode`), used by
  `decode_first_frame_predictions`.
- `configure_hps_scorer` / `configure_movie_aes_scorer` — the trainer-side
  scorer construction from `projects/video_diffusion/train.py` (the
  `@log_on_entry` methods, gated by `use_hps` / `use_movie_aes`).

[`helper.py`](helper.py) — the score models and the helpers

- `MovieAesScorer` — the cinematic aesthetic scorer (CLIP-L14-336 with a
  3-class softmax head, scored as `1.0*s0 + 2.0*s1 + 3.0*s2`).
- `HPSScorer` — the HPSv2 scorer (ViT-H-14, open-clip).
- `AbsoluteScoreLoss` — the L1/L2 score-distance loss used by the hinge
  (`mode="l2"` is the MSE branch).
- `DistributionAlignmentLoss` — a softmax-KL alignment loss.

The score models are extracted verbatim from the same commit chain
(`projects/unicorn/helper.py`), with the HDFS
checkpoint path replaced by the placeholder `<redacted-aes-checkpoint-path>`.
The shared z_0 pipeline (`modality_mimic_generation_sample_replace`,
`diffusion_noise_timestep_noising`, `dit_model_forward_pred_to_z0`,
`convert_from_pred`, `schedule_forward`, `expand_dims`) is imported from
[`src/modality_mimicry/modality_mimic_generation_loss.py`](../../modality_mimicry/modality_mimic_generation_loss.py).

The image-space score path covers the full commit chain:

- `436b9c1` "chore: image space loss using hps" (2025-04-15, the loss
  classes `AbsoluteScoreLoss` / `DistributionAlignmentLoss`)
- `8272939` "chore: initialize model once, pip from pull request"
  (2025-04-15, `HPSScorer` and the trainer-side scorer construction)
- `96ff2e0` "chore: image space loss using aes" (2025-04-15,
  `MovieAesScorer` and the movie-aes loss block)

## Objective sketch

```text
L_mimic,gen,score = 1[s_V > s_I] * |s_V - s_I|   (l1; mse variant squared)

total_loss = w_video * video_loss + w_image * image_loss
if   use_latent_first_frame / use_dit_guide_*:  total_loss += w_mimic  * mimic_latent_loss_all
elif use_hps:                                    total_loss += w_hps    * hps_score_loss
elif use_movie_aes:                              total_loss += w_movie  * movie_aes_score_loss
```

The mimic latent loss and the feature score loss are replacement
alternatives in the training objective (an if/elif chain);
defaults are `w_mimic = 0.016`, `w_hps = 3.0`, `w_movie = 0.1`.
