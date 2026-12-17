"""Mimicry on Visual Perceptual Feature Scores (§C.2) core code.

The image-space feature score loss (paper §C.2): the
estimated original images of the T2I sample and of the T2V first frame are
decoded into the image space and scored by a visual perceptual feature score
model (cinematic aesthetic ``MovieAesScorer`` or ``HPSv2``), and the L1/MSE
score loss is computed only when the T2V (teacher) score is higher than the
T2I score — pulling the image branch toward the video branch's perceptual
quality without penalizing it when the video score is not better.

Extracted from the project repositories
(``projects/unicorn/helper.py`` / ``projects/unicorn/train.py``, the
trainer-side scorer configuration from
``projects/video_diffusion/train.py``), covering the full
commit chain of the image-space score path: ``436b9c1`` "chore: image
space loss using hps" (2025-04-15, the loss classes and ``tensor_to_pil``),
``8272939`` "chore: initialize model once, pip from pull request"
(2025-04-15, ``HPSScorer``), ``96ff2e0`` "chore: image space loss using
aes" (2025-04-15, ``MovieAesScorer`` / ``preprocess``), ``dc8dd24``
"fix: remove useless packages" (2025-04-15, unused-import cleanup),
``ef382fe`` "fix: image space loss using aes" (2025-04-21, timestep
restriction [15, 860)) and ``973a745`` "chore: loss weight" (2025-04-21,
``inverse_gaussian_weight``).

The score models (``MovieAesScorer`` / ``HPSScorer``) live in
[``helper.py``](helper.py); this file contains the loss itself. The z_0
pipeline (DiT forward, ``convert_from_pred``, noising) is shared with the
main-text generation loss and imported from
[``src/modality_mimicry/modality_mimic_generation_loss.py``](../../modality_mimicry/modality_mimic_generation_loss.py) —
only the measure changes: softmax KL there, image-space score hinge here.

The functions are ordered along the training pipeline:
timestep restriction -> prediction to z_0 and first-frame selection ->
vae decode into image space -> score both branches -> the hinge loss ->
total-loss assembly. The total-loss assembly reflects the historical
if/elif structure of the training objective: the feature score loss
**replaces** the mimic latent loss (it is never added together with it).
"""

import torch
import torch.nn as nn

from einops import rearrange

from appendix.utils import flatten, unflatten
from modality_mimicry.modality_mimic_generation_loss import (
    modality_mimic_generation_sample_replace,
    diffusion_noise_timestep_noising,
    convert_from_pred,
    dit_model_forward_pred_to_z0,
    expand_dims,
    schedule_forward,
)

from .helper import HPSScorer, MovieAesScorer, preprocess, tensor_to_pil, AbsoluteScoreLoss, DistributionAlignmentLoss


# ---------------------------------------------------------------------------
# Timestep restriction
# ---------------------------------------------------------------------------

def feature_score_timestep_restrict(timesteps, video_batch_size, get_device, low=80, high=390):
    """Restrict the pair's timestep to the non-high-noise regime (paper §C.2).

    The paired image/video sample is queried at a shared random timestep so
    the decoded first-frame predictions are clear enough to score. Both the
    HPSv2 (``436b9c1``) and the movie-aes (``96ff2e0``) variants used
    ``[80, 390)`` (the ``low`` / ``high`` defaults); a later experiment
    (``ef382fe``, 2025-04-21) widened the range to ``[15, 860)``.
    """
    timesteps[video_batch_size] = timesteps[0] = torch.randint(
        low, high, (1,), device=get_device()
    )
    return timesteps


# ---------------------------------------------------------------------------
# Prediction -> z_0 and first-frame selection
# ---------------------------------------------------------------------------

def predictions_to_first_frame_latents(
    pred,
    pred_type,
    latents_noised,
    timesteps_repeated,
    latents_shapes,
    video_batch_size,
    schedule,
):
    """Prediction -> z_0 and first-frame selection (paper §C.2).

    ``schedule.convert_from_pred`` turns the raw model prediction into the
    estimated clean latents z_0 (first return) and noise z_T (second). The
    z_0 latents are unflattened into video items followed by image items,
    and the video first-frame z_0 / first image z_0 pair is selected for the
    image-space scoring below.
    """
    latents_pred, noises_pred = schedule.convert_from_pred(
        pred=pred,
        pred_type=pred_type,
        x_t=latents_noised,
        t=timesteps_repeated,
    )

    total_latents_pred = unflatten(latents_pred, latents_shapes)
    video_latents = total_latents_pred[:video_batch_size]
    image_latents = total_latents_pred[video_batch_size:]
    video_first_frame_latents = video_latents[0][:1]
    first_image_latents = image_latents[0]
    return video_first_frame_latents, first_image_latents


# ---------------------------------------------------------------------------
# VAE decode into image space
# ---------------------------------------------------------------------------

def decode_first_frame_predictions(
    video_first_frame_latents,
    first_image_latents,
    vae,
    config,
    get_device,
    na,
):
    """Decode the T2I and T2V first-frame z_0 latents into image space (paper §C.2).

    ``video_first_frame_latents`` is the estimated z_0 of the T2V first
    frame and ``first_image_latents`` the estimated z_0 of the T2I sample —
    produced by ``predictions_to_first_frame_latents``. Both are decoded by
    ``vae_decode`` to RGB PIL images for scoring by the visual perceptual
    feature score models.
    """
    decoded_first_image = vae_decode([first_image_latents])[0].squeeze(1)
    decoded_video_first_frame = vae_decode([video_first_frame_latents])[0].squeeze(1)
    decoded_first_image_pil = tensor_to_pil(decoded_first_image)
    decoded_video_first_frame_pil = tensor_to_pil(decoded_video_first_frame)
    return decoded_first_image_pil, decoded_video_first_frame_pil


# ---------------------------------------------------------------------------
# Score both branches
# ---------------------------------------------------------------------------

def score_first_frame_predictions(
    decoded_first_image_pil,
    decoded_video_first_frame_pil,
    first_video_frame_caption,
    hps_scorer=None,
    movie_aes_scorer=None,
    config=None,
):
    """Score the decoded first-frame predictions (paper §C.2).

    Mirrors the historical ``use_hps`` / ``use_movie_aes`` branches: the
    HPSv2 path scores ``[image, video-first-frame]`` against the shared
    first-frame caption (``first_video_frame_caption``, the caption of the
    paired T2V first frame); the movie-aes path preprocesses both images and
    scores them with the cinematic aesthetic model. Returns
    ``(hps_score, movie_aes_score)`` — each a ``[image, video]`` score
    pair, or ``None`` when the corresponding scorer is disabled.
    """
    hps_score = None
    movie_aes_score = None

    if config.get("use_hps", False):
        hps_score = hps_scorer.score(
            [decoded_first_image_pil, decoded_video_first_frame_pil],
            first_video_frame_caption,
        )

    if config.get("use_movie_aes", False):
        movie_aes_scorer_input = [
            preprocess(image)
            for image in [decoded_first_image_pil, decoded_video_first_frame_pil]
        ]
        movie_aes_score = movie_aes_scorer.score(movie_aes_scorer_input)

    return hps_score, movie_aes_score

# ---------------------------------------------------------------------------
# HPSv2 / movie-aes
# ---------------------------------------------------------------------------

def feature_score_loss_hps(hps_score):
    """HPSv2 variant of the feature score loss (paper §C.2)."""
    if hps_score[1] > hps_score[0]:
        hps_score_tensor = torch.as_tensor([hps_score], dtype=torch.float32)
        hps_score_pred, hps_score_gt = hps_score_tensor[:, 0], hps_score_tensor[:, 1]
        hps_score_loss = torch.abs(hps_score_pred - hps_score_gt).mean()  
    else:
        hps_score_loss = 0.0
    return hps_score_loss

def feature_score_loss_movie_aes(movie_aes_score):
    """Cinematic aesthetic (movie aes) variant of the feature score loss (§C.2)."""
    if movie_aes_score[1] > movie_aes_score[0]:
        movie_aes_score_tensor = torch.as_tensor([movie_aes_score], dtype=torch.float32)
        movie_aes_score_pred, movie_aes_score_gt = movie_aes_score_tensor[:, 0], movie_aes_score_tensor[:, 1]
        movie_aes_score_loss = torch.abs(movie_aes_score_pred - movie_aes_score_gt).mean()
    else:
        movie_aes_score_loss = 0.0
    return movie_aes_score_loss

# ---------------------------------------------------------------------------
# Total-loss assembly
# ---------------------------------------------------------------------------

def total_loss(
    video_weight,
    video_loss,
    image_weight,
    image_loss,
    mimic_latent_weight,
    mimic_latent_loss_all,
    hps_score_weight,
    hps_score_loss,
    movie_aes_weight,
    movie_aes_score_loss,
    config,
):
    """Assemble the total objective with the historical if/elif branches (§C.2).

    From ``projects/unicorn/train.py`` (2025-04): the mimic latent loss and
    the image-space feature score loss are **replacement** alternatives, not
    addends — exactly one extra term is attached to the video/image loss
    mix, selected in order by the config flags:

    - ``use_latent_first_frame`` / ``use_dit_guide_for_first_image`` /
      ``use_dit_guide_for_first_frame`` -> ``+ mimic_latent_weight *
      mimic_latent_loss_all``
    - ``use_hps`` -> ``+ hps_score_weight * hps_score_loss``
    - ``use_movie_aes`` -> ``+ movie_aes_weight * movie_aes_score_loss``
    """
    base = video_weight * video_loss + image_weight * image_loss
    if (
        config.get("use_latent_first_frame", False)
        or config.get("use_dit_guide_for_first_image", False)
        or config.get("use_dit_guide_for_first_frame", False)
    ):
        return base + mimic_latent_weight * mimic_latent_loss_all
    elif config.get("use_hps", False):
        return base + hps_score_weight * hps_score_loss
    elif config.get("use_movie_aes", False):
        return base + movie_aes_weight * movie_aes_score_loss
    return base


# ---------------------------------------------------------------------------
# Called helpers
# ---------------------------------------------------------------------------

def vae_decode(latents, vae, config, get_device, na, rearrange):
    """Decode z_0 latents back into image/video space (the trainer's ``vae_decode``).

    ``latents`` is a list of [T, H, W, C] latent tensors; each is unscaled
    and shifted, transposed to the ``b c ...`` layout, decoded by the Wan
    VAE, and returned as a list of [C, T, H, W] samples in the original
    order. This is the decoder used by ``decode_first_frame_predictions``.
    The optional grouping branch uses ``na.pack`` / ``na.unpack``.
    """
    samples = []
    if len(latents) > 0:
        device = get_device()
        dtype = getattr(torch, config.vae.dtype)
        scale = config.vae.scaling_factor
        shift = config.vae.get("shifting_factor", 0.0)

        if isinstance(scale, list):
            scale = torch.tensor(scale, device=device, dtype=dtype)
        if isinstance(shift, list):
            shift = torch.tensor(shift, device=device, dtype=dtype)

        # Group latents of the same shape to batches if enabled.
        if config.vae.grouping:
            latents, indices = na.pack(latents)
        else:
            latents = [latent.unsqueeze(0) for latent in latents]

        # Vae process by each group.
        for latent in latents:
            latent = latent.to(device, dtype)
            latent = latent / scale + shift
            latent = rearrange(latent, "b ... c -> b c ...")
            latent = latent.squeeze(2)
            sample = vae.decode(latent).sample
            if hasattr(vae, "postprocess"):
                sample = vae.postprocess(sample)
            samples.append(sample)

        # Ungroup back to individual sample with the original order.
        if config.vae.grouping:
            samples = na.unpack(samples, indices)
        else:
            samples = [sample.squeeze(0) for sample in samples]

    return samples


# ---------------------------------------------------------------------------
# Trainer-side scorer configuration
# ---------------------------------------------------------------------------

def configure_hps_scorer():
    """Create the HPSv2 scorer (``use_hps``).

    From ``projects/video_diffusion/train.py`` (the ``@log_on_entry``
    method, called when ``use_hps`` is set): ``self.hps_scorer =
    HPSScorer()``.
    """
    return HPSScorer()

def configure_movie_aes_scorer():
    """Create the movie-aes scorer (``use_movie_aes``).

    From ``projects/video_diffusion/train.py`` (the ``@log_on_entry``
    method, called when ``use_movie_aes`` is set): ``self.movie_aes_scorer =
    MovieAesScorer()``.
    """
    return MovieAesScorer()