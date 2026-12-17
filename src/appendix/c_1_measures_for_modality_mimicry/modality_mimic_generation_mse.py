"""Modality Mimic Generation MSE (paper §C.1) core code.

The MSE measure of the modality mimic generation loss: 
the T2V branch's estimated first-frame latent is aligned with
the paired T2I branch's estimated latent through mean squared error, where
the T2I sample shares the video first frame's original latent, noise,
timestep, noisy latent and caption text embeddings (shared conditioning).
Only the measure differs from the main-text generation loss
(``src/modality_mimicry/modality_mimic_generation_loss.py``, paper §3.3):
that loss aligns the same z_0 latents through a softmax KL (optionally JS /
Hellinger); here the measure is the MSE, optionally rescaled by
the inverse-Gaussian timestep weight (default `False`).

The loss operates on the estimated clean latent **z_0**: the model's raw
prediction is first passed through ``Schedule.convert_from_pred`` (its
implementation is included below), whose first return value is the estimated
z_0 (the second is the estimated z_T).

The functions are ordered along the training pipeline:
sample replacement -> noise/timestep sampling and noising -> DiT forward
-> z_0 -> the loss. The pipeline functions shared verbatim with the §3.3
file (``dit_model_forward_pred_to_z0``, ``convert_from_pred``,
``schedule_forward``, ``expand_dims``) are imported from it.
"""

import torch
import torch.nn.functional as F

from appendix.utils import flatten, unflatten
from modality_mimicry.modality_mimic_generation_loss import (
    convert_from_pred,
    dit_model_forward_pred_to_z0,
    expand_dims,
    schedule_forward,
)

# ---------------------------------------------------------------------------
# Sample replacement (batch order: video_batch, image_batch)
# ---------------------------------------------------------------------------

def modality_mimic_generation_sample_replace(
    total_batch,
    video_batch,
    video_batch_size,
):
    """Generation-mimicry sample replacement.

    ``total_batch`` is ordered ``video_batch + image_batch``: the first
    ``video_batch_size`` items are the T2V video samples, the following items
    are the T2I image samples. Only the first image item (index
    ``video_batch_size``) is rebuilt: its latent becomes the video first
    frame and its caption becomes the video's first-frame caption. Together
    with the noise and timestep sharing in
    ``diffusion_noise_timestep_noising``, the T2I sample and the video first
    frame share identical configurations before the DiT forward (original
    latent, noise, timestep, noisy latent and caption text embeddings).
    """
    for i, sample in enumerate(total_batch):
        if not isinstance(sample["text_emb"], list):
            assert i >= video_batch_size
            if i == video_batch_size:  # first image
                sample["latent"] = video_batch[0]["latent"][:1]  # image latent <- video first frame latent
                sample["text_emb"] = video_batch[0]["text_emb"][0]  # image caption <- video first frame caption
    return total_batch


# ---------------------------------------------------------------------------
# Noise / timestep sampling and noising
# ---------------------------------------------------------------------------

def diffusion_noise_timestep_noising(
    latents,
    latents_shapes,
    batch_size,
    use_mimic_latent_loss,
    video_batch_size,
    mimic_latent_kl_num,
    training_timesteps,
    timestep_transform,
    get_device,
    schedule,
):
    """Generation branch (generation-mimicry loss): noise/timestep sampling and noising.

    ``latents`` is the flattened concat of the whole batch, ordered
    ``video_batch + image_batch``: the first ``video_batch_size`` items are
    T2V video samples (item 0 is the paired video), the following items are
    the T2I image samples of the mimicry loss. Timesteps are sampled and
    transformed first, then from the repository (L2141-L2142, *after* the
    transform) — every mimicry image timestep is cloned from the video
    timestep ``timesteps[0]``. After the noising call, from the repository
    (L2145-L2152) — every mimicry image's noised latent and noise are
    replaced with the video first frame's noised latent and noise.
    ``self.training_timesteps`` / ``self.timestep_transform`` /
    ``self.schedule`` are passed in.
    """
    # Diffusion process.
    noises = torch.randn_like(latents)
    timesteps = training_timesteps.sample([batch_size], device=get_device())
    timesteps = timestep_transform(timesteps, latents_shapes)
    if use_mimic_latent_loss:
        for num in range(video_batch_size, video_batch_size + mimic_latent_kl_num):
            timesteps[num] = timesteps[0].clone()  # mimic image timestep <- video timestep
    timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
    latents_noised = schedule.forward(latents, noises, timesteps_repeated)
    if use_mimic_latent_loss:
        latents_noised_unflatten_lst = unflatten(latents_noised, latents_shapes)
        noises_unflatten_lst = unflatten(noises, latents_shapes)
        for num in range(video_batch_size, video_batch_size + mimic_latent_kl_num):
            latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
            noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        latents_noised, _ = flatten(latents_noised_unflatten_lst)
        noises, _ = flatten(noises_unflatten_lst)
    return noises, timesteps, timesteps_repeated, latents_noised

# ---------------------------------------------------------------------------
# Generation-mimicry MSE loss
# ---------------------------------------------------------------------------
def modality_mimic_generation_mse(
    config,
    pred,
    latents_noised,
    timesteps_repeated,
    timesteps,
    pred_type,
    latents_shapes,
    video_batch_size,
    schedule,
):
    """Generation-mimicry MSE loss (paper §C.1).

    ``self.config`` is passed as ``config``,
    ``self.sampler.prediction_type`` as ``pred_type``, ``self.schedule`` as
    ``schedule``. The loss aligns z_0 latents: the video branch contributes
    its first-frame z_0, the image branch its estimated z_0, and the two are
    aligned through MSE.
    """
    # prediction -> estimated z_0 (first return) and z_T (second return)
    latents_pred, noises_pred = schedule.convert_from_pred(
        pred=pred,
        pred_type=pred_type,
        x_t=latents_noised,
        t=timesteps_repeated,
    )
    total_latents_pred = unflatten(latents_pred, latents_shapes)  # z_0 latents
    video_latents = total_latents_pred[:video_batch_size]
    video_first_frame_latents = video_latents[0][:1]
    image_latents = total_latents_pred[video_batch_size:]
    first_image_latents = image_latents[0]

    mimic_latent_loss = F.mse_loss(
        input=video_first_frame_latents,
        target=first_image_latents,
        reduction="none",
    ).mean()

    mimic_latent_weight = config.training.get("mimic_latent_weight", 1.0)
    return mimic_latent_loss, mimic_latent_weight
