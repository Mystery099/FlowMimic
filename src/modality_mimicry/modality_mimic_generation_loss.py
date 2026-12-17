"""Modality Mimic Generation Loss (paper §3.3) core code.

The generation objective of the First Frame Modality Mimic Loss: the
image modality is treated as a particular form of the video modality, the
T2V branch's estimated first-frame latent is aligned with the paired T2I
branch's estimated latent through a softmax KL (optionally JS /
Hellinger), where the T2I sample shares the video first frame's original
latent, noise, timestep, noisy latent and caption text embeddings (shared
conditioning). The loss operates on the estimated clean latent **z_0**: the
model's raw prediction is first passed through
``Schedule.convert_from_pred`` (its implementation is included below),
whose first return value is the estimated z_0 (the second is the
estimated z_T).

The functions are ordered along the training pipeline:
sample replacement -> noise/timestep sampling and noising -> DiT forward
-> z_0 -> the loss.
"""

import random
from typing import List, Tuple

import torch
import torch.cuda.amp as amp  # needed by the DiT forward below
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Sample replacement (batch order: video_batch, image_batch)
# ---------------------------------------------------------------------------

def modality_mimic_generation_sample_replace(
    total_batch,
    video_batch,
    video_batch_size,
    t2v_step_num,
    config,
):
    """Generation-mimicry sample replacement.

    ``total_batch`` is ordered ``video_batch +
    image_batch``: the first ``video_batch_size`` items are the T2V video
    samples, the following items are the T2I image samples. When an image
    item occupies a mimicry position (``video_batch_size <= i <
    video_batch_size + mimic_latent_kl_num``) and the loss is due, the
    paired video's latent is trimmed to a random short clip, the image
    latent becomes the video first frame, and both items share the video's
    first-frame text embedding. Together with the noise, timestep and noisy
    latent sharing in ``diffusion_noise_timestep_noising``, the T2I sample
    and the video first frame share identical configurations before the DiT
    forward (original latent, noise, timestep, noisy latent and caption
    text embeddings). ``self.config`` is passed as ``config``.
    The ``if len(video_batch) > 1`` branch (building a motion clip for a
    second video item through ``self.lim``) is omitted — it does not
    contribute to the mimicry alignment itself.
    """
    use_mimic_latent_loss = 0
    # config default: mimic_latent_kl_num = 1
    for i, sample in enumerate(total_batch):
        if i >= video_batch_size and i < video_batch_size + config.training.mimic_latent_kl_num and t2v_step_num % config.training.mimic_latent_loss_interval == 0 and config.training.use_latent_kl_loss == True:
            use_mimic_latent_loss = 1
            video_batch[0]["latent"] = video_batch[0]["latent"][:random.choice([9, 12, 15])].clone()  # video latent <- random short clip
            sample["latent"] = video_batch[0]["latent"][:1].clone()  # image latent <- video first frame latent
            sample["text_emb"] = video_batch[0]["text_emb_first_frame"].clone()  # image text emb <- video first frame text emb
            video_batch[0]["text_emb"] = video_batch[0]["text_emb_first_frame"].clone()
            break
    return total_batch, video_batch, use_mimic_latent_loss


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
    return noises, timesteps_repeated, latents_noised


# ---------------------------------------------------------------------------
# DiT model forward -> z_0
# ---------------------------------------------------------------------------

def dit_model_forward_pred_to_z0(
    dit,
    latents_noised_wan_dit_input_reshape,
    timesteps,
    seq_lens_patchify,
    text_embeds_wan_dit_input,
    latents_noised,
    timesteps_repeated,
    schedule,
    pred_type,
    get_device,
    rearrange,
):
    """DiT model forward and prediction -> z_0.

    ``self.dit`` is passed as ``dit``, ``self.schedule`` as ``schedule``, and
    ``self.sampler.prediction_type`` as ``pred_type``. The raw model output
    is reshaped, flattened, and converted with ``convert_from_pred`` — whose
    first return value is the estimated clean latent z_0 fed to
    ``modality_mimic_generation_loss``. The surrounding latent/sequence
    plumbing (patchify shapes, text embeddings) is omitted.
    """
    # DiT model forward
    with amp.autocast(dtype=torch.bfloat16):
        pred, _ = dit(
            x=latents_noised_wan_dit_input_reshape,
            t=timesteps,
            sample_seqlens=seq_lens_patchify,
            num_items=torch.tensor(
                [1] * len(latents_noised_wan_dit_input_reshape),
                dtype=torch.long,
                device=get_device(),
            ),
            sample_task_ids=None,
            context=text_embeds_wan_dit_input,
        )
    pred = [rearrange(pred_, "c f h w -> f h w c") for pred_ in pred]
    pred, _ = flatten(pred)

    latents_pred, noises_pred = schedule.convert_from_pred(
        pred=pred,
        pred_type=pred_type,
        x_t=latents_noised,
        t=timesteps_repeated,
    )  # latents_pred is the estimated z_0, noises_pred the estimated z_T
    return latents_pred, noises_pred


# ---------------------------------------------------------------------------
# Generation-mimicry loss
# ---------------------------------------------------------------------------

def modality_mimic_generation_loss(
    config,
    use_mimic_latent_loss,
    pred,
    latents_noised,
    timesteps_repeated,
    pred_type,
    latents_shapes,
    video_batch_size,
    schedule,
    jskl_loss_fn=None,
    hellinger_loss_fn=None,
):
    """Generation-mimicry loss and weights.

    ``self.config`` is
    passed as ``config``, ``self.sampler.prediction_type`` as ``pred_type``,
    ``self.schedule`` as ``schedule``; ``self.jskl_loss`` /
    ``self.hellinger_loss`` as callables. The loss aligns z_0 latents: the
    video branch contributes its sampled first frames, the image branch its
    estimated z_0, and the two are aligned through a softmax KL (optionally
    JS / Hellinger).
    """
    # config defaults (posttrain_edit_wan2_1_1.3B_mix.yaml):
    # use_latent_kl_loss=True, use_latent_jskl_loss / use_latent_hellinger_loss False
    mimic_latent_kl_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0
    mimic_latent_loss = 0.0

    if use_mimic_latent_loss and (config.training.use_latent_kl_loss or config.training.use_latent_jskl_loss or config.training.use_latent_hellinger_loss):
        # prediction -> estimated z_0 (first return) and z_T (second return)
        latents_pred, noises_pred = schedule.convert_from_pred(
            pred=pred,
            pred_type=pred_type,
            x_t=latents_noised,
            t=timesteps_repeated,
        )
        total_latents_pred = unflatten(latents_pred, latents_shapes)  # z_0 latents
        video_latents = total_latents_pred[:video_batch_size]
        image_latents = total_latents_pred[video_batch_size:]

        if config.training.use_latent_kl_loss or config.training.use_latent_jskl_loss or config.training.use_latent_hellinger_loss:
            image_latents_concatenate = torch.cat(image_latents[:config.training.mimic_latent_kl_num], dim=0)
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, config.training.mimic_latent_kl_num).long()
            if config.training.mimic_latent_kl_num == 1:
                first_video_random_frame_latents = video_latents[0][:config.training.mimic_latent_kl_num]
            else:
                first_video_random_frame_latents = video_latents[0][first_video_random_indices]
        
        if config.training.use_latent_kl_loss:
            image_latents_concatenate_view = image_latents_concatenate.view(
                image_latents_concatenate.size(0), -1
            )
            first_video_random_frame_latents_view = first_video_random_frame_latents.view(
                first_video_random_frame_latents.size(0), -1
            )
                
            log_prob_image_latents_concatenate = F.log_softmax(image_latents_concatenate_view, dim=-1)
            prob_first_video_random_frame_latents = F.softmax(first_video_random_frame_latents_view, dim=-1)
            mimic_latent_kl_loss = F.kl_div(
                input=log_prob_image_latents_concatenate,
                target=prob_first_video_random_frame_latents,
                reduction="batchmean",
            )

        if config.training.use_latent_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss_fn(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_latent_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss_fn(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    mimic_latent_jskl_weight = config.training.get("mimic_latent_jskl_loss_weight", 0.1)
    mimic_latent_hellinger_weight = config.training.get("mimic_latent_hellinger_loss_weight", 0.01)
    return (
        mimic_latent_kl_loss,
        mimic_latent_jskl_loss,
        mimic_latent_hellinger_loss,
        mimic_latent_kl_weight,
        mimic_latent_jskl_weight,
        mimic_latent_hellinger_weight,
    )


# ---------------------------------------------------------------------------
# Called helpers
# ---------------------------------------------------------------------------

import torch.nn as nn


class JensenShannonDivergence(nn.Module):
    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps  

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
     
        x_flat = x.flatten(start_dim=1)  # [F, D], D = H * W * C
        y_flat = y.flatten(start_dim=1)  # [F, D]

        p = F.softmax(x_flat, dim=-1)    # [F, D]
        q = F.softmax(y_flat, dim=-1)    # [F, D]
        m = 0.5 * (p + q)               # [F, D]

        log_p = torch.log(p + self.eps)  
        log_q = torch.log(q + self.eps)
        log_m = torch.log(m + self.eps)

        # KL(P || M), KL(Q || M)
        kl_pm = F.kl_div(log_p, m, reduction='batchmean', log_target=False)
        kl_qm = F.kl_div(log_q, m, reduction='batchmean', log_target=False)

        jsd = 0.5 * (kl_pm + kl_qm)
        return jsd


class HellingerDistance(nn.Module):
    def __init__(self, eps=1e-8, min_prob=1e-10):
        super().__init__()
        self.eps = eps
        self.min_prob = min_prob  

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_flat = x.flatten(start_dim=1)  # [F, D]
        y_flat = y.flatten(start_dim=1)   # [F, D]
        
        log_p = F.log_softmax(x_flat, dim=1)
        log_q = F.log_softmax(y_flat, dim=1)
        p = torch.exp(log_p)             # [F, D]
        q = torch.exp(log_q)             # [F, D]
        
        p = torch.clamp(p, min=self.min_prob)
        q = torch.clamp(q, min=self.min_prob)
        bc = torch.sum(torch.sqrt(p * q), dim=1)  # [F]
        
        bc_mean = bc.mean()
        hellinger_squared = 1.0 - bc_mean + self.eps
        hellinger_squared = torch.clamp(hellinger_squared, min=0.0)  
        hellinger = torch.sqrt(hellinger_squared)
        return hellinger


def flatten(
    hid: List[torch.FloatTensor],  # List of (*** c)
) -> Tuple[
    torch.FloatTensor,  # (L c)
    torch.LongTensor,  # (b n)
]:
    """Flatten packed items into one tensor (the ``na`` helper)."""
    assert len(hid) > 0
    shape = torch.stack([torch.tensor(x.shape[:-1], device=hid[0].device) for x in hid])
    hid = torch.cat([x.flatten(0, -2) for x in hid])
    return hid, shape


def unflatten(
    hid: torch.FloatTensor,  # (L c) or (L ... c)
    hid_shape: torch.LongTensor,  # (b n)
) -> List[torch.Tensor]:  # List of (*** c) or (*** ... c)
    """Unflatten one packed tensor back into items (the ``na`` helper)."""
    hid_len = hid_shape.prod(-1)
    hid = hid.split(hid_len.tolist())
    hid = [x.unflatten(0, s.tolist()) for x, s in zip(hid, hid_shape)]
    return hid


def expand_dims(t: torch.Tensor, dims: int) -> torch.Tensor:
    """Expand ``t`` with singleton trailing dimensions.

    to align the timestep tensor with the latent tensor.
    """
    return t.reshape(t.shape + (1,) * (dims - t.ndim))


def convert_from_pred(
    A_fn, B_fn, pred: torch.Tensor, pred_type, x_t: torch.Tensor, t: torch.Tensor
):
    """Convert from prediction; returns estimated x_0 and x_T.

    (``Schedule.convert_from_pred``). ``self.A`` / ``self.B`` are passed as
    ``A_fn`` / ``B_fn``, and the ``PredictionType`` enum as ``pred_type``.
    ``PredictionType`` is a ``str`` enum (``common/diffusion/types.py``) with
    values ``"x_0"``, ``"x_T"``, ``"v_cos"``, ``"v_lerp"``, so the string
    comparisons below match the original exactly. The first return value is
    the estimated clean latent z_0 — the quantity both mimicry losses align.
    """
    t = expand_dims(t, x_t.ndim)
    A_t = A_fn(t)
    B_t = B_fn(t)

    if pred_type == 'x_T':
        pred_x_T = pred
        pred_x_0 = (x_t - B_t * pred_x_T) / A_t
    elif pred_type == 'x_0':
        pred_x_0 = pred
        pred_x_T = (x_t - A_t * pred_x_0) / B_t
    elif pred_type == 'v_cos':
        pred_x_0 = A_t * x_t - B_t * pred
        pred_x_T = A_t * pred + B_t * x_t
    elif pred_type == 'v_lerp':
        pred_x_0 = (x_t - B_t * pred) / (A_t + B_t)
        pred_x_T = (x_t + A_t * pred) / (A_t + B_t)
    else:
        raise NotImplementedError

    return pred_x_0, pred_x_T


def schedule_forward(A_fn, B_fn, x_0, x_T, t):
    """Called noising function (``Schedule.forward``).

    ``self.B`` are passed as ``A_fn`` / ``B_fn``.
    """
    t = expand_dims(t, x_0.ndim)
    return A_fn(t) * x_0 + B_fn(t) * x_T
