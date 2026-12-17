"""Modality Mimicry with On-policy Distillation (§C.5) core code.

The frozen-teacher modality mimicry (paper §C.5): a frozen copy of the
pretrained DiT acts as the teacher; at the same flow state (identical noise,
timestep, caption and latent configuration) the teacher's prediction is
converted to the estimated clean latent z_0 and the student's T2I branch is
aligned to it by MSE (the latent guide loss). The video first-frame or the
image branch can be selected as the student, and the teacher's video z_0 can
additionally supervise the student's video z_0 to preserve T2V quality.

The code below follows the repository's commit history in
order:

1. ``0712d5a`` "chore: latent loss with dit_frozen" (2025-04-21) —
   the frozen teacher creation, the guide forward, and the two guide losses.
2. ``56b4572`` "fix: latent loss with dit_frozen" (2025-04-21) —
   indentation fix: the first-frame MSE without frozen teacher model
   fallback moved inside the guide conditional.
3. ``b61454b`` "chore: image latent guide loss" (2025-04-22) —
   the ``video_latent_loss_guide_weight`` gate (default 0.0) added to the
   guide loss.
4. ``d8adee8`` "chore: first frame of dits as gui" (2025-04-23) —
   restructured into ``use_dit_guide_for_first_image`` /
   ``use_dit_guide_for_first_frame`` flags with the configured guide
   weights (``mimic_latent_loss_guide_weight`` default 0.36).

The z_0 pipeline (``dit_model_forward_pred_to_z0``, ``convert_from_pred``,
``schedule_forward``, ``expand_dims``) is shared with the main-text
generation loss and imported from
[``src/modality_mimicry/modality_mimic_generation_loss.py``](../../modality_mimicry/modality_mimic_generation_loss.py).
"""

import torch
import torch.nn.functional as F

from appendix.utils import flatten, unflatten
from modality_mimicry.modality_mimic_generation_loss import (
    modality_mimic_generation_sample_replace,
    diffusion_noise_timestep_noising,
    convert_from_pred,
    dit_model_forward_pred_to_z0,
    expand_dims,
    schedule_forward,
)
from appendix.c_2_visual_perceptual_feature_scores.helper import elementwise_mse, inverse_gaussian_weight


# ---------------------------------------------------------------------------
# commit 0712d5a (2025-04-21): frozen teacher creation
# ---------------------------------------------------------------------------

def frozen_teacher_create(dit):
    """Create the frozen teacher as a deep copy of the student DiT.

    From ``projects/video_diffusion/train.py``, commit ``0712d5a``:
    ``with torch.no_grad(): dit_guide = deepcopy(dit)``.
    """
    from copy import deepcopy

    with torch.no_grad():
        return deepcopy(dit)


def frozen_teacher_fsdp_freeze(teacher, settings):
    """FSDP-wrap and freeze the teacher (stop gradients, eval mode).

    From ``projects/video_diffusion/train.py``, commit ``0712d5a``:
    the teacher is wrapped with the same FSDP ``settings`` as the student,
    then ``requires_grad_(False)`` and ``eval()``.
    """
    from torch.distributed.fsdp import FullyShardedDataParallel

    teacher = FullyShardedDataParallel(teacher, **settings)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher
def frozen_teacher_guide_forward(
    dit_guide,
    latents_noised_wan_dit_input_reshape,
    timesteps,
    seq_lens_patchify,
    text_embeds_wan_dit_input,
    latents_noised,
    timesteps_repeated,
    pred_type,
    schedule,
    get_device,
    rearrange,
):
    """Frozen teacher forward at the same flow state, prediction -> z_0.

    From ``projects/unicorn/train.py``, commit ``0712d5a``: the text
    embeddings are cloned (``text_embeds_guide = text_embeds.clone()``) and
    the teacher is queried with the student's ``latents_noised``,
    ``timesteps`` and captions inside ``torch.no_grad()``; its prediction is
    converted with ``convert_from_pred``, whose first return is the
    teacher's estimated z_0 (``latents_pred_guide``).

    The April-2025 pretrained T2IV model was based on a different
    DiT architecture, and its DiT inputs differed from Wan2.1's; for
    consistency, the DiT inputs and output handling in
    ``frozen_teacher_guide_forward`` follow the unified convention of
    ``dit_model_forward_pred_to_z0`` (``x`` / ``t`` / ``sample_seqlens`` /
    ``num_items`` / ``sample_task_ids`` / ``context``).
    """
    # text_embeds_guide = text_embeds.clone() in the source
    text_embeds_guide = text_embeds_wan_dit_input.clone()

    with torch.no_grad():
        pred_guide, _ = dit_guide(
            x=latents_noised_wan_dit_input_reshape,
            t=timesteps,
            sample_seqlens=seq_lens_patchify,
            num_items=torch.tensor(
                [1] * len(latents_noised_wan_dit_input_reshape),
                dtype=torch.long,
                device=get_device(),
            ),
            sample_task_ids=None,
            context=text_embeds_guide,
        )
    pred_guide = [rearrange(pred_, "c f h w -> f h w c") for pred_ in pred_guide]
    pred_guide, _ = flatten(pred_guide)

    latents_pred_guide, noises_pred_guide = schedule.convert_from_pred(
        pred=pred_guide,
        pred_type=pred_type,
        x_t=latents_noised,
        t=timesteps_repeated,
    )
    return latents_pred_guide, noises_pred_guide


def latent_guide_losses_0712d5a(
    latents_pred_guide,
    latents_shapes,
    video_batch_size,
    first_image_latents,
    video_latents,
    config,
):
    """commit ``0712d5a``: latent loss with dit_frozen.

    - ``mimic_latent_loss_guide``: MSE between the teacher's video
      first-frame z_0 and the image z_0 (the T2I branch learns to mimic the
      teacher's T2V capability).
    - ``video_latent_loss_guide``: MSE between the teacher's video
      z_0 and the student's video z_0 (preserves T2V quality while the
      student updates).
    """
    if config.get("use_latent_first_frame", True): # default
        if config.get("use_dit_guide", True): # default
            total_latents_pred_guide = unflatten(latents_pred_guide, latents_shapes)
            video_latents_guide = total_latents_pred_guide[:video_batch_size]
            video_first_frame_latents_guide = video_latents_guide[0][:1]
            mimic_latent_loss_guide = F.mse_loss(
                input=video_first_frame_latents_guide,
                target=first_image_latents,
                reduction="none",
            ).mean()
            video_latent_loss_guide = elementwise_mse(video_latents_guide, video_latents)

            mimic_latent_loss_all = mimic_latent_loss_guide + video_latent_loss_guide
        else:
            video_first_frame_latents = video_latents[0][:1]
            mimic_latent_loss = F.mse_loss(
                input=video_first_frame_latents,
                target=first_image_latents,
                reduction="none",
            ).mean()
            mimic_latent_loss_all = mimic_latent_loss

    return mimic_latent_loss_all

# ---------------------------------------------------------------------------
# commit b61454b (2025-04-22): the video guide weight
# ---------------------------------------------------------------------------

def latent_guide_losses_b61454b(
    latents_pred_guide,
    latents_shapes,
    video_batch_size,
    first_image_latents,
    video_latents,
    video_latent_loss_guide_weight,
    timesteps,
    config,
):
    """commit ``b61454b``: image latent guide loss.

    Still the single ``use_dit_guide`` flag (the dual flags come later, at
    ``d8adee8``): in the guide branch the teacher's video first-frame z_0
    supervises the image z_0, and the teacher's video z_0 additionally
    supervises the student's video z_0 with
    ``video_latent_loss_guide_weight`` (default 0.0).
    """
    if config.get("use_latent_first_frame", True): # default
        if config.get("use_dit_guide", True): # default
            total_latents_pred_guide = unflatten(latents_pred_guide, latents_shapes)
            video_latents_guide = total_latents_pred_guide[:video_batch_size]
            video_first_frame_latents_guide = video_latents_guide[0][:1]
            mimic_latent_loss_guide = F.mse_loss(
                input=video_first_frame_latents_guide,
                target=first_image_latents,
                reduction="none",
            ).mean()
            if video_latent_loss_guide_weight > 0:
                video_latent_loss_guide = elementwise_mse(video_latents_guide, video_latents)
            else:
                video_latent_loss_guide = 0.0 # default
            mimic_latent_loss_all = (
                mimic_latent_loss_guide
                + video_latent_loss_guide_weight * video_latent_loss_guide
            )
        else:
            video_first_frame_latents = video_latents[0][:1]
            mimic_latent_loss = F.mse_loss(
                input=video_first_frame_latents,
                target=first_image_latents,
                reduction="none",
            ).mean()
            mimic_latent_loss_all = mimic_latent_loss * inverse_gaussian_weight(timesteps[0])
    return mimic_latent_loss_all


# ---------------------------------------------------------------------------
# commit d8adee8 (2025-04-23): guide target flags and guide weights
# ---------------------------------------------------------------------------

def latent_guide_losses_d8adee8(
    latents_pred_guide,
    latents_shapes,
    video_batch_size,
    first_image_latents,
    video_first_frame_latents,
    video_latents,
    timesteps,
    config,
):
    """commit ``d8adee8``: first frame of dits as gui.

    The dual flags ``use_dit_guide_for_first_image`` /
    ``use_dit_guide_for_first_frame`` select the student branch: the
    teacher's video first-frame z_0 supervises the image z_0 or the
    student's video first-frame z_0; the teacher's video z_0 additionally
    supervises the student's video z_0 with
    ``video_latent_loss_guide_weight`` (default 0.0). The guide loss is
    mixed with the direct MSE by ``mimic_latent_loss_guide_weight``
    (default 0.36):

    ``(1 - w_guide) * mimic_latent_loss + w_guide * mimic_latent_loss_guide_all``

    The four ``mimic_latent_loss_all`` branches follow the
    ``if / elif / elif / else`` of the final ``train.py``.
    """
    if config.training.get("use_latent_first_frame", True) or config.training.get("use_dit_guide_for_first_image", True) or config.training.get("use_dit_guide_for_first_frame", False):
        if config.training.get("use_latent_first_frame", True):  
            mimic_latent_loss = F.mse_loss(
                input=video_first_frame_latents,
                target=first_image_latents,
                reduction="none",
            ).mean()       
            if config.training.get("use_latent_loss_weight", False):
                mimic_latent_loss = mimic_latent_loss * inverse_gaussian_weight(timesteps[0])
        if config.training.get("use_dit_guide_for_first_image", True) or config.training.get("use_dit_guide_for_first_frame", False):
            total_latents_pred_guide = unflatten(latents_pred_guide, latents_shapes)
            video_latents_guide = total_latents_pred_guide[:video_batch_size]
            video_first_frame_latents_guide = video_latents_guide[0][:1]
            if config.training.get("use_dit_guide_for_first_image", True):
                mimic_latent_loss_guide = F.mse_loss(
                    input=video_first_frame_latents_guide,
                    target=first_image_latents,
                    reduction="none",
                ).mean()
            elif config.training.get("use_dit_guide_for_first_frame", False):
                mimic_latent_loss_guide = F.mse_loss(
                    input=video_first_frame_latents_guide,
                    target=video_first_frame_latents,
                    reduction="none",
                ).mean()

            video_latent_loss_guide_weight = config.training.get("video_latent_loss_guide_weight", 0.0)
            if video_latent_loss_guide_weight > 0:
                video_latent_loss_guide = elementwise_mse(video_latents_guide, video_latents)
            else:
                video_latent_loss_guide = 0.0 # default
            mimic_latent_loss_guide_all = mimic_latent_loss_guide + video_latent_loss_guide_weight * video_latent_loss_guide
        if config.training.get("use_latent_first_frame", True) and (
            config.training.get("use_dit_guide_for_first_image", True)
            or config.training.get("use_dit_guide_for_first_frame", False)
        ):
            mimic_latent_loss_guide_weight = config.training.get("mimic_latent_loss_guide_weight", 0.36)
            mimic_latent_loss_all = (1.0 - mimic_latent_loss_guide_weight) * mimic_latent_loss + mimic_latent_loss_guide_weight * mimic_latent_loss_guide_all
        elif config.training.get("use_latent_first_frame", False):
            mimic_latent_loss_all = mimic_latent_loss
        elif config.training.get("use_dit_guide_for_first_image", True) or config.training.get("use_dit_guide_for_first_frame", False):
            mimic_latent_loss_all = mimic_latent_loss_guide_all
        else:
            mimic_latent_loss_all = 0.0
    return mimic_latent_loss_all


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
    """Assemble the total objective with the historical if/elif commits (§C.2).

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
