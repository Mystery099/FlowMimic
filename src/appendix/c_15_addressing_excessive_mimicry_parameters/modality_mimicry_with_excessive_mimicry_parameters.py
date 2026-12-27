"""Addressing Excessive Mimicry Parameters (paper §C.15): training pipeline.

The batched mimicry-measure pipeline of the April-2025 extreme
hyperparameter exploration, extracted from ``projects/unicorn/train.py``
(and the class construction from ``projects/video_diffusion/train.py``)
of the repository, organized commit by commit. 

Paper correspondence — §C.15 "Addressing Excessive Mimicry Parameters"
(``12_appendix.tex``): the extreme settings and the batched pair
construction (the three-quarter cap; the T2I sample "derived from the
first frame" is implemented by the shared latent / text-embedding
replacement, and the shared noise / timestep keeps the paired latents
comparable); the batched measure invocation; the flow-matching-loss
exclusion; the additive-dimension strategy. See the per-function
docstrings for the exact source locations.

Evolution index — the exploration (``dfc76d1`` onwards;
each commit below is a section of the exploration; commits with no pipeline
change carry a note only):

    dfc76d1  2025-04-17  chore: add latent batch yaml     batch-manner
    5a2b9a2  2025-04-17  chore: adapt the former          KL and MSE merged under
                                                          one batched gate
    69366e7  2025-04-24  chore: loss and frequency        3/4 cap; the extreme
                                                          settings begin:
                                                          latent_batch_interval = 1,
                                                          the Jensen-Shannon (JS)
                                                          divergence and the
                                                          Hellinger distance
                                                          incorporated as additional
                                                          loss measures, and the
                                                          modality mimic generation
                                                          loss weight beyond an
                                                          extreme threshold
    08ade22  2025-04-24  fix: add necessary file          (helper.py only)
    04fcb92  2025-04-27  chore: corr. frame latents       3/4 cap restored,
                                                          frame-latent VAE branch
    deb77e7  2025-04-28  chore: non dis.                  discrete inline / class
                                                          selection
    36a209a  2025-04-28  fix: corr. frame latents         replace bound, frame-latent
                                                          sampling methods
    e08c5b7  2025-04-28  fix: non dis.                    (helper.py only)
    e627d8c  2025-04-29  chore: not use diffus. loss      flow-matching-loss
                                                          exclusion
    6a6b6dd  2025-05-02  fix: clamp                       inline discrete form
                                                          removed
    1a80a61  2025-05-02  fix: false                       three-switch gates, KL
                                                          call moved out
    a1cd94a  2025-05-02  fix: ent.                        (helper.py only)
    8ec7f88  2025-05-03  fix: gentle                      (helper.py only)
    46dcf96  2025-05-05  fix: ent.                        KL (loss, domination)
                                                          pair with the step
    ee2342a  2025-05-06  fix: tem.                        (helper.py only)
    e9246a0  2025-05-07  chore: lavan normalization       Lavan normalization in
                                                          the construction
    1e67fb9  2025-05-07  chore: cont w add weight         KL weight annealing
    3ffb8cd  2025-05-07  fix: cont w add weight           anneal rewritten (linear /
                                                          cosine, clamped)
    f5875bf  2025-05-07  fix: cont w add weight           anneal progress fixed
    806e1c7  2025-05-07  fix: cont w add weight           anneal cosine blend fixed
    f848390  2025-05-08  chore: lavan regular.            max-logit regularization
                                                          in the construction
    7692969  2025-05-10  fix: not effect on y             (kl, regular, domination)
                                                          triple
    be892f0  2025-05-12  fix: loss/domination             domination default
    76c7f8c  2025-05-12  chore: only concat first frame   use_kl_first_frame_repeat
                         latents                         pairing (the video side
                                                          repeats the first frame
                                                          kl_num times); replace
                                                          bound fixed
    cc62ebd  2025-05-14  chore: consequent latent         random replace percentage,
                                                          consecutive sampling
    2a87302  2025-05-16  fix: para.                       single_pro reshaping
    29d9d64  2025-05-16  chore: add dim.                  additive-dimension column,
                                                          reference state

Layout: each commit is one section in commit order; historical forms
carry the commit hash in the function name.
"""

import random

import torch
import torch.cuda.amp as amp
import torch.nn.functional as F
from einops import rearrange

from .helper import (
    KLDivergence_deb77e7,
    KLDivergence_e08c5b7,
    KLDivergence_be892f0,
    KLDivergenceLavan_6a6b6dd,
    KLDivergenceLavan_46dcf96,
    KLDivergenceLavan_e9246a0,
    KLDivergenceLavan_f848390,
    KLDivergenceLavan_be892f0,
    KLDivergenceViolet_46dcf96,
    KLDivergenceViolet_ee2342a,
    KLDivergenceViolet_be892f0,
    JensenShannonDivergence_deb77e7,
    JensenShannonDivergence_e08c5b7,
    JensenShannonDivergence_be892f0,
    JensenShannonDivergenceLavan_6a6b6dd,
    JensenShannonDivergenceLavan_8ec7f88,
    JensenShannonDivergenceLavan_e9246a0,
    JensenShannonDivergenceLavan_be892f0,
    JensenShannonDivergenceDiscrete_deb77e7,
    JensenShannonDivergence_29d9d64,
    HellingerDistance_deb77e7,
    HellingerDistance_e08c5b7,
    HellingerDistance_be892f0,
    HellingerDistanceLavan_6a6b6dd,
    HellingerDistanceLavan_8ec7f88,
    HellingerDistanceLavan_e9246a0,
    HellingerDistanceLavan_be892f0,
    HellingerDistanceDiscrete_deb77e7,
    HellingerDistance_29d9d64,
)
from appendix.utils import flatten, unflatten


# ===========================================================================
# exploration pipeline (dfc76d1 onwards)
# ===========================================================================

# ---------------------------------------------------------------------------
# dfc76d1 "chore: add latent batch yaml" (2025-04-17) — batch-manner
#, the first batched form: on the ``step % latent_batch_interval == 0``
# step every T2I sample takes the video first-frame latent / caption, all
# T2I timesteps copy the first video timestep, the batched first-frame
# MSE (video first frame repeated over all T2I latents) is computed, and
# the mimic weight is added to the total loss only on that step.
# ---------------------------------------------------------------------------

def mimicry_latent_text_emb_replace_dfc76d1(
    config, step, total_batch, video_batch, video_batch_size
):
    """dfc76d1 latent / caption replacement.

    From ``projects/unicorn/train.py`` L285-289 at ``dfc76d1``: on the
    batched step every T2I sample (``not isinstance(sample["text_emb"],
    list)``) takes the video first-frame latent and caption (the
    pre-``dfc76d1`` code only replaced the first image sample). The
    batches are mutated in place.
    """
    for i, sample in enumerate(total_batch):
        if not isinstance(sample["text_emb"], list) and step % config.training.latent_batch_interval == 0:
            assert i >= video_batch_size
            sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
            sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
    return total_batch


def diffusion_noise_timestep_noising_dfc76d1(
    latents,
    latents_shapes,
    batch_size,
    use_mimic_latent_loss,
    video_batch_size,
    training_timesteps,
    timestep_transform,
    get_device,
    schedule,
):
    """Generation branch (generation-mimicry loss): noise/timestep sampling and noising.
    """
    # Diffusion process.
    noises = torch.randn_like(latents)
    timesteps = training_timesteps.sample([batch_size], device=get_device())
    timesteps = timestep_transform(timesteps, latents_shapes)
    if use_mimic_latent_loss:
        for num in range(video_batch_size, batch_size):
            timesteps[num] = timesteps[0].clone()  # mimic image timestep <- video timestep
    timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
    latents_noised = schedule.forward(latents, noises, timesteps_repeated)
    if use_mimic_latent_loss:
        latents_noised_unflatten_lst = unflatten(latents_noised, latents_shapes)
        noises_unflatten_lst = unflatten(noises, latents_shapes)
        for num in range(video_batch_size, batch_size):
            latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
            noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        latents_noised, _ = flatten(latents_noised_unflatten_lst)
        noises, _ = flatten(noises_unflatten_lst)
    return noises, timesteps_repeated, latents_noised


def mimicry_batched_mse_dfc76d1(
    config, step, latents_pred, latents_shapes, video_batch_size, image_batch_size
):
    """dfc76d1 batched first-frame MSE.

    From ``projects/unicorn/train.py`` L854-870 at ``dfc76d1``: on the
    batched step the estimated latents are unflattened, the video first
    frame is repeated to the T2I batch size and aligned with all T2I
    latents in one MSE (the pre-``dfc76d1`` code used the first image
    latent only). Returns 0.0 off the batched step (the original code
    left ``mimic_latent_loss`` unset there, since the total loss did not
    use it).
    """
    if step % config.training.latent_batch_interval == 0:
        total_latents_pred = unflatten(latents_pred, latents_shapes)
        video_latents = total_latents_pred[:video_batch_size]
        video_first_frame_latents = video_latents[0][:1]
        video_repeat_frame_latents = video_first_frame_latents.repeat(
            image_batch_size, 1, 1, 1
        )
        image_latents = total_latents_pred[video_batch_size:]
        image_latents_concatenate = torch.cat(image_latents, dim=0)

        mimic_latent_loss = F.mse_loss(
            input=video_repeat_frame_latents,
            target=image_latents_concatenate,
            reduction="none",
        ).mean()
        return mimic_latent_loss
    return 0.0


def total_loss_assembly_dfc76d1(
    config,
    step,
    video_weight,
    video_loss,
    image_weight,
    image_loss,
    mimic_latent_weight,
    mimic_latent_loss,
):
    """dfc76d1 total-loss assembly.

    From ``projects/unicorn/train.py`` L929-932 at ``dfc76d1``: the
    mimic weighted term is added to the total loss only on the batched
    step.
    """
    if step % config.training.latent_batch_interval == 0:
        total_loss = video_weight * video_loss + image_weight * image_loss + mimic_latent_weight * mimic_latent_loss
    else:
        total_loss = video_weight * video_loss + image_weight * image_loss
    return total_loss
# ---------------------------------------------------------------------------
# 5a2b9a2 "chore: adapt the former" (2025-04-17) — the KL and the MSE
# paths are merged under one batched gate
# (``(use_latent_kl_loss or use_latent_loss) and step % interval == 0``)
# with their own inner switches, the timestep copy follows the same two
# switches (MSE copies all T2I timesteps, KL copies the first kl_num),
# and both weights re-enter the assembly. 
# ---------------------------------------------------------------------------

def mimicry_latent_text_emb_replace_5a2b9a2(
    config, step, total_batch, video_batch, video_batch_size, image_batch_size
):
    """5a2b9a2 (merged gates) latent / caption replacement.

    From ``projects/unicorn/train.py`` L283-294 at ``5a2b9a2``: on the
    batched step every T2I sample is replaced under ``use_latent_loss``,
    or the first ``min(image_batch_size, F)`` T2I samples under
    ``use_latent_kl_loss``.
    """
    for i, sample in enumerate(total_batch):
        if not isinstance(sample["text_emb"], list) and step % config.training.latent_batch_interval == 0:
            assert i >= video_batch_size
            if config.training.use_latent_loss or (
                config.training.use_latent_kl_loss and 
                i <= video_batch_size + min(image_batch_size, video_batch[0]["latent"].size(0))
                ):
                sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
                sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
    return total_batch


def diffusion_noise_timestep_noising_5a2b9a2(
    config,
    step,
    latents,
    latents_shapes,
    batch_size,
    video_batch_size,
    image_batch_size,
    video_latent_frames,
    training_timesteps,
    timestep_transform,
    get_device,
    schedule,
):
    """Generation branch (generation-mimicry loss): noise/timestep sampling and noising.
    """
    # Diffusion process.
    noises = torch.randn_like(latents)
    timesteps = training_timesteps.sample([batch_size], device=get_device())
    timesteps = timestep_transform(timesteps, latents_shapes)
    if step % config.training.latent_batch_interval == 0:
        if config.training.use_latent_loss:
            for num in range(video_batch_size, batch_size):
                timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
        if config.training.use_latent_kl_loss:
            for num in range(video_batch_size, video_batch_size + min(image_batch_size, video_latent_frames)):
                timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
    latents_noised = schedule.forward(latents, noises, timesteps_repeated)
    if step % config.training.latent_batch_interval == 0:
        latents_noised_unflatten_lst = unflatten(latents_noised, latents_shapes)
        noises_unflatten_lst = unflatten(noises, latents_shapes)
        if config.training.use_latent_loss:
            for num in range(video_batch_size, batch_size):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        if config.training.use_latent_kl_loss:
            for num in range(video_batch_size, video_batch_size + min(image_batch_size, video_latent_frames)):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        latents_noised, _ = flatten(latents_noised_unflatten_lst)
        noises, _ = flatten(noises_unflatten_lst)
    return noises, timesteps_repeated, latents_noised


def mimicry_batched_measures_5a2b9a2(
    config, step, latents_pred, latents_shapes, video_batch_size, image_batch_size
):
    """5a2b9a2 (merged gate) batched KL and MSE.

    From ``projects/unicorn/train.py`` L865-914 at ``5a2b9a2``: the
    latent-KL block and the dfc76d1 MSE block share one batched gate;
    each runs under its own switch (KL on the first ``kl_num`` pairs
    with linear frame indices, MSE on all T2I latents against the
    repeated video first frame).
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_loss = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_latent_loss) and \
    step % config.training.latent_batch_interval == 0:
        total_latents_pred = unflatten(latents_pred, latents_shapes)
        video_latents = total_latents_pred[:video_batch_size]
        image_latents = total_latents_pred[video_batch_size:]

        if config.training.use_latent_kl_loss:
            kl_num = min(image_batch_size, video_latents[0].size(0))
            image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
            first_video_random_frame_latents = video_latents[0][first_video_random_indices]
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

        if config.training.use_latent_loss:
            video_first_frame_latents = video_latents[0][:1]
            video_repeat_frame_latents = video_first_frame_latents.repeat(
                image_batch_size, 1, 1, 1
            )
            image_latents_concatenate = torch.cat(image_latents, dim=0)

            mimic_latent_loss = F.mse_loss(
                input=video_repeat_frame_latents,
                target=image_latents_concatenate,
                reduction="none",
            ).mean()

    return mimic_latent_kl_loss, mimic_latent_loss


def mimicry_weight_assembly_5a2b9a2(
    config, video_weight, video_loss, image_weight, image_loss, mimic_latent_loss, mimic_latent_kl_loss
):
    """5a2b9a2 (both weights) weight read and assembly.

    From ``projects/unicorn/train.py`` L987-990 and L1011-1012 at
    ``5a2b9a2``: both the MSE weight (``mimic_latent_loss_weight``,
    default 0.006) and the KL weight (``mimic_latent_kl_loss_weight``,
    default 0.01) enter the total loss.
    """
    mimic_latent_weight = config.training.get("mimic_latent_loss_weight", 0.006)
    mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.01)
    total_loss = video_weight * video_loss + image_weight * image_loss + mimic_latent_weight * mimic_latent_loss + mimic_latent_kl_weight * mimic_latent_kl_loss
    return total_loss

# ---------------------------------------------------------------------------
# 69366e7 "chore: loss and frequency" (2025-04-24) — the pair-count cap
# becomes three-quarters (``* 3 // 4``), the JS / Hellinger gates join
# the KL gate (``use_latent_kl_loss or use_jskl_loss or
# use_hellinger_loss``), the MSE moves to the ``step % interval == 1``
# offset, the two measure groups get their own step offsets, the four
# weights are read together and the weighted measures are assembled into
# ``latent_loss_all`` before the total loss.
# ---------------------------------------------------------------------------

def mimicry_latent_text_emb_replace_69366e7(
    config, step, total_batch, video_batch, video_batch_size, image_batch_size
):
    """69366e7 (3/4 cap, dual offsets) latent / caption replacement.

    From ``projects/unicorn/train.py`` L283-296 at ``69366e7``: the
    batched-measure step (offset 0, ``use_latent_kl_loss``) replaces
    the first ``min(image_batch_size, F) * 3 // 4`` T2I samples; the
    batched-MSE step (offset 1, ``use_latent_loss``) replaces all of
    them.
    """
    for i, sample in enumerate(total_batch):
        if not isinstance(sample["text_emb"], list):
            assert i >= video_batch_size
            if (step % config.training.latent_batch_interval == 0 and (
                config.training.use_latent_kl_loss and 
                i <= video_batch_size + min(image_batch_size, video_batch[0]["latent"].size(0)) * 3 // 4
                )) or (
                step % config.training.latent_batch_interval == 1 and 
                config.training.use_latent_loss):
                sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
                sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
    return total_batch


def diffusion_noise_timestep_noising_69366e7(
    config,
    step,
    latents,
    latents_shapes,
    batch_size,
    video_batch_size,
    image_batch_size,
    video_latent_frames,
    training_timesteps,
    timestep_transform,
    get_device,
    schedule,
):
    """Generation branch (generation-mimicry loss): noise/timestep sampling and noising.
    """
    # Diffusion process.
    noises = torch.randn_like(latents)
    timesteps = training_timesteps.sample([batch_size], device=get_device())
    timesteps = timestep_transform(timesteps, latents_shapes)
    if step % config.training.latent_batch_interval == 0 and (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss):
        for num in range(video_batch_size, video_batch_size + min(image_batch_size, video_latent_frames) * 3 // 4):
            timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    if step % config.training.latent_batch_interval == 1 and config.training.use_latent_loss:
        for num in range(video_batch_size, batch_size):
            timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
    latents_noised = schedule.forward(latents, noises, timesteps_repeated)
    if (step % config.training.latent_batch_interval == 0 and (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss)) or \
    (step % config.training.latent_batch_interval == 1 and config.training.use_latent_loss):
        latents_noised_unflatten_lst = unflatten(latents_noised, latents_shapes)
        noises_unflatten_lst = unflatten(noises, latents_shapes)
        if step % config.training.latent_batch_interval == 0:
            for num in range(video_batch_size, video_batch_size + min(image_batch_size, video_latent_frames) * 3 // 4):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        if step % config.training.latent_batch_interval == 1:
            for num in range(video_batch_size, batch_size):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        latents_noised, _ = flatten(latents_noised_unflatten_lst)
        noises, _ = flatten(noises_unflatten_lst)
    return noises, timesteps_repeated, latents_noised


def mimicry_batched_measures_69366e7(
    config,
    step,
    latents_pred,
    latents_shapes,
    video_batch_size,
    image_batch_size,
    jskl_loss,
    hellinger_loss,
):
    """69366e7 batched KL / JS / Hellinger measures (3/4 cap).

    From ``projects/unicorn/train.py`` L866-903 at ``69366e7``: the KL
    stays inline (softmax-KL, batchmean) and the JS / Hellinger measures
    are the helper class calls, all on the first
    ``min(image_batch_size, F) * 3 // 4`` pairs with linearly spaced
    video frame indices (no sampling switch yet — that arrives at
    04fcb92). The three switches ``use_latent_kl_loss`` /
    ``use_jskl_loss`` / ``use_hellinger_loss`` all default to True in
    the exploration config, so the JS / Hellinger losses are active.
    Off the batched step all three losses are 0.0.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and \
    step % config.training.latent_batch_interval == 0:
        total_latents_pred = unflatten(latents_pred, latents_shapes)
        video_latents = total_latents_pred[:video_batch_size]
        image_latents = total_latents_pred[video_batch_size:]

        if config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss:
            kl_num = min(image_batch_size, video_latents[0].size(0)) * 3 // 4
            image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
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

        if config.training.use_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    return mimic_latent_kl_loss, mimic_latent_jskl_loss, mimic_latent_hellinger_loss


def mimicry_batched_mse_69366e7(
    config, step, latents_pred, latents_shapes, video_batch_size, image_batch_size
):
    """69366e7 (offset-1 step) batched first-frame MSE.

    From ``projects/unicorn/train.py`` L906-920 at ``69366e7``: the
    batched MSE moves to the ``step % interval == 1`` offset (the
    measure step is offset 0).
    """
    if config.training.use_latent_loss and step % config.training.latent_batch_interval == 1:
        total_latents_pred = unflatten(latents_pred, latents_shapes)
        video_latents = total_latents_pred[:video_batch_size]
        video_first_frame_latents = video_latents[0][:1]
        video_repeat_frame_latents = video_first_frame_latents.repeat(
            image_batch_size, 1, 1, 1
        )
        image_latents = total_latents_pred[video_batch_size:]
        image_latents_concatenate = torch.cat(image_latents, dim=0)

        mimic_latent_loss = F.mse_loss(
            input=video_repeat_frame_latents,
            target=image_latents_concatenate,
            reduction="none",
        ).mean()
        return mimic_latent_loss
    return 0.0


def latent_loss_all_assembly_69366e7(
    config,
    video_weight,
    video_loss,
    image_weight,
    image_loss,
    mimic_latent_loss,
    mimic_latent_kl_loss,
    mimic_latent_jskl_loss,
    mimic_latent_hellinger_loss,
):
    """69366e7 (four weights) weight read and assembly.

    From ``projects/unicorn/train.py`` L961-966 and L987-990 at
    ``69366e7``: the four weights (MSE 0.1, KL 0.1, JS 0.1, Hellinger
    0.01) are read together and assembled into ``latent_loss_all``
    before the total loss.
    """
    mimic_latent_weight = config.training.get("mimic_latent_loss_weight", 0.1)
    mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    mimic_latent_jskl_weight = config.training.get("mimic_latent_jskl_loss_weight", 0.1)
    mimic_latent_hellinger_weight = config.training.get("mimic_latent_hellinger_loss_weight", 0.01)

    latent_loss_all = mimic_latent_weight * mimic_latent_loss + mimic_latent_kl_weight * mimic_latent_kl_loss + mimic_latent_jskl_weight * mimic_latent_jskl_loss + mimic_latent_hellinger_weight * mimic_latent_hellinger_loss
    total_loss = video_weight * video_loss + image_weight * image_loss + latent_loss_all
    return latent_loss_all, total_loss


def mimicry_measure_logging_69366e7(
    mimic_latent_kl_loss, mimic_latent_jskl_loss, mimic_latent_hellinger_loss, latent_loss_all
):
    """69366e7 measure logging entries.

    From ``projects/unicorn/train.py`` L1009-1015 at ``69366e7``: the
    four mimicry losses enter the metric writer dictionary
    (``loss/latent_kl_loss`` etc.).
    """
    return {
        "loss/latent_kl_loss": mimic_latent_kl_loss,
        "loss/latent_jskl_loss": mimic_latent_jskl_loss,
        "loss/latent_hellinger_loss": mimic_latent_hellinger_loss,
        "loss/latent_loss": latent_loss_all,
    }


# ---------------------------------------------------------------------------
# 04fcb92 "chore: corr. frame latents" (2025-04-27) — the 3/4 pair-count
# cap is restored, the frame-latent VAE round-trip branch
# (``use_kl_frame_latents``: decode the sampled frames to image space
# and re-encode) and the consecutive sampling appear, and the measure
# logging entries come back.
# ---------------------------------------------------------------------------

def mimicry_kl_num_rand_idx_04fcb92(config, step, image_batch_size, video_latent_frames):
    """04fcb92 (3/4 cap) precomputed pair count and random frame indices.

    From ``projects/unicorn/train.py`` L285-287 at ``04fcb92``: the
    pair count / random frame index precomputation with the 3/4 factor.
    """
    if step % config.training.latent_batch_interval == 0 and not config.training.use_same_vae_latents_for_kl_loss:
        kl_num = min(image_batch_size, video_latent_frames) * 3 // 4
        rand_idx_list = random.sample(range(0, video_latent_frames), kl_num - 1)
        return kl_num, rand_idx_list
    return None, None


def mimicry_pair_batch_select_04fcb92(
    config, image_batch_size, image_latents, video_latents, vae_decode, vae_encode
):
    """04fcb92 pair selection (frame latents, consecutive sampling).

    From ``projects/unicorn/train.py`` L907-929 at ``04fcb92``: besides
    the linear / random sampling, ``use_kl_frame_latents`` decodes the
    first ``ceil(kl_num / 4) + 1`` frames to image space and re-encodes
    them as the video side, and ``use_kl_consecutive_sam`` takes the
    first ``kl_num`` frames.

    ``self.*`` mapping: ``vae_decode`` / ``vae_encode`` are the
    trainer's VAE round-trip methods.
    """
    kl_num = min(image_batch_size, video_latents[0].size(0)) * 3 // 4
    image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)

    if config.training.use_kl_frame_latents:
        ceil_tensor = torch.tensor(kl_num / 4.0)
        decoded_num = 1 + torch.ceil(ceil_tensor).int()
        first_video_random_frame_latents_decoded = video_latents[0][:decoded_num]
        first_video_image_space_frames = vae_decode([first_video_random_frame_latents_decoded])[0] # [C, F, H, W]
        frames_list = []
        for idx in range(first_video_image_space_frames.size(1)):
            frames_list.append(first_video_image_space_frames[:, idx:(idx+1), :, :].squeeze(1))
        first_video_encoded_frames_latents = vae_encode(frames_list) 
        first_video_random_frame_latents = torch.cat(first_video_encoded_frames_latents, dim=0)
        first_video_random_frame_latents = first_video_random_frame_latents[:kl_num]
    else:
        if config.training.use_kl_linear_sam:
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
        elif config.training.use_kl_consecutive_sam:
            first_video_random_indices = torch.arange(0, kl_num)
        else:
            first_video_random_indices = torch.randperm(video_latents[0].size(0))[:kl_num]
        first_video_random_frame_latents = video_latents[0][first_video_random_indices]

    return (
        image_latents_concatenate,
        first_video_random_frame_latents,
        first_video_random_indices,
        kl_num,
    )


# ---------------------------------------------------------------------------
# deb77e7 "chore: non dis." (2025-04-28) — the discrete / continuous
# selection for the KL: ``use_discrete_latent_kl_loss`` keeps the inline
# softmax-KL form, otherwise the continuous ``kl_loss`` class is called
# (the inline form is removed at 6a6b6dd). The class construction gains
# the same selection (video_diffusion/train.py L555-563).
# ---------------------------------------------------------------------------

def mimicry_batched_kl_inline_deb77e7(
    config, image_latents_concatenate, first_video_random_frame_latents, kl_loss
):
    """deb77e7 inline / class KL selection.

    From ``projects/unicorn/train.py`` L930-948 at ``deb77e7``: with
    ``use_discrete_latent_kl_loss`` the inline softmax-KL runs,
    otherwise the ``kl_loss`` class instance (the continuous Gaussian
    KL of helper.py) is called on the pair latents.
    """
    if config.training.use_discrete_latent_kl_loss:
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
    else:
        mimic_latent_kl_loss = kl_loss(
            image_latents_concatenate,
            first_video_random_frame_latents
        )
    return mimic_latent_kl_loss


def mimicry_loss_class_construction_deb77e7(config):
    """deb77e7 discrete / continuous class construction.

    From ``projects/video_diffusion/train.py`` L555-563 at
    ``deb77e7``: with ``use_discrete_latent_kl_loss`` the ``*Discrete``
    JS / Hellinger classes are constructed (no discrete KL class yet —
    the KL stays inline, so the original code leaves ``kl_loss``
    unset); otherwise the continuous KL / JS / Hellinger classes are
    constructed.
    """
    if config.training.use_discrete_latent_kl_loss:
        jskl_loss = JensenShannonDivergenceDiscrete_deb77e7()
        hellinger_loss = HellingerDistanceDiscrete_deb77e7()
        return None, jskl_loss, hellinger_loss
    else:
        kl_loss = KLDivergence_deb77e7()
        jskl_loss = JensenShannonDivergence_deb77e7()
        hellinger_loss = HellingerDistance_deb77e7()
        return kl_loss, jskl_loss, hellinger_loss


# ---------------------------------------------------------------------------
# 36a209a "fix: corr. frame latents" (2025-04-28) — the replace bound
# goes back to ``i <=`` and the frame-latent branch is split into the
# linear (decode all frames, sample by index) and consecutive (decode
# the first ``ceil(kl_num / 4) + 1`` frames) methods.
# ---------------------------------------------------------------------------

def mimicry_latent_text_emb_replace_36a209a(
    config,
    step,
    sample,
    sample_index,
    video_batch,
    video_batch_size,
    image_batch_size,
    rand_idx_list,
):
    """36a209a (replace bound) latent / caption replacement.

    From ``projects/unicorn/train.py`` L289-303 at ``36a209a``: the
    per-sample replacement with the bound corrected back to
    ``sample_index <= video_batch_size + min(image_batch_size, F)``.
    """
    if (step % config.training.latent_batch_interval == 0 and (
        config.training.use_latent_kl_loss and 
        sample_index <= video_batch_size + min(image_batch_size, video_batch[0]["latent"].size(0))
        )) or (
        step % config.training.latent_batch_interval == 1 and 
        config.training.use_latent_loss):
        if not config.training.use_same_vae_latents_for_kl_loss:
            if sample_index == video_batch_size:
                sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
            else:
                rand_idx = rand_idx_list[sample_index-video_batch_size-1]
                sample["latent"] = video_batch[0]["latent"][rand_idx:rand_idx+1] # image latent <- video frame latent
        else:
            sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
        if config.training.use_image_caption_all_images_for_kl_loss:
            sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
        else:
            if sample_index == video_batch_size:
                sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
            else:
                sample["text_emb"] = video_batch[0]["full_text_emb"]
    return sample


def mimicry_pair_batch_select_36a209a(
    config, image_batch_size, image_latents, video_latents, vae_decode, vae_encode
):
    """36a209a pair selection (frame-latent sampling methods).

    From ``projects/unicorn/train.py`` L911-932 at ``36a209a``: the
    frame-latent branch of 04fcb92 is split into the linear method
    (decode the whole video, pick frames by index) and the consecutive
    method (decode only the first ``ceil(kl_num / 4) + 1`` frames);
    other sampling switches raise ``ValueError``.

    ``self.*`` mapping: ``vae_decode`` / ``vae_encode`` are the
    trainer's VAE round-trip methods.
    """
    kl_num = min(image_batch_size, video_latents[0].size(0)) * 3 // 4
    image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)

    if config.training.use_kl_frame_latents:
        if config.training.use_kl_linear_sam:
            first_video_random_frame_latents_decoded = video_latents[0]
            first_video_image_space_frames = vae_decode([first_video_random_frame_latents_decoded])[0] # [C, F, H, W]
            frames_list = []
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
            for idx in first_video_random_indices:
                frames_list.append(first_video_image_space_frames[:, idx:(idx+1), :, :].squeeze(1))
        elif config.training.use_kl_consecutive_sam:
            ceil_tensor = torch.tensor(kl_num / 4.0)
            decoded_num = 1 + torch.ceil(ceil_tensor).int()
            first_video_random_frame_latents_decoded = video_latents[0][:decoded_num]
            first_video_image_space_frames = vae_decode([first_video_random_frame_latents_decoded])[0] # [C, F, H, W]
            frames_list = []
            for idx in range(first_video_image_space_frames.size(1)):
                frames_list.append(first_video_image_space_frames[:, idx:(idx+1), :, :].squeeze(1))
        else:
            raise ValueError(f'Unknown sample method')
        first_video_encoded_frames_latents = vae_encode(frames_list) 
        first_video_random_frame_latents = torch.cat(first_video_encoded_frames_latents, dim=0)
        first_video_random_frame_latents = first_video_random_frame_latents[:kl_num]
    else:
        if config.training.use_kl_linear_sam:
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
        elif config.training.use_kl_consecutive_sam:
            first_video_random_indices = torch.arange(0, kl_num)
        else:
            first_video_random_indices = torch.randperm(video_latents[0].size(0))[:kl_num]
        first_video_random_frame_latents = video_latents[0][first_video_random_indices]

    return (
        image_latents_concatenate,
        first_video_random_frame_latents,
        first_video_random_indices,
        kl_num,
    )

# ---------------------------------------------------------------------------
# e627d8c "chore: not use diffus. loss" (2025-04-29) — the
# flow-matching-loss exclusion (paper §C.15: the mimicry pairs no longer
# contribute to the flow matching objective).
# ---------------------------------------------------------------------------

def exclude_mimicry_pairs_from_flow_matching_loss(
    config,
    video_batch_loss,
    image_batch_loss,
    video_sample_losses,
    video_latents,
    kl_num,
    first_video_random_indices,
    world_video_batch_size,
    world_image_batch_size,
    world_size,
):
    """Exclude the mimicry pairs from the flow matching loss (paper §C.15).

    Paper §C.15 (exclusion of the flow matching loss for the
    modality mimicry pairs). The per-sample flow matching loss of the
    first video sample keeps only the frames that were not selected as
    mimicry pairs (linear sampling: a boolean mask over
    ``first_video_random_indices``; consecutive sampling: the ``kl_num:``
    tail), and the image loss keeps only the samples after ``kl_num``, so
    the mimicry pairs do not contribute to the flow matching objective.
    Introduced at commit ``e627d8c`` "chore: not use diffus. loss"
    (2025-04-29); at the line at ``76c7f8c`` it is
    additionally guarded by
    ``not config.training.use_kl_paired_image_video_diffusion_loss``.
    """
    video_remain_batch_loss = video_batch_loss.clone()
    if config.training.use_kl_linear_sam:
        all_indices = torch.arange(video_latents[0].size(0))
        mask = torch.ones_like(all_indices, dtype=torch.bool)
        mask[first_video_random_indices] = False
        remaining_indices = all_indices[mask]
        video_remain_batch_loss[0] = torch.tensor(video_sample_losses[0][remaining_indices].mean())
    elif config.training.use_kl_consecutive_sam:
        video_remain_batch_loss[0] = torch.tensor(video_sample_losses[0][kl_num:].mean())
    else:
        raise ValueError(f'Unknown sample method')
    image_remain_batch_loss = image_batch_loss[kl_num:]
    video_loss = (
        video_remain_batch_loss.sum()
        .div(world_video_batch_size / world_size)
        .nan_to_num()
        .clamp(0.0, 5.0)
    )
    image_loss = (
        image_remain_batch_loss.sum()
        .div((world_image_batch_size - kl_num * world_size) / world_size)
        .nan_to_num()
        .clamp(0.0, 100.0)
    )
    return video_loss, image_loss


# ---------------------------------------------------------------------------
# 6a6b6dd "fix: clamp" (2025-05-02) — the inline discrete KL form of
# deb77e7 is removed: the KL always runs through the ``kl_loss`` class
# (the Lavan / Violet classes of helper.py). The construction switches
# to the Lavan classes (video_diffusion/train.py).
# ---------------------------------------------------------------------------

def mimicry_measure_kl_6a6b6dd(image_latents_concatenate, first_video_random_frame_latents, kl_loss):
    """6a6b6dd class-based KL (inline form removed).

    From ``projects/unicorn/train.py`` L941-946 at ``6a6b6dd``: the
    deb77e7 ``use_discrete_latent_kl_loss`` inline branch is deleted;
    the KL is the ``kl_loss`` class call only.
    """
    mimic_latent_kl_loss = kl_loss(
        image_latents_concatenate,
        first_video_random_frame_latents
    )
    return mimic_latent_kl_loss


def mimicry_loss_class_construction_6a6b6dd(config):
    """6a6b6dd Lavan class construction.

    From ``projects/video_diffusion/train.py`` L557-565 at
    ``6a6b6dd``: the discrete selection constructs the Lavan classes
    (the ``*Discrete`` names are renamed at the helper), including the
    ``KLDivergenceLavan`` KL class; otherwise the continuous classes.
    """
    if config.training.use_discrete_latent_kl_loss:
        kl_loss = KLDivergenceLavan_6a6b6dd()
        jskl_loss = JensenShannonDivergenceLavan_6a6b6dd()
        hellinger_loss = HellingerDistanceLavan_6a6b6dd()
    else:
        kl_loss = KLDivergence_e08c5b7()
        jskl_loss = JensenShannonDivergence_e08c5b7()
        hellinger_loss = HellingerDistance_e08c5b7()
    return kl_loss, jskl_loss, hellinger_loss


# ---------------------------------------------------------------------------
# 1a80a61 "fix: false" (2025-05-02) — the replace gate covers all three
# measure switches, and the KL class call moves out of the pair-selection
# block under its own ``use_latent_kl_loss`` gate.
# ---------------------------------------------------------------------------

def mimicry_latent_text_emb_replace_1a80a61(
    config,
    step,
    sample,
    sample_index,
    video_batch,
    video_batch_size,
    image_batch_size,
    rand_idx_list,
):
    """1a80a61 (three switches) latent / caption replacement.

    From ``projects/unicorn/train.py`` L289-303 at ``1a80a61``: the
    batched-measure gate covers ``use_latent_kl_loss`` /
    ``use_jskl_loss`` / ``use_hellinger_loss``.
    """
    if (step % config.training.latent_batch_interval == 0 and (
        (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and
        sample_index <= video_batch_size + min(image_batch_size, video_batch[0]["latent"].size(0)) * 3 // 4
        )) or (
        step % config.training.latent_batch_interval == 1 and 
        config.training.use_latent_loss):
        if not config.training.use_same_vae_latents_for_kl_loss:
            if sample_index == video_batch_size:
                sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
            else:
                rand_idx = rand_idx_list[sample_index-video_batch_size-1]
                sample["latent"] = video_batch[0]["latent"][rand_idx:rand_idx+1] # image latent <- video frame latent
        else:
            sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
        if config.training.use_image_caption_all_images_for_kl_loss:
            sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
        else:
            if sample_index == video_batch_size:
                sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
            else:
                sample["text_emb"] = video_batch[0]["full_text_emb"]
    return sample


def mimicry_measure_losses_1a80a61(
    config,
    step,
    kl_loss,
    jskl_loss,
    hellinger_loss,
    image_latents_concatenate,
    first_video_random_frame_latents,
):
    """1a80a61 batched measures (KL gate moved out).

    From ``projects/unicorn/train.py`` L940-956 at ``1a80a61``: the KL
    class call sits under its own ``use_latent_kl_loss`` gate after the
    pair selection, the JS / Hellinger calls under theirs.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and \
    step % config.training.latent_batch_interval == 0:
        if config.training.use_latent_kl_loss:
            mimic_latent_kl_loss = kl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    return mimic_latent_kl_loss, mimic_latent_jskl_loss, mimic_latent_hellinger_loss


# ---------------------------------------------------------------------------
# 46dcf96 "fix: ent." (2025-05-05) — the KL class returns the
# ``(loss, domination)`` pair and receives the training step (Violet's
# temperature schedule); the domination ratio enters the logging. The
# construction gains the Lavan / Violet choice.
# ---------------------------------------------------------------------------

def mimicry_measure_losses_46dcf96(
    config,
    step,
    kl_loss,
    jskl_loss,
    hellinger_loss,
    image_latents_concatenate,
    first_video_random_frame_latents,
):
    """46dcf96 batched measures (KL pair with the step).

    From ``projects/unicorn/train.py`` L941-953 at ``46dcf96``: the KL
    class call unpacks ``(mimic_latent_kl_loss, domination)`` and passes
    the training step; the JS / Hellinger calls are unchanged.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0
    domination = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and \
    step % config.training.latent_batch_interval == 0:
        if config.training.use_latent_kl_loss:
            mimic_latent_kl_loss, domination = kl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents,
                step
            )

        if config.training.use_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    return mimic_latent_kl_loss, mimic_latent_jskl_loss, mimic_latent_hellinger_loss, domination


def mimicry_loss_class_construction_46dcf96(config):
    """46dcf96 Lavan / Violet construction.

    From ``projects/video_diffusion/train.py`` L557-572 at
    ``46dcf96``: under ``use_discrete_latent_kl_loss`` the KL class is
    ``KLDivergenceLavan`` or ``KLDivergenceViolet`` (the
    ``use_Lavan`` choice, with the temperature / entropy arguments);
    otherwise the continuous classes.
    """
    if config.training.use_discrete_latent_kl_loss:
        if config.training.use_Lavan:
            kl_loss = KLDivergenceLavan_46dcf96()
        else:
            kl_loss = KLDivergenceViolet_46dcf96(
                use_temperature=config.training.use_temp,
                use_entropy=config.training.use_entropy,
                init_temp=config.training.init_temp,
                final_temp=config.training.final_temp,
                base_kl_weight=config.training.mimic_latent_kl_loss_weight,
                entropy_weight=config.training.entropy_weight,
                domination=config.training.domination,
                )
        jskl_loss = JensenShannonDivergenceLavan_8ec7f88()
        hellinger_loss = HellingerDistanceLavan_8ec7f88()
    else:
        kl_loss = KLDivergence_e08c5b7()
        jskl_loss = JensenShannonDivergence_e08c5b7()
        hellinger_loss = HellingerDistance_e08c5b7()
    return kl_loss, jskl_loss, hellinger_loss


# ---------------------------------------------------------------------------
# e9246a0 "chore: lavan normalization" (2025-05-07) — the construction
# passes ``use_normalize`` into the Lavan classes and the Violet
# schedule arguments (``temp_schedule_method`` / ``temp_schedule_steps``).
# ---------------------------------------------------------------------------

def mimicry_loss_class_construction_e9246a0(config):
    """e9246a0 (normalization, schedule arguments) construction.

    From ``projects/video_diffusion/train.py`` L558-580 at
    ``e9246a0``: the Lavan classes receive ``use_normalize`` (and the
    KL Lavan the ``domination`` monitor), and Violet receives the
    ``temp_schedule_method`` / ``temp_schedule_steps`` arguments.
    """
    if config.training.use_discrete_latent_kl_loss:
        if config.training.use_Lavan:
            kl_loss = KLDivergenceLavan_e9246a0(
                use_normalize=config.training.use_normalize,
                domination=config.training.domination,
                )
        else:
            kl_loss = KLDivergenceViolet_ee2342a(
                use_temperature=config.training.use_temp,
                use_entropy=config.training.use_entropy,
                init_temp=config.training.init_temp,
                final_temp=config.training.final_temp,
                temp_schedule_method=config.training.temp_schedule_method,
                temp_schedule_steps=config.training.temp_schedule_steps,
                base_kl_weight=config.training.mimic_latent_kl_loss_weight,
                entropy_weight=config.training.entropy_weight,
                domination=config.training.domination,
                )
        jskl_loss = JensenShannonDivergenceLavan_e9246a0(use_normalize=config.training.use_normalize)
        hellinger_loss = HellingerDistanceLavan_e9246a0(use_normalize=config.training.use_normalize)
    else:
        kl_loss = KLDivergence_e08c5b7()
        jskl_loss = JensenShannonDivergence_e08c5b7()
        hellinger_loss = HellingerDistance_e08c5b7()
    return kl_loss, jskl_loss, hellinger_loss


# ---------------------------------------------------------------------------
# 1e67fb9 "chore: cont w add weight" (2025-05-07) — the two-stage KL
# weight annealing (first form: a plain linear interpolation from the
# first-stage to the second-stage weight after the annealing steps).
# ---------------------------------------------------------------------------

def mimicry_anneal_kl_weight_1e67fb9(config, step):
    """1e67fb9 KL weight annealing (first linear form).

    From ``projects/unicorn/train.py`` L1011-1019 at ``1e67fb9``:
    before ``anneal_mimic_latent_loss_steps`` the KL weight is
    ``mimic_latent_kl_loss_weight`` (default 0.1); afterwards it is the
    plain linear interpolation between
    ``mimic_latent_kl_loss_weight`` and
    ``mimic_latent_kl_loss_weight_second_stage`` (default 0.8).
    """
    if not config.training.use_anneal_mimic_latent_loss or step <= config.training.get("anneal_mimic_latent_loss_steps", 65000):
        mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    else:
        anneal_start_steps = config.training.get("anneal_mimic_latent_loss_steps", 65000)
        mimic_latent_kl_weight =  config.training.get("mimic_latent_kl_loss_weight", 0.1) * (1 - (step - anneal_start_steps) / (config.training.steps - anneal_start_steps)) + config.training.get("mimic_latent_kl_loss_weight_second_stage", 0.8) * ((step - anneal_start_steps) / (config.training.steps - anneal_start_steps))
    return mimic_latent_kl_weight


# ---------------------------------------------------------------------------
# 3ffb8cd "fix: cont w add weight" (2025-05-07) — the annealing is
# rewritten: separate initial / final weights, clamped progress, linear
# or cosine method.
# ---------------------------------------------------------------------------

def mimicry_anneal_kl_weight_3ffb8cd(config, step):
    """3ffb8cd KL weight annealing (linear / cosine, clamped).

    From ``projects/unicorn/train.py`` L1013-1026 at ``3ffb8cd``: the
    annealed phase reads ``initial_weight`` (default 0.05) and
    ``final_weight`` (default 0.8), clamps the progress into [0, 1] and
    follows ``anneal_mimic_latent_loss_method`` (linear or cosine).
    """
    if not config.training.use_anneal_mimic_latent_loss or step <= config.training.get("anneal_mimic_latent_loss_steps", 65000):
        mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    else:
        anneal_start_steps = config.training.get("anneal_mimic_latent_loss_steps", 65000)
        initial_weight = config.training.get("mimic_latent_kl_loss_weight", 0.05)
        final_weight = config.training.get("mimic_latent_kl_loss_weight_second_stage", 0.8)
        total_steps = config.training.steps - anneal_start_steps
        progress = torch.clamp((step - anneal_start_steps) / max(total_steps, 1), 0.0, 1.0)
        if config.training.anneal_mimic_latent_loss_method == "linear":
            mimic_latent_kl_weight = initial_weight + (final_weight - initial_weight) * progress
        elif config.training.anneal_mimic_latent_loss_method == "cosine":
            blend = (1 - torch.cos(torch.pi * progress)) / 2 
            mimic_latent_kl_weight = initial_weight * (1 - blend) + final_weight * blend
    return mimic_latent_kl_weight


# ---------------------------------------------------------------------------
# f5875bf "fix: cont w add weight" (2025-05-07) — the progress is
# converted to a plain float (tensor clamp inlined into the two-step
# form used by the cosine branch).
# ---------------------------------------------------------------------------

def mimicry_anneal_kl_weight_f5875bf(config, step):
    """f5875bf KL weight annealing (float progress).

    From ``projects/unicorn/train.py`` L1013-1026 at ``f5875bf``: the
    3ffb8cd form with
    ``progress = (step - anneal_start_steps) / max(total_steps, 1)``
    clamped into [0, 1] as a Python float.
    """
    if not config.training.use_anneal_mimic_latent_loss or step <= config.training.get("anneal_mimic_latent_loss_steps", 65000):
        mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    else:
        anneal_start_steps = config.training.get("anneal_mimic_latent_loss_steps", 65000)
        initial_weight = config.training.get("mimic_latent_kl_loss_weight", 0.05)
        final_weight = config.training.get("mimic_latent_kl_loss_weight_second_stage", 0.8)
        total_steps = config.training.steps - anneal_start_steps
        progress = (step - anneal_start_steps) / max(total_steps, 1)
        progress = torch.clamp(torch.tensor(progress), 0.0, 1.0).item()
        if config.training.anneal_mimic_latent_loss_method == "linear":
            mimic_latent_kl_weight = initial_weight + (final_weight - initial_weight) * progress
        elif config.training.anneal_mimic_latent_loss_method == "cosine":
            blend = (1 - torch.cos(torch.pi * torch.tensor(progress))) / 2 
            mimic_latent_kl_weight = initial_weight * (1 - blend) + final_weight * blend
    return mimic_latent_kl_weight


# ---------------------------------------------------------------------------
# 806e1c7 "fix: cont w add weight" (2025-05-07) — the cosine blend is
# interpolated in the ``initial + (final - initial) * blend`` form; the
# final annealing form (kept by every later commit).
# ---------------------------------------------------------------------------

def anneal_mimic_latent_kl_weight(config, step):
    """Anneal the mimic KL weight (paper §C.15 extreme settings).

    Before ``anneal_mimic_latent_loss_steps`` the KL weight is
    ``mimic_latent_kl_loss_weight`` (default 0.1); afterwards it is
    annealed from ``mimic_latent_kl_loss_weight`` (default 0.05) to
    ``mimic_latent_kl_loss_weight_second_stage`` (default 0.8) with a
    linear or cosine schedule.
    """
    if not config.training.use_anneal_mimic_latent_loss or step <= config.training.get("anneal_mimic_latent_loss_steps", 65000):
        mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    else:
        anneal_start_steps = config.training.get("anneal_mimic_latent_loss_steps", 65000)
        initial_weight = config.training.get("mimic_latent_kl_loss_weight", 0.05)
        final_weight = config.training.get("mimic_latent_kl_loss_weight_second_stage", 0.8)
        total_steps = config.training.steps - anneal_start_steps
        progress = (step - anneal_start_steps) / max(total_steps, 1)
        progress = torch.clamp(torch.tensor(progress), 0.0, 1.0).item()
        if config.training.anneal_mimic_latent_loss_method == "linear":
            mimic_latent_kl_weight = initial_weight + (final_weight - initial_weight) * progress
        elif config.training.anneal_mimic_latent_loss_method == "cosine":
            blend = (1 - torch.cos(torch.pi * torch.tensor(progress))) / 2
            mimic_latent_kl_weight = initial_weight + (final_weight - initial_weight) * blend
    return mimic_latent_kl_weight


# ---------------------------------------------------------------------------
# f848390 "chore: lavan regular." (2025-05-08) — the max-logit
# regularization arguments enter the KL Lavan construction.
# ---------------------------------------------------------------------------

def mimicry_loss_class_construction_f848390(config):
    """f848390 (max-logit regularization) construction.

    From ``projects/video_diffusion/train.py`` L561-565 at
    ``f848390``: the KL Lavan construction gains
    ``use_regularization`` / ``reg_lambda``.
    """
    if config.training.use_discrete_latent_kl_loss:
        if config.training.use_Lavan:
            kl_loss = KLDivergenceLavan_f848390(
                use_normalize=config.training.use_normalize,
                domination=config.training.domination,
                use_regularization=config.training.use_regularization,
                reg_lambda=config.training.reg_lambda,
                )
        else:
            kl_loss = KLDivergenceViolet_ee2342a(
                use_temperature=config.training.use_temp,
                use_entropy=config.training.use_entropy,
                init_temp=config.training.init_temp,
                final_temp=config.training.final_temp,
                temp_schedule_method=config.training.temp_schedule_method,
                temp_schedule_steps=config.training.temp_schedule_steps,
                base_kl_weight=config.training.mimic_latent_kl_loss_weight,
                entropy_weight=config.training.entropy_weight,
                domination=config.training.domination,
                )
        jskl_loss = JensenShannonDivergenceLavan_e9246a0(use_normalize=config.training.use_normalize)
        hellinger_loss = HellingerDistanceLavan_e9246a0(use_normalize=config.training.use_normalize)
    else:
        kl_loss = KLDivergence_e08c5b7()
        jskl_loss = JensenShannonDivergence_e08c5b7()
        hellinger_loss = HellingerDistance_e08c5b7()
    return kl_loss, jskl_loss, hellinger_loss

# ---------------------------------------------------------------------------
# 7692969 "fix: not effect on y" (2025-05-10) — the KL class returns
# the ``(kl, regular, domination)`` triple (the y-side regularization
# was removed in helper.py), and the assembly folds the regularization
# term in with the KL weight.
# ---------------------------------------------------------------------------

def mimicry_measure_losses_7692969(
    config,
    step,
    kl_loss,
    jskl_loss,
    hellinger_loss,
    image_latents_concatenate,
    first_video_random_frame_latents,
):
    """7692969 batched measures (KL triple).

    From ``projects/unicorn/train.py`` L898-903 and L942-952 at
    ``7692969``: the KL class call unpacks
    ``(kl, regular, domination)``; the JS / Hellinger calls are
    unchanged.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_kl_regular_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0
    domination = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and \
    step % config.training.latent_batch_interval == 0:
        if config.training.use_latent_kl_loss:
            mimic_latent_kl_loss, mimic_latent_kl_regular_loss, domination = kl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents,
                step
            )

        if config.training.use_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    return (
        mimic_latent_kl_loss,
        mimic_latent_kl_regular_loss,
        mimic_latent_jskl_loss,
        mimic_latent_hellinger_loss,
        domination,
    )


def latent_loss_all_assembly_7692969(
    mimic_latent_weight,
    mimic_latent_loss,
    mimic_latent_kl_weight,
    mimic_latent_kl_loss,
    mimic_latent_kl_regular_loss,
    mimic_latent_jskl_weight,
    mimic_latent_jskl_loss,
    mimic_latent_hellinger_weight,
    mimic_latent_hellinger_loss,
):
    """7692969 assembly with the regularization term.

    From ``projects/unicorn/train.py`` L1078 at ``7692969``: the
    logit-input regularization term is folded into ``latent_loss_all``
    with the KL weight.
    """
    latent_loss_all = mimic_latent_weight * mimic_latent_loss + mimic_latent_kl_weight * mimic_latent_kl_loss + mimic_latent_kl_weight * mimic_latent_kl_regular_loss + mimic_latent_jskl_weight * mimic_latent_jskl_loss + mimic_latent_hellinger_weight * mimic_latent_hellinger_loss
    return latent_loss_all


# ---------------------------------------------------------------------------
# be892f0 "fix: loss/domination" (2025-05-12) — the ``domination``
# monitor is initialized to 0.0 before the gate (so the logging entry
# exists on every step); the helper reaches its be892f0 form (see
# helper.py).
# ---------------------------------------------------------------------------

def mimicry_measure_losses_be892f0(
    config,
    step,
    kl_loss,
    jskl_loss,
    hellinger_loss,
    image_latents_concatenate,
    first_video_random_frame_latents,
):
    """be892f0 batched measures (domination default).

    From ``projects/unicorn/train.py`` L896-903 at ``be892f0``: the
    7692969 form with ``domination = 0.0`` initialized before the gate.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_kl_regular_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0
    mimic_latent_loss = 0.0
    domination = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and \
    step % config.training.latent_batch_interval == 0:
        if config.training.use_latent_kl_loss:
            mimic_latent_kl_loss, mimic_latent_kl_regular_loss, domination = kl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents,
                step
            )

        if config.training.use_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    return (
        mimic_latent_kl_loss,
        mimic_latent_kl_regular_loss,
        mimic_latent_jskl_loss,
        mimic_latent_hellinger_loss,
        domination,
    )


# ---------------------------------------------------------------------------
# 76c7f8c "chore: only concat first frame latents" (2025-05-12) — the
# line at 76c7f8c: the ``use_kl_first_frame_repeat`` pair selection
# and the final assembly / construction forms (the helper is identical
# to be892f0).
# ---------------------------------------------------------------------------

def mimicry_kl_num_rand_idx_76c7f8c(config, step, image_batch_size, video_latent_frames):
    """76c7f8c precomputed pair count and random frame indices.

    From ``projects/unicorn/train.py`` L285-287: on the batched step,
    unless the paired latents reuse the VAE latents directly
    (``use_same_vae_latents_for_kl_loss``), the pair count and the
    ``kl_num - 1`` random frame indices consumed by the replace loop
    are precomputed. Returns ``(None, None)`` off the batched step.
    """
    if step % config.training.latent_batch_interval == 0 and not config.training.use_same_vae_latents_for_kl_loss:
        kl_num = min(image_batch_size, video_latent_frames) * 3 // 4
        rand_idx_list = random.sample(range(0, video_latent_frames), kl_num - 1)
        return kl_num, rand_idx_list
    return None, None


def mimicry_latent_text_emb_replace_76c7f8c(
    config,
    step,
    sample,
    sample_index,
    video_batch,
    video_batch_size,
    image_batch_size,
    rand_idx_list,
):
    """76c7f8c per-sample latent / caption replacement.

    From ``projects/unicorn/train.py`` L289-311 (the loop body, guarded
    by the caller's ``not isinstance(sample["text_emb"], list)``). On
    the batched-measure step the first ``kl_num`` T2I samples take a
    video frame latent — the first frame for the first image sample and
    the precomputed ``rand_idx_list`` frames for the rest, or the first
    frame for all under ``use_same_vae_latents_for_kl_loss``; on the
    batched-MSE step all T2I samples take the first frame. The caption
    is the first-frame caption for the first image sample (or for all
    under ``use_image_caption_all_images_for_kl_loss``) and the merged
    ``full_text_emb`` for the rest.

    ``self.*`` mapping: ``sample_index`` is the index in ``total_batch``.
    """
    if (step % config.training.latent_batch_interval == 0 and (
        (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and
        sample_index < video_batch_size + min(image_batch_size, video_batch[0]["latent"].size(0)) * 3 // 4
        )) or (
        step % config.training.latent_batch_interval == 1 and 
        config.training.use_latent_loss):
        if not config.training.use_same_vae_latents_for_kl_loss:
            if sample_index == video_batch_size:
                sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
            else:
                rand_idx = rand_idx_list[sample_index-video_batch_size-1]
                sample["latent"] = video_batch[0]["latent"][rand_idx:rand_idx+1] # image latent <- video frame latent
        else:
            sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
        if config.training.use_image_caption_all_images_for_kl_loss:
            sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
        else:
            if sample_index == video_batch_size:
                sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
            else:
                sample["text_emb"] = video_batch[0]["full_text_emb"]
    return sample


def mimicry_merge_first_video_caption_76c7f8c(config, step, video_batch, text_encoder):
    """76c7f8c merged first-video caption.

    From ``projects/unicorn/train.py`` L595-605: on the batched step
    (unless every image sample uses the first-frame caption), the first
    video's image and video captions are concatenated and re-encoded
    into ``video_batch[0]["full_text_emb"]``, which the replace loop
    assigns to the non-first image samples.

    ``self.*`` mapping: ``text_encoder`` = ``self.text_encoder`` (its
    outputs expose ``masks`` / ``embeddings``).
    """
    if config.training.use_latent_kl_loss and step % config.training.latent_batch_interval == 0 and not config.training.use_image_caption_all_images_for_kl_loss:
        image_text = video_batch[0]["online_caption"][0]  
        video_text = video_batch[0]["online_caption"][1]   
        merged_text = f"{image_text}{video_text}"
        merged_caption = [merged_text]
        encoder_outputs = text_encoder(merged_caption)
        masks = encoder_outputs.masks
        embeddings = encoder_outputs.embeddings  
        token_lens = [mask.nonzero().shape[0] for mask in masks]
        video_batch[0]["full_text_emb"] = embeddings[0][:token_lens[0]]
    return video_batch


def mimicry_pair_batch_select_76c7f8c(
    config, image_batch_size, image_latents, video_latents, vae_decode, vae_encode
):
    """76c7f8c pair selection with the frame-latent branches.

    From ``projects/unicorn/train.py`` L911-947: besides the linear /
    consecutive / random-permutation sampling of the add-dim exploration,
    the exploration adds the ``use_kl_frame_latents`` branch
    (decode the sampled frames to image space and re-encode them) and
    the ``use_kl_first_frame_repeat`` branch (repeat the first frame).
    (Under ``use_kl_first_frame_repeat`` the
    ``first_video_random_indices`` variable is left undefined, as in the
    original code.)

    ``self.*`` mapping: ``vae_decode`` / ``vae_encode`` are the
    trainer's VAE round-trip methods.
    """
    kl_num = min(image_batch_size, video_latents[0].size(0)) * 3 // 4
    image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)

    if config.training.use_kl_frame_latents:
        if config.training.use_kl_linear_sam:
            first_video_random_frame_latents_decoded = video_latents[0]
            first_video_image_space_frames = vae_decode([first_video_random_frame_latents_decoded])[0] # [C, F, H, W]
            frames_list = []
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
            for idx in first_video_random_indices:
                frames_list.append(first_video_image_space_frames[:, idx:(idx+1), :, :].squeeze(1))
        elif config.training.use_kl_consecutive_sam:
            ceil_tensor = torch.tensor(kl_num / 4.0)
            decoded_num = 1 + torch.ceil(ceil_tensor).int()
            first_video_random_frame_latents_decoded = video_latents[0][:decoded_num]
            first_video_image_space_frames = vae_decode([first_video_random_frame_latents_decoded])[0] # [C, F, H, W]
            frames_list = []
            for idx in range(first_video_image_space_frames.size(1)):
                frames_list.append(first_video_image_space_frames[:, idx:(idx+1), :, :].squeeze(1))
        else:
            raise ValueError(f'Unknown sample method')
        first_video_encoded_frames_latents = vae_encode(frames_list) 
        first_video_random_frame_latents = torch.cat(first_video_encoded_frames_latents, dim=0)
        first_video_random_frame_latents = first_video_random_frame_latents[:kl_num]
    else:
        if config.training.use_kl_linear_sam:
            first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
        elif config.training.use_kl_consecutive_sam:
            first_video_random_indices = torch.arange(0, kl_num)
        elif config.training.use_kl_first_frame_repeat:  
            first_video_random_frame_latents = video_latents[0][:1].repeat(kl_num, 1, 1, 1)
        else:
            first_video_random_indices = torch.randperm(video_latents[0].size(0))[:kl_num]
        if not config.training.use_kl_first_frame_repeat:
            first_video_random_frame_latents = video_latents[0][first_video_random_indices]

    return (
        image_latents_concatenate,
        first_video_random_frame_latents,
        first_video_random_indices,
        kl_num,
    )


def mimicry_loss_class_construction_76c7f8c(config):
    """Construct the mimicry loss classes (exploration, commit ``76c7f8c``).

    From ``projects/video_diffusion/train.py`` L559-584. With
    ``use_discrete_latent_kl_loss`` the discrete classes are
    constructed — ``KLDivergenceLavan`` (``use_Lavan``) or
    ``KLDivergenceViolet`` for the KL and
    ``JensenShannonDivergenceLavan`` / ``HellingerDistanceLavan`` for
    the JS / Hellinger measures; otherwise the continuous classes are
    used. The discrete selection was introduced at ``deb77e7`` "chore:
    non dis." (2025-04-28, with the ``Discrete`` class names), the
    ``Lavan`` naming at ``6a6b6dd`` "fix: clamp" (2025-05-02), the
    Lavan/Violet choice at ``46dcf96`` "fix: ent." (2025-05-05), the
    normalization at ``e9246a0`` "chore: lavan normalization"
    (2025-05-07) and the regularization at ``f848390`` "chore: lavan
    regular." (2025-05-08). The constructed classes are consumed by
    ``mimicry_measure_losses_76c7f8c`` (the class-based KL triple).
    """
    if config.training.use_discrete_latent_kl_loss:
        if config.training.use_Lavan:
            kl_loss = KLDivergenceLavan_be892f0(
                use_normalize=config.training.use_normalize,
                domination=config.training.domination,
                use_regularization=config.training.use_regularization,
                reg_lambda=config.training.reg_lambda,
                )
        else:
            kl_loss = KLDivergenceViolet_be892f0(
                use_temperature=config.training.use_temp,
                use_entropy=config.training.use_entropy,
                init_temp=config.training.init_temp,
                final_temp=config.training.final_temp,
                temp_schedule_method=config.training.temp_schedule_method,
                temp_schedule_steps=config.training.temp_schedule_steps,
                base_kl_weight=config.training.mimic_latent_kl_loss_weight,
                entropy_weight=config.training.entropy_weight,
                domination=config.training.domination,
                )
        jskl_loss = JensenShannonDivergenceLavan_be892f0(use_normalize=config.training.use_normalize)
        hellinger_loss = HellingerDistanceLavan_be892f0(use_normalize=config.training.use_normalize)
    else:
        kl_loss = KLDivergence_be892f0()
        jskl_loss = JensenShannonDivergence_be892f0()
        hellinger_loss = HellingerDistance_be892f0()
    return kl_loss, jskl_loss, hellinger_loss


def mimicry_measure_losses_76c7f8c(
    config,
    step,
    kl_loss,
    jskl_loss,
    hellinger_loss,
    image_latents_concatenate,
    first_video_random_frame_latents,
):
    """76c7f8c batched measures with the class-based KL triple.

    From ``projects/unicorn/train.py`` L898-903 and L950-965 (inside
    the batched gate): the KL class returns the
    ``(kl, logit-regularization, domination)`` triple, and the JS /
    Hellinger classes return single losses. The three switches
    ``use_latent_kl_loss`` / ``use_jskl_loss`` / ``use_hellinger_loss``
    all default to True in the exploration config, so the JS /
    Hellinger losses are active. Off the batched step all five values
    are zero.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_kl_regular_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0
    domination = 0.0

    if (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and \
    step % config.training.latent_batch_interval == 0:
        if config.training.use_latent_kl_loss:
            mimic_latent_kl_loss, mimic_latent_kl_regular_loss, domination = kl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents,
                step
            )

        if config.training.use_jskl_loss:
            mimic_latent_jskl_loss = jskl_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

        if config.training.use_hellinger_loss:
            mimic_latent_hellinger_loss = hellinger_loss(
                image_latents_concatenate,
                first_video_random_frame_latents
            )

    return (
        mimic_latent_kl_loss,
        mimic_latent_kl_regular_loss,
        mimic_latent_jskl_loss,
        mimic_latent_hellinger_loss,
        domination,
    )


def latent_loss_all_assembly_76c7f8c(
    mimic_latent_weight,
    mimic_latent_loss,
    mimic_latent_kl_weight,
    mimic_latent_kl_loss,
    mimic_latent_kl_regular_loss,
    mimic_latent_jskl_weight,
    mimic_latent_jskl_loss,
    mimic_latent_hellinger_weight,
    mimic_latent_hellinger_loss,
):
    """76c7f8c assembly with the regularization term.

    From ``projects/unicorn/train.py`` L1087: the weighted sum of the
    batched MSE, the KL, the logit-input regularization (folded with the
    KL weight), the reverse-JS and the Hellinger losses. (The add-dim
    exploration assembly has no regularization term.)
    """
    latent_loss_all = mimic_latent_weight * mimic_latent_loss + mimic_latent_kl_weight * mimic_latent_kl_loss + mimic_latent_kl_weight * mimic_latent_kl_regular_loss + mimic_latent_jskl_weight * mimic_latent_jskl_loss + mimic_latent_hellinger_weight * mimic_latent_hellinger_loss
    return latent_loss_all

# ---------------------------------------------------------------------------
# cc62ebd "chore: consequent latent" (2025-05-14) — the pair count
# switches from the fixed 3/4 cap to a random replace percentage
# (``replace_percentage = 0.3 + rand * 0.6``) and the consecutive
# sampling appears. (The percentage lives only in this commit; the
# fixed 3/4 cap returns afterwards.)
# ---------------------------------------------------------------------------

def mimicry_latent_text_emb_replace_cc62ebd(
    config, step, total_batch, video_batch, video_batch_size, image_batch_size, replace_percentage
):
    """cc62ebd (replace percentage) latent / caption replacement.

    From ``projects/unicorn/train.py`` L287-295 at ``cc62ebd``: the
    paired count becomes
    ``int(min(image_batch_size, F) * replace_percentage)``.
    """
    for i, sample in enumerate(total_batch):
        if not isinstance(sample["text_emb"], list):
            assert i >= video_batch_size
            if (step % config.training.latent_batch_interval == 0 and (
                config.training.use_latent_kl_loss and 
                i <= video_batch_size + int(min(image_batch_size, video_batch[0]["latent"].size(0)) * replace_percentage)
                )) or (
                step % config.training.latent_batch_interval == 1 and 
                config.training.use_latent_loss):
                sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
                sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
    return total_batch


def diffusion_noise_timestep_noising_cc62ebd(
    config,
    step,
    latents,
    latents_shapes,
    batch_size,
    video_batch_size,
    image_batch_size,
    video_latent_frames,
    replace_percentage,
    training_timesteps,
    timestep_transform,
    get_device,
    schedule,
):
    """Generation branch (generation-mimicry loss): noise/timestep sampling and noising.
    """
    # Diffusion process.
    noises = torch.randn_like(latents)
    timesteps = training_timesteps.sample([batch_size], device=get_device())
    timesteps = timestep_transform(timesteps, latents_shapes)
    if step % config.training.latent_batch_interval == 0 and (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss):
        for num in range(video_batch_size, video_batch_size + int(min(image_batch_size, video_latent_frames) * replace_percentage)):
            timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    if step % config.training.latent_batch_interval == 1 and config.training.use_latent_loss:
        for num in range(video_batch_size, batch_size):
            timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
    latents_noised = schedule.forward(latents, noises, timesteps_repeated)
    if (step % config.training.latent_batch_interval == 0 and (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss)) or \
    (step % config.training.latent_batch_interval == 1 and config.training.use_latent_loss):
        latents_noised_unflatten_lst = unflatten(latents_noised, latents_shapes)
        noises_unflatten_lst = unflatten(noises, latents_shapes)
        if step % config.training.latent_batch_interval == 0:
            for num in range(video_batch_size, video_batch_size + int(min(image_batch_size, video_latent_frames) * replace_percentage)):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        if step % config.training.latent_batch_interval == 1:
            for num in range(video_batch_size, batch_size):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        latents_noised, _ = flatten(latents_noised_unflatten_lst)
        noises, _ = flatten(noises_unflatten_lst)
    return noises, timesteps_repeated, latents_noised


def mimicry_pair_batch_select_cc62ebd(
    config, image_batch_size, image_latents, video_latents, replace_percentage
):
    """cc62ebd pair selection (replace percentage, consecutive).

    From ``projects/unicorn/train.py`` L878-894 at ``cc62ebd``: the
    pair count uses the random replace percentage and the
    ``use_kl_consecutive_sam`` branch (the first ``kl_num`` frames)
    joins the linear / random-except-first sampling.
    """
    kl_num = int(min(image_batch_size, video_latents[0].size(0)) * replace_percentage)
    image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)
    if config.training.use_kl_linear_sam:
        first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
    elif config.training.use_kl_consecutive_sam:
        first_video_random_indices = torch.arange(0, kl_num)
    else:
        if kl_num == 1:
            first_video_random_indices = torch.randint(1, video_latents[0].size(0), (1,))
        else:
            other_indices = torch.randperm(video_latents[0].size(0)-1) + 1  
            other_indices, _ = torch.sort(other_indices[:kl_num-1])
            first_video_random_indices = torch.cat([torch.randint(1, video_latents[0].size(0), (1,)), other_indices])
    first_video_random_frame_latents = video_latents[0][first_video_random_indices]
    return (
        image_latents_concatenate,
        first_video_random_frame_latents,
        first_video_random_indices,
        kl_num,
    )


# ---------------------------------------------------------------------------
# 2a87302 "fix: para." (2025-05-16) — the ``single_pro`` reshaping of
# the inline KL (each (frame, channel) gets its own probability over the
# spatial positions).
# ---------------------------------------------------------------------------

def mimicry_single_pro_reshape_2a87302(image_latents_concatenate, first_video_random_frame_latents):
    """2a87302 single_pro reshaping.

    From ``projects/unicorn/train.py`` L907-914 at ``2a87302``: under
    ``single_pro`` both sides are permuted to
    ``(F, C, H, W)`` and reshaped to ``(F * C, H * W)``, so the softmax
    runs per channel over the spatial positions.
    """
    image_latents_concatenate = image_latents_concatenate.permute(0, 3, 1, 2) 
    image_latents_concatenate = image_latents_concatenate.reshape(-1, image_latents_concatenate.size(2) * image_latents_concatenate.size(3))   

    first_video_random_frame_latents = first_video_random_frame_latents.permute(0, 3, 1, 2) 
    first_video_random_frame_latents = first_video_random_frame_latents.reshape(-1, first_video_random_frame_latents.size(2) * first_video_random_frame_latents.size(3))                                                                         
    return image_latents_concatenate, first_video_random_frame_latents

# ---------------------------------------------------------------------------
# 29d9d64 "chore: add dim." (2025-05-16) — the add-dim reference state.
# The additive-dimension column joins the inline KL (a constant logit
# column of ``add_dim_value`` before the softmax), the class
# construction gains the same options, and the pipeline functions below
# are the reference-state forms (carrying the 2a87302 / 29d9d64
# increments merged, with the fixed 3/4 cap). The batched measures run
# under three switches — ``use_latent_kl_loss`` (the inline KL),
# ``use_jskl_loss`` (the reverse-JS class call) and
# ``use_hellinger_loss`` (the Hellinger class call) — all defaulting to
# True in the config, so the JS / Hellinger losses are
# active here (``mimicry_measure_losses`` below).
# The add-dim strategy is effective in both post-training scenarios —
# starting post-training from scratch and continuing post-training from
# a post-trained model that already exhibits extreme distributions: in
# either case, while keeping the improved photorealism / cinematic
# realism / aesthetics of the images, it avoids (or removes) the
# distribution extreme values and the associated black blocks at the
# image corners.
# ---------------------------------------------------------------------------

def mimicry_add_dim_column_29d9d64(
    config, image_latents_concatenate_view, first_video_random_frame_latents_view
):
    """29d9d64 additive-dimension column (paper §C.15).

    From ``projects/unicorn/train.py`` L915-923 at ``29d9d64``: under
    ``add_dim`` a constant column of value ``add_dim_value`` is
    concatenated to both sides before the softmax (the
    additive-dimension strategy).
    """
    add_dim_value = config.training.add_dim_value
    image_latents_concatenate_view = torch.cat([image_latents_concatenate_view, 
                                                add_dim_value * torch.ones(image_latents_concatenate_view.shape[0], 1, device=image_latents_concatenate_view.device)], dim=1)
    first_video_random_frame_latents_view = torch.cat([first_video_random_frame_latents_view,
                                                        add_dim_value * torch.ones(first_video_random_frame_latents_view.shape[0], 1, device=first_video_random_frame_latents_view.device)], dim=1)
    return image_latents_concatenate_view, first_video_random_frame_latents_view


def mimicry_loss_class_construction(config):
    """Construct the measure classes (paper §C.15 additive dimension).

    From ``projects/video_diffusion/train.py`` L555-556 (the add-dim
    exploration): only the JS / Hellinger classes are
    constructed — the add-dim line's own discrete classes (helper.py
    the add-dim exploration, ``29d9d64``) with the ``single_pro`` and ``add_dim``
    options. No ``kl_loss`` class exists in the add-dim exploration — the KL is
    always evaluated inline by ``mimicry_batched_kl_inline``
    (``use_latent_kl_loss``). The discrete / continuous class selection
    of the exploration at ``76c7f8c`` is
    ``mimicry_loss_class_construction_76c7f8c``.
    """
    jskl_loss = JensenShannonDivergence_29d9d64(single_pro=config.training.single_pro, add_dim=config.training.add_dim, add_dim_value=config.training.add_dim_value) # False, True, 18.0
    hellinger_loss = HellingerDistance_29d9d64(single_pro=config.training.single_pro, add_dim=config.training.add_dim, add_dim_value=config.training.add_dim_value) # False, True, 18.0
    return jskl_loss, hellinger_loss


def mimicry_latent_text_emb_replace(
    config,
    step,
    sample,
    sample_index,
    video_batch,
    video_batch_size,
    image_batch_size,
):
    """Replace a T2I sample's latent and caption with the video first frame.

    From ``projects/unicorn/train.py`` L290-297 (``prepare_input``, the
    per-sample loop body). On the batched-measure step offset
    (``step % latent_batch_interval == 0``, gated by ``use_latent_kl_loss``)
    the first ``kl_num`` T2I samples take the T2V first-frame latent and
    caption; on the batched-MSE step offset
    (``step % latent_batch_interval == 1``, gated by ``use_latent_loss``)
    all T2I samples do. Paper §C.15: the T2I sample is derived from
    the T2V sample's first frame.

    ``self.*`` mapping: ``sample_index`` is the index in ``total_batch``
    (the T2I samples occupy ``video_batch_size`` onwards);
    ``video_batch_size`` = ``len(video_batch)``.
    """
    if (step % config.training.latent_batch_interval == 0 and (
        config.training.use_latent_kl_loss and 
        sample_index <= video_batch_size + min(image_batch_size, video_batch[0]["latent"].size(0)) * 3 // 4
        )) or (
        step % config.training.latent_batch_interval == 1 and 
        config.training.use_latent_loss):
        sample["latent"] = video_batch[0]["latent"][:1] # image latent <- video first frame latent
        sample["text_emb"] = video_batch[0]["text_emb"][0] # image caption <- video first frame caption
    return sample


def diffusion_noise_timestep_noising_29d9d64(
    config,
    step,
    latents,
    latents_shapes,
    batch_size,
    video_batch_size,
    image_batch_size,
    video_latent_frames,
    training_timesteps,
    timestep_transform,
    get_device,
    schedule,
):
    """Generation branch (generation-mimicry loss): noise/timestep sampling and noising.
    """
    # Diffusion process.
    noises = torch.randn_like(latents)
    timesteps = training_timesteps.sample([batch_size], device=get_device())
    if config.training.use_timesteps_transform:
        timesteps = timestep_transform(timesteps, latents_shapes)
    if step % config.training.latent_batch_interval == 0 and (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss):
        for num in range(video_batch_size, video_batch_size + min(image_batch_size, video_latent_frames) * 3 // 4):
            timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    if step % config.training.latent_batch_interval == 1 and config.training.use_latent_loss:
        for num in range(video_batch_size, batch_size):
            timesteps[num] = timesteps[0]  # mimic image timestep <- video timestep
    timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
    latents_noised = schedule.forward(latents, noises, timesteps_repeated)
    if (step % config.training.latent_batch_interval == 0 and (config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss)) or \
    (step % config.training.latent_batch_interval == 1 and config.training.use_latent_loss):
        latents_noised_unflatten_lst = unflatten(latents_noised, latents_shapes)
        noises_unflatten_lst = unflatten(noises, latents_shapes)
        if step % config.training.latent_batch_interval == 0:
            for num in range(video_batch_size, video_batch_size + min(image_batch_size, video_latent_frames) * 3 // 4):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        if step % config.training.latent_batch_interval == 1:
            for num in range(video_batch_size, batch_size):
                latents_noised_unflatten_lst[num] = latents_noised_unflatten_lst[0][:1].clone()  # mimic image noised latent <- video first frame noised latent
                noises_unflatten_lst[num] = noises_unflatten_lst[0][:1].clone()  # mimic image noise <- video first frame noise
        latents_noised, _ = flatten(latents_noised_unflatten_lst)
        noises, _ = flatten(noises_unflatten_lst)
    return noises, timesteps_repeated, latents_noised


def mimicry_dit_forward(
    dit,
    latents_noised_wan_dit_input_reshape,
    timesteps,
    seq_lens_patchify,
    text_embeds_wan_dit_input,
    latents_noised,
    timesteps_repeated,
    convert_from_pred,
    prediction_type,
    get_device_fn,
):
    """The DiT forward and the prediction conversion.

    The exploration used its own shot-level DiT call
    (``vid`` / ``txt`` / ``vid_shape`` / ..., ``projects/unicorn/train.py``
    L853-869). This step is architecture-agnostic, so it is kept in the
    unified Wan2.1 convention of
    ``modality_mimic_generation_loss.dit_model_forward_pred_to_z0``
    (``x`` / ``t`` / ``sample_seqlens`` / ``num_items`` /
    ``sample_task_ids`` / ``context`` under the bf16 autocast), followed
    by the rearrange / flatten and ``schedule.convert_from_pred`` into
    the estimated ``latents_pred`` / ``noises_pred`` that feed the
    batched mimicry measures below.

    ``self.*`` mapping: ``dit`` = ``self.dit``; ``convert_from_pred`` =
    ``self.schedule.convert_from_pred``; ``prediction_type`` =
    ``self.sampler.prediction_type``; ``get_device_fn`` = ``get_device``.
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
                device=get_device_fn(),
            ),
            sample_task_ids=None,
            context=text_embeds_wan_dit_input,
        )
    pred = [rearrange(pred_, "c f h w -> f h w c") for pred_ in pred]
    pred, _ = flatten(pred)

    latents_pred, noises_pred = convert_from_pred(
        pred=pred,
        pred_type=prediction_type,
        x_t=latents_noised,
        t=timesteps_repeated,
    )
    return latents_pred, noises_pred


def mimicry_unflatten_pred(latents_pred, latents_shapes, video_batch_size):
    """Unflatten the estimated latents into the video / image sides.

    From ``projects/unicorn/train.py`` L881-883 (the add-dim exploration, inside the batched measures gate): the packed
    ``latents_pred`` is unflattened per sample
    and split into the T2V latents and the T2I latents that the mimicry
    measures consume.
    """
    total_latents_pred = unflatten(latents_pred, latents_shapes)
    video_latents = total_latents_pred[:video_batch_size]
    image_latents = total_latents_pred[video_batch_size:]
    return total_latents_pred, video_latents, image_latents


def mimicry_pair_batch_select(config, image_batch_size, image_latents, video_latents):
    """Build the batched modality mimicry pairs (paper §C.15).

    From ``projects/unicorn/train.py`` L885-897. The pair count is capped
    at three-quarters of the minimum between the number of T2I samples
    and the number of T2V latent frames:
    ``kl_num = min(image_batch_size, video_latents[0].size(0)) * 3 // 4``.
    The image side concatenates the first ``kl_num`` T2I latents; the
    video side samples ``kl_num`` latent frames of the first T2V sample
    with the strategy selected by the config: linear (``use_kl_linear_sam``,
    linearly spaced indices), consecutive (``use_kl_consecutive_sam``, the
    first ``kl_num`` frames) or random-except-first-frame (a random start
    index in ``[1, F)`` plus sorted random indices).
    """
    kl_num = min(image_batch_size, video_latents[0].size(0)) * 3 // 4
    image_latents_concatenate = torch.cat(image_latents[:kl_num], dim=0)
    if config.training.use_kl_linear_sam:
        first_video_random_indices = torch.linspace(0, video_latents[0].size(0)-1, kl_num).long()
    elif config.training.use_kl_consecutive_sam:
        first_video_random_indices = torch.arange(0, kl_num)
    else:
        if kl_num == 1:
            first_video_random_indices = torch.randint(1, video_latents[0].size(0), (1,))
        else:
            other_indices = torch.randperm(video_latents[0].size(0)-1) + 1  
            other_indices, _ = torch.sort(other_indices[:kl_num-1])
            first_video_random_indices = torch.cat([torch.randint(1, video_latents[0].size(0), (1,)), other_indices])
    first_video_random_frame_latents = video_latents[0][first_video_random_indices]
    return (
        image_latents_concatenate,
        first_video_random_frame_latents,
        first_video_random_indices,
        kl_num,
    )


def mimicry_batched_kl_inline(config, image_latents_concatenate, first_video_random_frame_latents):
    """The inline batched softmax-KL on the mimicry pairs.

    From ``projects/unicorn/train.py`` L898-932. Optional channel removal
    (``remove_channel`` drops the channel at index 6), the ``single_pro``
    permutation into a single probability over the spatial dimensions
    (added at ``2a87302`` "fix: para."), and the ``add_dim`` constant
    column (§C.15, added at ``29d9d64``) precede the flattening; the KL
    is then computed between ``log_softmax`` of the image side and
    ``softmax`` of the video side with ``batchmean`` reduction.
    """
    if config.training.remove_channel: # False
        channel_dim = image_latents_concatenate.size(-1)  
        mask = torch.ones(channel_dim, dtype=torch.bool, device=image_latents_concatenate.device)
        mask[6] = False  

        image_latents_concatenate = image_latents_concatenate[..., mask]  
        first_video_random_frame_latents = first_video_random_frame_latents[..., mask]

    if config.training.single_pro: # False
        image_latents_concatenate = image_latents_concatenate.permute(0, 3, 1, 2) 
        image_latents_concatenate = image_latents_concatenate.reshape(-1, image_latents_concatenate.size(2) * image_latents_concatenate.size(3))   

        first_video_random_frame_latents = first_video_random_frame_latents.permute(0, 3, 1, 2) 
        first_video_random_frame_latents = first_video_random_frame_latents.reshape(-1, first_video_random_frame_latents.size(2) * first_video_random_frame_latents.size(3))                                                                         

    image_latents_concatenate_view = image_latents_concatenate.view(
        image_latents_concatenate.size(0), -1
    )
    first_video_random_frame_latents_view = first_video_random_frame_latents.view(
        first_video_random_frame_latents.size(0), -1
    )
    
    if config.training.add_dim: # True
        add_dim_value = config.training.add_dim_value
        image_latents_concatenate_view = torch.cat([image_latents_concatenate_view, 
                                                    add_dim_value * torch.ones(image_latents_concatenate_view.shape[0], 1, device=image_latents_concatenate_view.device)], dim=1)
        first_video_random_frame_latents_view = torch.cat([first_video_random_frame_latents_view,
                                                            add_dim_value * torch.ones(first_video_random_frame_latents_view.shape[0], 1, device=first_video_random_frame_latents_view.device)], dim=1)

    log_prob_image_latents_concatenate = F.log_softmax(image_latents_concatenate_view, dim=-1)
    prob_first_video_random_frame_latents = F.softmax(first_video_random_frame_latents_view, dim=-1)
    mimic_latent_kl_loss = F.kl_div(
        input=log_prob_image_latents_concatenate,
        target=prob_first_video_random_frame_latents,
        reduction="batchmean",
    )
    return mimic_latent_kl_loss


def mimicry_measure_losses(
    config,
    step,
    jskl_loss,
    hellinger_loss,
    image_latents_concatenate,
    first_video_random_frame_latents,
):
    """Evaluate the batched measures on the mimicry pairs (paper §C.15).

    From ``projects/unicorn/train.py`` L873-944, inside the batched
    gate (L877-878: ``(use_latent_kl_loss or use_jskl_loss or
    use_hellinger_loss) and step % latent_batch_interval == 0``; the
    ``mimicry_unflatten_pred`` / ``mimicry_pair_batch_select`` calls
    share the same gate — off the batched step the three losses are
    zero). The three switches ``use_latent_kl_loss`` / ``use_jskl_loss``
    / ``use_hellinger_loss`` all default to True in the exploration
    config, so the JS / Hellinger losses are active: the KL is always
    the inline softmax-KL of ``mimicry_batched_kl_inline`` (the
    ``remove_channel`` / ``single_pro`` pre-processing and the
    ``log_softmax`` / ``kl_div`` form, L899-932); no class-based KL
    exists in the add-dim exploration. The reverse-JS and Hellinger losses are the
    add-dim line's own discrete class instances constructed by
    ``mimicry_loss_class_construction`` (the add-dim helper, with
    ``single_pro`` / ``add_dim``), gated by ``use_jskl_loss`` /
    ``use_hellinger_loss``. All three are computed between the batched
    image latents and the batched video frame latents.
    """
    mimic_latent_kl_loss = 0.0
    mimic_latent_jskl_loss = 0.0
    mimic_latent_hellinger_loss = 0.0

    if not ((config.training.use_latent_kl_loss or config.training.use_jskl_loss or config.training.use_hellinger_loss) and step % config.training.latent_batch_interval == 0):
        return mimic_latent_kl_loss, mimic_latent_jskl_loss, mimic_latent_hellinger_loss

    if config.training.use_latent_kl_loss: # True
        mimic_latent_kl_loss = mimicry_batched_kl_inline(
            config,
            image_latents_concatenate,
            first_video_random_frame_latents,
        )

    if config.training.use_jskl_loss: # True
        mimic_latent_jskl_loss = jskl_loss(
            image_latents_concatenate,
            first_video_random_frame_latents
        )

    if config.training.use_hellinger_loss: # True
        mimic_latent_hellinger_loss = hellinger_loss(
            image_latents_concatenate,
            first_video_random_frame_latents
        )

    return mimic_latent_kl_loss, mimic_latent_jskl_loss, mimic_latent_hellinger_loss

def latent_loss_all_assembly(
    config,
    mimic_latent_weight,
    mimic_latent_loss,
    mimic_latent_kl_loss,
    mimic_latent_jskl_loss,
    mimic_latent_hellinger_loss,
):
    """Assemble the mimic latent loss from all measures (paper §C.15).
    """
    mimic_latent_kl_weight = config.training.get("mimic_latent_kl_loss_weight", 0.1)
    mimic_latent_jskl_weight = config.training.get("mimic_latent_jskl_loss_weight", 0.1)
    mimic_latent_hellinger_weight = config.training.get("mimic_latent_hellinger_loss_weight", 0.01)

    latent_loss_all = mimic_latent_weight * mimic_latent_loss + mimic_latent_kl_weight * mimic_latent_kl_loss + mimic_latent_jskl_weight * mimic_latent_jskl_loss + mimic_latent_hellinger_weight * mimic_latent_hellinger_loss
    return latent_loss_all
