"""Sense Contour Loss Variants (paper §C.13) core code.

The sense contour loss variants: variants of the
editing-region-aware sense contour loss of Sec. 3.4 (paper appendix C.13
"Sense Contour Loss Variants". With the latent editing region
mask M and its complement 1 - M, the flow matching loss is computed inside
the mask and outside the mask separately and summed with different weights:

    L_FM,SC-w = w_in  ||(v_hat_v2v,tar,t - v_v2v,tar,t) * M||_2^2
              + w_out ||(v_hat_v2v,tar,t - v_v2v,tar,t) * (1 - M)||_2^2

with the inside and outside weights set to w_in = 2.0 and w_out = 1.0; a
lighter configuration with both weights set to 0.1 was also experimented
with. In the code the mask M is the ground-truth first frame sense contour
mask of the task 9 samples (the RES / RVOS samples of Sec. 3.4, whose
mask is the sample's ``ori_mask``); the masked estimated clean latents /
noises and the masked ground-truth clean latents / noises are converted
back to the velocity prediction and compared with an MSE per sample.

Extracted from the repository project code
(``projects/wan2_1/train_wan_uive.py``, the ``loss_sense_contour`` block
of the training step, task 9 branch). Both forms are trainer-side only -
no Wan2_1 submodule change belongs to this loss.

* main weighted form, commit ``9cd3622`` (2026-01-04):
  the config weights ``loss_sense_contour_weight`` (default 2.0) and
  ``loss_non_sense_contour_weight`` (default 1.0); for the non-task-9
  samples the inside terms are zeroed while the outside terms keep the
  full latents / noises clone. The training objective line was

    total_loss = mimic_latent_edit_loss
        + attn_mask_outside_loss_weight * attn_mask_outside_loss
        + loss_edit_contour_weight * loss_edit_contour
        + loss_sense_contour_weight * loss_sense_contour.mean()
        + loss_non_sense_contour_weight * loss_non_sense_contour.mean()

* lighter configuration, commit ``38f98c8`` (2026-01-07): the config
  weights ``loss_sense_contour_weight`` (default 0.1) and
  ``loss_sense_contour_outside_weight`` (default 0.1); for the non-task-9
  samples both the inside and the outside terms are zeroed, and each loss
  is averaged over the task 9 samples only (via the
  ``loss_sense_contour_lst`` filter) before the total-loss line:

    total_loss = loss.mean() + mimic_latent_edit_loss
        + attn_mask_outside_loss_weight * attn_mask_outside_loss
        + loss_edit_contour_weight * loss_edit_contour
        + loss_sense_contour_weight * loss_sense_contour
        + loss_sense_contour_outside_weight * loss_sense_contour_outside
"""

from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange

from appendix.utils import flatten, unflatten


# ---------------------------------------------------------------------------
# training-side sample construction for the sense contour loss variants
# (projects/wan2_1/train_wan_uive.py): introduced by f81183e, kept unchanged
# at 9cd3622 and 38f98c8
# ---------------------------------------------------------------------------

def sense_contour_mask_lookup(
    batch,
    get_device,
):
    """Ground-truth sense contour mask collection from the training-step sample loop (commit ``9cd3622``, unchanged at ``38f98c8``).

    Extracted from the training-step sample traversal of the repository
    project code (``projects/wan2_1/train_wan_uive.py``), commit
    ``9cd3622``: for each sample whose task id is 9 the ground-truth first
    frame sense contour mask ``ori_mask`` is moved to the training device
    with ``get_device()`` and stored at the sample's index, and the
    per-sample task ids are collected alongside. ``get_device`` comes from
    ``common.distributed``.
    """
    sample_task_ids = []
    gt_sense_contour_mask_lst = [None] * len(batch)
    for i, sample in enumerate(batch):
        if sample["task_id"] == 9:
            gt_sense_contour_mask_lst[i] = sample["ori_mask"].to(device=get_device())
        sample_task_ids.append(sample["task_id"])
    return gt_sense_contour_mask_lst, sample_task_ids


# ---------------------------------------------------------------------------
# training-side loss aggregation, the necessary parts of edit_training_step
# (projects/wan2_1/train_wan_uive.py, loss_sense_contour block): 9cd3622
# (w_in = 2.0 / w_out = 1.0) and 38f98c8 (both 0.1) are the two paper
# configurations
# ---------------------------------------------------------------------------

def sense_contour_loss_weighted_9cd3622(
    self,
    step: int,
    *,
    latents: Tensor,
    item_latents_shapes: Tensor,
    latents_noised: Tensor,
    noises: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    timesteps: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    seq_lens: Tensor,
    target_seqlens: Tensor,
    gt_sense_contour_mask_lst: List[Tensor],
    convert_from_pred_fn,
    pred_type_from,
    convert_to_pred_fn,
    pred_type,
    loss_sense_contour_weight: float,
    loss_non_sense_contour_weight: float,
    **kwargs,
):
    """Main weighted sense contour loss variant (commit ``9cd3622``).

    The necessary parts of ``edit_training_step`` of commit ``9cd3622``,
    kept verbatim: the DiT call - with the unflatten / rearrange preamble,
    the target-position extraction (``target_preds`` / ``target_latents`` /
    ``target_noises`` per sample, ``target_latents_shape``) and the
    ``convert_from_pred`` conversion - and the ``loss_sense_contour`` block
    below. The rest of the training step (the attn-mask-outside loss, the
    mimic blocks, the ``loss_edit_contour`` block and the total-loss line)
    is omitted, and the parameters are reduced accordingly.
    ``self.schedule.convert_from_pred`` / ``self.schedule.convert_to_pred``
    are passed in as ``convert_from_pred_fn`` / ``convert_to_pred_fn`` with
    their ``pred_type`` arguments (``self.sampler.prediction_type`` /
    ``self.config.diffusion.loss.type`` in the commit) as ``pred_type_from``
    / ``pred_type``.

    The ``loss_sense_contour`` block is kept verbatim: the estimated clean
    latents / noises and the ground-truth clean latents / noises are
    unflattened per sample; for the task 9 samples the inside terms are
    multiplied by the ground-truth sense contour mask M and the outside
    terms by the complement 1 - M (for the other samples the inside terms
    are zeroed while the outside terms keep the full clone), both are
    flattened, converted back to the velocity prediction with
    ``convert_to_pred_fn`` and compared with ``F.mse_loss``
    (``reduction="none"``), unflattened and mean-reduced per sample. The
    config weights are ``loss_sense_contour_weight`` (default 2.0) and
    ``loss_non_sense_contour_weight`` (default 1.0); the per-sample mean
    is applied at the total-loss line (``loss_sense_contour.mean()`` /
    ``loss_non_sense_contour.mean()``). Returns ``loss_sense_contour``,
    ``loss_non_sense_contour`` and the weighted sum ``loss``.
    """
    text_embeds = unflatten(text_embeds, text_lens)
    latents_shapes = unflatten(item_latents_shapes, num_items.unsqueeze(-1))
    item_seqlens = item_latents_shapes.prod(-1)
    # noises = unflatten(noises, target_seqlens.unsqueeze(-1))

    latents_noised_item_unflatten = unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]

    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred = self.dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify,
            num_items=num_items,
            sample_task_ids=sample_task_ids,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = flatten(pred)

    # convert
    # extract the outputs at the target positions
    noises = unflatten(noises, seq_lens.unsqueeze(-1))  # by sample

    target_preds = []
    target_latents_noised = []
    target_noises = []

    target_latents = []
    target_latents_shape = []  # each element in the array has shape (3,)
    cum_seqlens = F.pad(torch.cumsum(seq_lens, dim=0), (1, 0)).int()

    for i in range(len(target_seqlens)):
        # for each sample
        start = cum_seqlens[i]
        end = cum_seqlens[i + 1]
        target_seqlen = target_seqlens[i]

        target_preds.append(pred[start:end][-target_seqlen:])
        target_latents_noised.append(latents_noised[start:end][-target_seqlen:])
        target_noises.append(noises[i][-target_seqlen:])

        target_latents.append(latents[start:end][-target_seqlen:])
        target_latents_shape.append(latents_shapes[i][-1])  # the last shot is the target

    target_latents_shape = torch.stack(target_latents_shape, dim=0)  # (num_items, 3)

    target_latents_noised = torch.cat(target_latents_noised, dim=0)
    target_noises = torch.cat(target_noises, dim=0)
    target_latents = torch.cat(target_latents, dim=0)

    target_item_ind = torch.cumsum(num_items, dim=0).int() - 1
    target_timesteps = timesteps[target_item_ind]
    timesteps_repeated = target_timesteps.repeat_interleave(target_seqlens)

    target_preds = torch.cat(target_preds, dim=0)
    target_latents_pred, noises_pred = convert_from_pred_fn(
        pred=target_preds,  # model output
        pred_type=pred_type_from,
        x_t=target_latents_noised,  # noised latent
        t=timesteps_repeated,  # same shape as the flattened pred
    )

    loss_sense_contour = 0.0
    loss_non_sense_contour = 0.0

    if 9 in sample_task_ids:
        target_latents_pred_unflatten = unflatten(target_latents_pred, target_latents_shape)
        noised_pred_unflatten = unflatten(noises_pred, target_latents_shape)
        target_latents_unflatten = unflatten(target_latents, target_latents_shape)
        target_noises_unflatten = unflatten(target_noises, target_latents_shape)

        target_latents_pred_unflatten_non_sense_contour = target_latents_pred_unflatten_sense_contour = target_latents_pred_unflatten.copy()
        noised_pred_unflatten_non_sense_contour  = noised_pred_unflatten_sense_contour = noised_pred_unflatten.copy()
        target_latents_unflatten_non_sense_contour = target_latents_unflatten_sense_contour = target_latents_unflatten.copy()
        target_noises_unflatten_non_sense_contour = target_noises_unflatten_sense_contour = target_noises_unflatten.copy()

        for idx, (latents_pred, noised_pred, target_latent, target_noise, gt_sense_contour_mask, task_id) in enumerate(zip(
            target_latents_pred_unflatten,
            noised_pred_unflatten,
            target_latents_unflatten,
            target_noises_unflatten,
            gt_sense_contour_mask_lst,
            sample_task_ids,
        )):
            if task_id == 9:
                target_latents_pred_unflatten_sense_contour[idx] = latents_pred * gt_sense_contour_mask
                noised_pred_unflatten_sense_contour[idx] = noised_pred * gt_sense_contour_mask
                target_latents_unflatten_sense_contour[idx] = target_latent * gt_sense_contour_mask
                target_noises_unflatten_sense_contour[idx] = target_noise * gt_sense_contour_mask

                target_latents_pred_unflatten_non_sense_contour[idx] = latents_pred * (1 - gt_sense_contour_mask)
                noised_pred_unflatten_non_sense_contour[idx] = noised_pred * (1 - gt_sense_contour_mask)
                target_latents_unflatten_non_sense_contour[idx] = target_latent * (1 - gt_sense_contour_mask)
                target_noises_unflatten_non_sense_contour[idx] = target_noise * (1 - gt_sense_contour_mask)
            else:
                target_latents_pred_unflatten_sense_contour[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                noised_pred_unflatten_sense_contour[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                target_latents_unflatten_sense_contour[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                target_noises_unflatten_sense_contour[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)

                target_latents_pred_unflatten_non_sense_contour[idx] = latents_pred.clone()
                noised_pred_unflatten_non_sense_contour[idx] = noised_pred.clone()
                target_latents_unflatten_non_sense_contour[idx] = target_latent.clone()
                target_noises_unflatten_non_sense_contour[idx] = target_noise.clone()

        target_latents_pred_sense_contour, _ = flatten(target_latents_pred_unflatten_sense_contour)
        noised_pred_sense_contour, _ = flatten(noised_pred_unflatten_sense_contour)
        target_latents_sense_contour, _ = flatten(target_latents_unflatten_sense_contour)
        target_noises_sense_contour, _ = flatten(target_noises_unflatten_sense_contour)

        target_latents_pred_non_sense_contour, _ = flatten(target_latents_pred_unflatten_non_sense_contour)
        noised_pred_non_sense_contour, _ = flatten(noised_pred_unflatten_non_sense_contour)
        target_latents_non_sense_contour, _ = flatten(target_latents_unflatten_non_sense_contour)
        target_noises_non_sense_contour, _ = flatten(target_noises_unflatten_non_sense_contour)

        loss_sense_contour = F.mse_loss(
            input=convert_to_pred_fn(
                x_0=target_latents_pred_sense_contour,
                x_T=noised_pred_sense_contour,
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            target=convert_to_pred_fn(
                x_0=target_latents_sense_contour,  # gt latent
                x_T=target_noises_sense_contour,  # pure noise
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            reduction="none",
        )  # 1d flatten
        loss_sense_contour = unflatten(loss_sense_contour, target_latents_shape)  # list with len=bs
        loss_sense_contour = torch.stack([x.mean() for x in loss_sense_contour])  # loss by sample

        loss_non_sense_contour = F.mse_loss(
            input=convert_to_pred_fn(
                x_0=target_latents_pred_non_sense_contour,
                x_T=noised_pred_non_sense_contour,
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            target=convert_to_pred_fn(
                x_0=target_latents_non_sense_contour,  # gt latent
                x_T=target_noises_non_sense_contour,  # pure noise
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            reduction="none",
        )  # 1d flatten
        loss_non_sense_contour = unflatten(loss_non_sense_contour, target_latents_shape)  # list with len=bs
        loss_non_sense_contour = torch.stack([x.mean() for x in loss_non_sense_contour])  # loss by sample

        loss = loss_sense_contour_weight * loss_sense_contour + loss_non_sense_contour_weight * loss_non_sense_contour
    return loss_sense_contour, loss_non_sense_contour, loss


def sense_contour_loss_lighter_38f98c8(
    self,
    step: int,
    *,
    latents: Tensor,
    item_latents_shapes: Tensor,
    latents_noised: Tensor,
    noises: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    timesteps: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    seq_lens: Tensor,
    target_seqlens: Tensor,
    gt_sense_contour_mask_lst: List[Tensor],
    convert_from_pred_fn,
    pred_type_from,
    convert_to_pred_fn,
    pred_type,
    loss_sense_contour_weight: float,
    loss_sense_contour_outside_weight: float,
    **kwargs,
):
    """Lighter sense contour loss variant (both weights 0.1, commit ``38f98c8``).

    The necessary parts of ``edit_training_step`` of commit ``38f98c8``,
    kept verbatim: the DiT call - with the unflatten / rearrange preamble,
    the target-position extraction and the ``convert_from_pred`` conversion
    (identical to the ``9cd3622`` version above) - and the
    ``loss_sense_contour`` block below. The rest of the training step is
    omitted, and the parameters are reduced accordingly.
    ``self.schedule.convert_from_pred`` / ``self.schedule.convert_to_pred``
    are passed in as ``convert_from_pred_fn`` / ``convert_to_pred_fn`` with
    their ``pred_type`` arguments (``self.sampler.prediction_type`` /
    ``self.config.diffusion.loss.type`` in the commit) as ``pred_type_from``
    / ``pred_type``.

    The ``loss_sense_contour`` block is kept verbatim: the masked
    inside / outside construction is the same as in the ``9cd3622``
    version, with the outside terms renamed
    ``sense_contour_outside``; for the non-task-9 samples both the inside
    and the outside terms are zeroed, and each per-sample MSE loss is
    filtered to the task 9 samples (``loss_sense_contour_lst`` /
    ``loss_sense_contour_outside_lst``) and mean-reduced here. The config
    weights are ``loss_sense_contour_weight`` (default 0.1) and
    ``loss_sense_contour_outside_weight`` (default 0.1, both applied at the
    total-loss line). Returns ``loss_sense_contour`` and
    ``loss_sense_contour_outside``.
    """
    text_embeds = unflatten(text_embeds, text_lens)
    latents_shapes = unflatten(item_latents_shapes, num_items.unsqueeze(-1))
    item_seqlens = item_latents_shapes.prod(-1)
    # noises = unflatten(noises, target_seqlens.unsqueeze(-1))

    latents_noised_item_unflatten = unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]

    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred = self.dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify, 
            num_items=num_items,
            sample_task_ids=sample_task_ids,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = flatten(pred)

    # convert
    # extract the outputs at the target positions
    noises = unflatten(noises, seq_lens.unsqueeze(-1))  # by sample

    target_preds = []
    target_latents_noised = []
    target_noises = []

    target_latents = []
    target_latents_shape = []  # each element in the array has shape (3,)
    cum_seqlens = F.pad(torch.cumsum(seq_lens, dim=0), (1, 0)).int()

    for i in range(len(target_seqlens)):
        # for each sample
        start = cum_seqlens[i]
        end = cum_seqlens[i + 1]
        target_seqlen = target_seqlens[i]

        target_preds.append(pred[start:end][-target_seqlen:])
        target_latents_noised.append(latents_noised[start:end][-target_seqlen:])
        target_noises.append(noises[i][-target_seqlen:])

        target_latents.append(latents[start:end][-target_seqlen:])
        target_latents_shape.append(latents_shapes[i][-1])  # the last shot is the target

    target_latents_shape = torch.stack(target_latents_shape, dim=0)  # (num_items, 3)

    target_latents_noised = torch.cat(target_latents_noised, dim=0)
    target_noises = torch.cat(target_noises, dim=0)
    target_latents = torch.cat(target_latents, dim=0)

    target_item_ind = torch.cumsum(num_items, dim=0).int() - 1
    target_timesteps = timesteps[target_item_ind]
    timesteps_repeated = target_timesteps.repeat_interleave(target_seqlens)

    target_preds = torch.cat(target_preds, dim=0)
    target_latents_pred, noises_pred = convert_from_pred_fn(
        pred=target_preds,  # model output
        pred_type=pred_type_from,
        x_t=target_latents_noised,  # noised latent
        t=timesteps_repeated,  # same shape as the flattened pred
    )

    loss_sense_contour = loss_sense_contour_outside = 0.0

    if 9 in sample_task_ids:
        target_latents_pred_unflatten = unflatten(target_latents_pred, target_latents_shape)
        noised_pred_unflatten = unflatten(noises_pred, target_latents_shape)
        target_latents_unflatten = unflatten(target_latents, target_latents_shape)
        target_noises_unflatten = unflatten(target_noises, target_latents_shape)

        target_latents_pred_unflatten_sense_contour = target_latents_pred_unflatten.copy()
        noised_pred_unflatten_sense_contour = noised_pred_unflatten.copy()
        target_latents_unflatten_sense_contour = target_latents_unflatten.copy()
        target_noises_unflatten_sense_contour = target_noises_unflatten.copy()

        target_latents_pred_unflatten_sense_contour_outside = target_latents_pred_unflatten.copy()
        noised_pred_unflatten_sense_contour_outside = noised_pred_unflatten.copy()
        target_latents_unflatten_sense_contour_outside = target_latents_unflatten.copy()
        target_noises_unflatten_sense_contour_outside = target_noises_unflatten.copy()

        for idx, (latents_pred, noised_pred, target_latent, target_noise, gt_sense_contour_mask, task_id) in enumerate(zip(
            target_latents_pred_unflatten,
            noised_pred_unflatten,
            target_latents_unflatten,
            target_noises_unflatten,
            gt_sense_contour_mask_lst,
            sample_task_ids,
        )):
            if task_id == 9:
                target_latents_pred_unflatten_sense_contour[idx] = latents_pred * gt_sense_contour_mask
                noised_pred_unflatten_sense_contour[idx] = noised_pred * gt_sense_contour_mask
                target_latents_unflatten_sense_contour[idx] = target_latent * gt_sense_contour_mask
                target_noises_unflatten_sense_contour[idx] = target_noise * gt_sense_contour_mask

                target_latents_pred_unflatten_sense_contour_outside[idx] = latents_pred * (1 - gt_sense_contour_mask)
                noised_pred_unflatten_sense_contour_outside[idx] = noised_pred * (1 - gt_sense_contour_mask)
                target_latents_unflatten_sense_contour_outside[idx] = target_latent * (1 - gt_sense_contour_mask)
                target_noises_unflatten_sense_contour_outside[idx] = target_noise * (1 - gt_sense_contour_mask)
            else:
                target_latents_pred_unflatten_sense_contour[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                noised_pred_unflatten_sense_contour[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                target_latents_unflatten_sense_contour[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                target_noises_unflatten_sense_contour[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)

                target_latents_pred_unflatten_sense_contour_outside[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                noised_pred_unflatten_sense_contour_outside[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                target_latents_unflatten_sense_contour_outside[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                target_noises_unflatten_sense_contour_outside[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)

        target_latents_pred_sense_contour, _ = flatten(target_latents_pred_unflatten_sense_contour)
        noised_pred_sense_contour, _ = flatten(noised_pred_unflatten_sense_contour)
        target_latents_sense_contour, _ = flatten(target_latents_unflatten_sense_contour)
        target_noises_sense_contour, _ = flatten(target_noises_unflatten_sense_contour)
        target_latents_pred_sense_contour_outside, _ = flatten(target_latents_pred_unflatten_sense_contour_outside)
        noised_pred_sense_contour_outside, _ = flatten(noised_pred_unflatten_sense_contour_outside)
        target_latents_sense_contour_outside, _ = flatten(target_latents_unflatten_sense_contour_outside)
        target_noises_sense_contour_outside, _ = flatten(target_noises_unflatten_sense_contour_outside)

        loss_sense_contour = F.mse_loss(
            input=convert_to_pred_fn(
                x_0=target_latents_pred_sense_contour,
                x_T=noised_pred_sense_contour,
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            target=convert_to_pred_fn(
                x_0=target_latents_sense_contour,  # gt latent
                x_T=target_noises_sense_contour,  # pure noise
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            reduction="none",
        )  # 1d flatten
        loss_sense_contour = unflatten(loss_sense_contour, target_latents_shape)  # list with len=bs
        loss_sense_contour_lst = []
        for idx, task_id in enumerate(sample_task_ids):
            if task_id == 9:
                loss_sense_contour_lst.append(loss_sense_contour[idx])
        loss_sense_contour = torch.stack([x.mean() for x in loss_sense_contour_lst])  # loss by sample
        loss_sense_contour = loss_sense_contour.mean()

        loss_sense_contour_outside = F.mse_loss(
            input=convert_to_pred_fn(
                x_0=target_latents_pred_sense_contour_outside,
                x_T=noised_pred_sense_contour_outside,
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            target=convert_to_pred_fn(
                x_0=target_latents_sense_contour_outside,  # gt latent
                x_T=target_noises_sense_contour_outside,  # pure noise
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            reduction="none",
        )  # 1d flatten
        loss_sense_contour_outside = unflatten(loss_sense_contour_outside, target_latents_shape)  # list with len=bs
        loss_sense_contour_outside_lst = []
        for idx, task_id in enumerate(sample_task_ids):
            if task_id == 9:
                loss_sense_contour_outside_lst.append(loss_sense_contour_outside[idx])
        loss_sense_contour_outside = torch.stack([x.mean() for x in loss_sense_contour_outside_lst])  # loss by sample
        loss_sense_contour_outside = loss_sense_contour_outside.mean()

    return loss_sense_contour, loss_sense_contour_outside
