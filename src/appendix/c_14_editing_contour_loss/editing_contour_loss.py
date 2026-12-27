"""Editing Contour Loss (appendix) core code.

The editing contour loss: an editing-region-aware latent-level flow matching
loss whose supervision is confined to the editing contour. For each editing
sample of the object addition/removal/replacement task (task id 3), the
estimated clean latent z_0, the estimated noise z_T, the ground-truth clean
latent and the ground-truth noise are all multiplied by the editing-region
mask M before the velocity residual is formed, so the model learns to modify
only the region indicated by the editing instruction:

    L_FM,EC = E[ ||(z_hat_T o M - z_hat_0 o M) - (z_T o M - z_0 o M)||_2^2 ]

Extracted from the repository project code
(``projects/wan2_1/train_wan_uive.py``, the ``loss_edit_contour`` block
of the training step, task 3 branch), commit ``9cd3622`` (2026-01-04).
Trainer-side only - no Wan2_1 submodule change belongs to this loss. The
config weight is ``loss_edit_contour_weight`` (default 1.0); the training
objective line was

    total_loss = mimic_latent_edit_loss
        + attn_mask_outside_loss_weight * attn_mask_outside_loss
        + loss_edit_contour_weight * loss_edit_contour
        + loss_sense_contour_weight * loss_sense_contour.mean()
        + loss_non_sense_contour_weight * loss_non_sense_contour.mean()
"""

from typing import List

import torch
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange

from appendix.utils import flatten, unflatten
from data_paradigm.datasets.edit_contour import EditImageShotsDataset_edit_contour, EditImageShotsDatasetNf_edit_contour

# ---------------------------------------------------------------------------
# editing-region mask lookup call site, commit 9cd3622
# (projects/wan2_1/train_wan_uive.py, prepare_edit_shots_input)
# ---------------------------------------------------------------------------

def edit_contour_mask_lookup(
    batch,
    get_device,
):
    """Editing-region mask collection from the training-step sample loop (commit ``9cd3622``).

    Extracted from the training-step sample traversal
    (``prepare_edit_shots_input``) of the repository project code
    (``projects/wan2_1/train_wan_uive.py``), commit ``9cd3622``: for each
    sample whose task id is 3, the editing-region mask ``ori_mask`` is
    moved to the training device and stored at the sample's index, and the
    per-sample task ids are collected alongside. ``get_device`` comes from
    ``common.distributed``.
    """
    sample_task_ids = []
    gt_edit_mask_lst = [None] * len(batch)
    for i, sample in enumerate(batch):
        if sample["task_id"] == 3:
            gt_edit_mask_lst[i] = sample["ori_mask"].to(device=get_device())
        sample_task_ids.append(sample["task_id"])
    return gt_edit_mask_lst, sample_task_ids


def editing_contour_loss(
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
    gt_edit_mask_lst: List[Tensor],
    convert_from_pred_fn,
    pred_type_from,
    convert_to_pred_fn,
    pred_type,
    loss_edit_contour_weight: float,
    **kwargs,
):
    """Editing-region-aware masked flow matching loss (commit ``9cd3622``).

    The necessary parts of ``edit_training_step`` of commit ``9cd3622``,
    kept verbatim: the DiT call - with the unflatten / rearrange preamble,
    the target-position extraction (``target_preds`` / ``target_latents`` /
    ``target_noises`` per sample, ``target_latents_shape``) and the
    ``convert_from_pred`` conversion - and the ``loss_edit_contour`` block
    below. The rest of the training step (the attn-mask-outside loss, the
    mimic blocks, the ``loss_sense_contour`` block and the total-loss line)
    is omitted, and the parameters are reduced accordingly.
    ``self.schedule.convert_from_pred`` / ``self.schedule.convert_to_pred``
    are passed in as ``convert_from_pred_fn`` / ``convert_to_pred_fn`` with
    their ``pred_type`` arguments (``self.sampler.prediction_type`` /
    ``self.config.diffusion.loss.type`` in the commit) as ``pred_type_from``
    / ``pred_type``.

    The ``loss_edit_contour`` block is kept verbatim: only samples whose
    task id is 3 (object addition/removal/replacement) contribute; their
    estimated clean latents z_0, estimated noises z_T, ground-truth clean
    latents and ground-truth noises are each multiplied by the
    editing-region mask M (``latents_pred * gt_edit_mask``, ...); other
    samples are zeroed. The masked tensors are passed through
    ``convert_to_pred_fn`` to form the velocity residual, then
    ``F.mse_loss`` (``reduction="none"``), unflattened and mean-reduced per
    sample (``torch.stack([x.mean() ...])``), and the per-sample losses are
    averaged (``loss_edit_contour.mean()``). The config weight is
    ``loss_edit_contour_weight`` (default 1.0, applied at the total-loss
    line). Returns ``loss_edit_contour``.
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

    loss_edit_contour = 0.0
    if 3 in sample_task_ids:
        target_latents_pred_unflatten = unflatten(target_latents_pred, target_latents_shape)
        noised_pred_unflatten = unflatten(noises_pred, target_latents_shape)
        target_latents_unflatten = unflatten(target_latents, target_latents_shape)
        target_noises_unflatten = unflatten(target_noises, target_latents_shape)

        target_latents_pred_unflatten_edit_contour = target_latents_pred_unflatten.copy()
        noised_pred_unflatten_edit_contour = noised_pred_unflatten.copy()
        target_latents_unflatten_edit_contour = target_latents_unflatten.copy()
        target_noises_unflatten_edit_contour = target_noises_unflatten.copy()

        for idx, (latents_pred, noised_pred, target_latent, target_noise, gt_edit_mask, task_id) in enumerate(zip(
            target_latents_pred_unflatten,
            noised_pred_unflatten,
            target_latents_unflatten,
            target_noises_unflatten,
            gt_edit_mask_lst,
            sample_task_ids,
        )):
            if task_id == 3:
                target_latents_pred_unflatten_edit_contour[idx] = latents_pred * gt_edit_mask
                noised_pred_unflatten_edit_contour[idx] = noised_pred * gt_edit_mask
                target_latents_unflatten_edit_contour[idx] = target_latent * gt_edit_mask
                target_noises_unflatten_edit_contour[idx] = target_noise * gt_edit_mask
            else:
                target_latents_pred_unflatten_edit_contour[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                noised_pred_unflatten_edit_contour[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                target_latents_unflatten_edit_contour[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                target_noises_unflatten_edit_contour[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)

        target_latents_pred_edit_contour, _ = flatten(target_latents_pred_unflatten_edit_contour)
        noised_pred_edit_contour, _ = flatten(noised_pred_unflatten_edit_contour)
        target_latents_edit_contour, _ = flatten(target_latents_unflatten_edit_contour)
        target_noises_edit_contour, _ = flatten(target_noises_unflatten_edit_contour)

        loss_edit_contour = F.mse_loss(
            input=convert_to_pred_fn(
                x_0=target_latents_pred_edit_contour,
                x_T=noised_pred_edit_contour,
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            target=convert_to_pred_fn(
                x_0=target_latents_edit_contour,  # gt latent
                x_T=target_noises_edit_contour,  # pure noise
                t=timesteps_repeated,
                pred_type=pred_type,
            ),
            reduction="none",
        )  # 1d flatten
        loss_edit_contour = unflatten(loss_edit_contour, target_latents_shape)  # list with len=bs
        loss_edit_contour = torch.stack([x.mean() for x in loss_edit_contour])  # loss by sample
        loss_edit_contour = loss_edit_contour.mean()
    return loss_edit_contour