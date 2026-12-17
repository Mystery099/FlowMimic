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
(``projects/wan2_1/train_wan_uive.py``,
``loss_edit_contour`` block).
"""

import torch
import torch.nn.functional as F

from appendix.utils import flatten, unflatten
from data_paradigm.datasets.edit_contour import EditImageShotsDataset_edit_contour, EditImageShotsDatasetNf_edit_contour

# ---------------------------------------------------------------------------
# editing-region mask lookup call site
# ---------------------------------------------------------------------------

def edit_contour_mask_lookup(
    batch,
    get_device,
):
    """Editing-region mask collection from the training-step sample loop.

    Extracted from the training-step sample traversal
    (``prepare_edit_shots_input``) of the repository project code
    (``projects/wan2_1/train_wan_uive.py``): for each sample whose task id is
    3, the editing-region mask ``ori_mask`` is moved to the training device 
    and stored at the sample's index, and the per-sample task ids are collected alongside.
    ``get_device`` comes from ``common.distributed``.
    """
    sample_task_ids = []
    gt_edit_mask_lst = [None] * len(batch)
    for i, sample in enumerate(batch):
        if sample["task_id"] == 3:
            gt_edit_mask_lst[i] = sample["ori_mask"].to(device=get_device())
        sample_task_ids.append(sample["task_id"])
    return gt_edit_mask_lst, sample_task_ids


def editing_contour_loss(
    target_latents_pred,
    target_latents_shape,
    noises_pred,
    target_latents,
    target_noises,
    gt_edit_mask_lst,
    sample_task_ids,
    timesteps_repeated,
    convert_to_pred_fn,
    pred_type,
):
    """Editing-region-aware masked flow matching loss (appendix).

    Only samples whose task id is 3 (object addition/removal/replacement)
    contribute; their estimated/gold latents and noises are masked by the
    editing-region mask before the velocity residual is formed. Other
    samples are zeroed. The packed ``flatten`` / ``unflatten`` helpers come
    from ``appendix.utils``.
    """
    loss_edit_contour = 0.0
    if 3 not in sample_task_ids:
        return loss_edit_contour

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