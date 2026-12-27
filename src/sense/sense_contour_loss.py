"""Editing-region-aware Sense Contour Loss (paper §3.4) core code.

Implements the Editing-region-aware Sense Contour Loss: the per-sample
mask application, masked MSE and sense-positive averaging in the training
step, plus the called ``convert_from_pred`` / ``convert_to_pred``
implementations and the collate-loop mask / token-range lookup. The
interleaved sense-text cross-attention-map block is omitted here; it lives
in ``sense_text_cross_attn_map_loss.py``.

Extracted from the repository project code
(``projects/wan2_1/train_wan_uive.py``, the ``loss_sense_contour`` block
and the ``edit_training_step`` call).
"""

import torch
import torch.cuda.amp as amp  # needed by the DiT forward below
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Collate-loop mask / token-range lookup call site
# ---------------------------------------------------------------------------

def sense_contour_mask_lookup(
    batch,
    text_encoder,
    get_device,
):
    """Sense-contour mask and referring-token collection from the collate loop.

    Extracted from the training-step sample traversal
    (``prepare_edit_shots_input``) of the repository project code
    (``projects/wan2_1/train_wan_uive.py``): for each sample whose task id is
    9 (referring-expression-segmentation editing), the editing-region mask
    ``ori_mask`` is moved to the training device and stored at the sample's
    index; ``find_specific_word`` locates the referring expression in the
    output caption and the first (at most) three valid hits are promoted to
    task id 19, keeping the token range as
    ``gt_sense_text_token_start_idx`` / ``gt_sense_text_token_end_idx``. The
    per-sample task ids are collected alongside. The mask list is the collate
    dict's ``gt_sense_contour_mask_lst`` and feeds both
    ``editing_region_aware_sense_contour_loss`` and
    ``sense_text_cross_attn_map_loss_step``. ``self.text_encoder`` is passed
    as ``text_encoder``, and ``get_device`` comes from ``common.distributed``.
    """
    gt_sense_contour_mask_lst = [None] * len(batch)
    gt_sense_text_token_start_idx = [0] * len(batch)
    gt_sense_text_token_end_idx = [0] * len(batch)
    cross_attn_mask_sample_num = 0
    sample_task_ids = []
    for i, sample in enumerate(batch):
        if sample["task_id"] == 9:
            gt_sense_contour_mask_lst[i] = sample["ori_mask"].to(device=get_device())
            sense_text = sample["sense_text"]
            output_caption = sample["online_caption"][-1]
            if cross_attn_mask_sample_num < 3:
                sense_text_token_start_idx, sense_text_token_end_idx = text_encoder.find_specific_word(output_caption, sense_text, get_device())
                if sense_text_token_start_idx != -1 and sense_text_token_end_idx != -1 and sense_text_token_end_idx > sense_text_token_start_idx:
                    gt_sense_text_token_start_idx[i] = sense_text_token_start_idx
                    gt_sense_text_token_end_idx[i] = sense_text_token_end_idx

                    sample["task_id"] = 19
                    cross_attn_mask_sample_num += 1
        sample_task_ids.append(sample["task_id"])
    return gt_sense_contour_mask_lst, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, sample_task_ids


def editing_region_aware_sense_contour_loss(
    self,
    step: int,
    *,
    latents: Tensor,
    item_latents_shapes: Tensor,
    latents_noised: Tensor,
    noises: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    gt_sense_text_token_start_idx: Tensor,
    gt_sense_text_token_end_idx: Tensor,
    timesteps: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    seq_lens: Tensor,
    target_seqlens: Tensor,
    gt_sense_contour_mask_lst,
    config,
    dit,
    na,
    rearrange,
    schedule,
    pred_type,
    **kwargs,
):
    """Editing-region-aware Sense Contour Loss, the necessary parts of ``edit_training_step`` of commit ``debccfa`` (paired with Wan2_1 ``229d2882``).

    Kept verbatim: the unflatten / rearrange preamble, the DiT call under
    ``amp.autocast`` returning ``pred, sense_text_cross_attn_map_lst``, the
    ``pred`` rearrangement / flattening, the per-sample target assembly
    with the ``convert_from_pred`` conversion to z_0, and the
    ``loss_sense_contour`` block below (mask application, masked MSE,
    per-sample averaging over the sense-positive samples only). The rest
    of the training step (the attn-mask-outside loss, the sense-text
    cross-attention-map extraction, the mimic blocks, the other loss
    blocks and the total-loss line) is omitted, and the parameters are
    reduced accordingly. ``self.config`` is passed as ``config``,
    ``self.dit`` as ``dit``, ``self.schedule`` as ``schedule``, and
    ``self.sampler.prediction_type`` as ``pred_type``. The
    total-objective term is ``loss_sense_contour_weight *
    loss_sense_contour``, which is why the weight is returned alongside
    the loss.
    """
    text_embeds = na.unflatten(text_embeds, text_lens)
    latents_shapes = na.unflatten(item_latents_shapes, num_items.unsqueeze(-1))
    item_seqlens = item_latents_shapes.prod(-1)
    # noises = na.unflatten(noises, target_seqlens.unsqueeze(-1))

    latents_noised_item_unflatten = na.unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]

    sense_text_cross_attn_map_lst = None

    with amp.autocast(dtype=torch.bfloat16):
        pred, sense_text_cross_attn_map_lst = dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify,
            num_items=num_items,
            sample_task_ids=sample_task_ids,
            gt_sense_text_token_start_idx=gt_sense_text_token_start_idx,
            gt_sense_text_token_end_idx=gt_sense_text_token_end_idx,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = na.flatten(pred)

    # convert
    # extract the outputs at the target positions
    noises = na.unflatten(noises, seq_lens.unsqueeze(-1))  # by sample

    target_preds = []
    target_latents_noised = []
    target_noises = []

    target_latents = []
    target_latents_shape = []  # each element shape=(3,)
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
    target_latents_pred, noises_pred = schedule.convert_from_pred(
        pred=target_preds,  # model output
        pred_type=pred_type,
        x_t=target_latents_noised,  # noised latent
        t=timesteps_repeated,  # same shape as the flattened pred
    )  # target_latents_pred is the estimated z_0

    loss_sense_contour = 0.0
    loss_sense_contour_weight = config.training.get("loss_sense_contour_weight", 0.5)
    if config.training.get("ref_timesteps", "none") == "none":
        # loss for target
        if 9 in sample_task_ids or 19 in sample_task_ids:
            target_latents_pred_unflatten = na.unflatten(target_latents_pred, target_latents_shape)
            noised_pred_unflatten = na.unflatten(noises_pred, target_latents_shape)
            target_latents_unflatten = na.unflatten(target_latents, target_latents_shape)
            target_noises_unflatten = na.unflatten(target_noises, target_latents_shape)

            target_latents_pred_unflatten_sense_contour = target_latents_pred_unflatten.copy()
            noised_pred_unflatten_sense_contour = noised_pred_unflatten.copy()
            target_latents_unflatten_sense_contour = target_latents_unflatten.copy()
            target_noises_unflatten_sense_contour = target_noises_unflatten.copy()

            for idx, (latents_pred, noised_pred, target_latent, target_noise, gt_sense_contour_mask, task_id) in enumerate(zip(
                target_latents_pred_unflatten,
                noised_pred_unflatten,
                target_latents_unflatten,
                target_noises_unflatten,
                gt_sense_contour_mask_lst,
                sample_task_ids,
            )):
                if task_id == 9 or task_id == 19:
                    target_latents_pred_unflatten_sense_contour[idx] = latents_pred * gt_sense_contour_mask
                    noised_pred_unflatten_sense_contour[idx] = noised_pred * gt_sense_contour_mask
                    target_latents_unflatten_sense_contour[idx] = target_latent * gt_sense_contour_mask
                    target_noises_unflatten_sense_contour[idx] = target_noise * gt_sense_contour_mask

                    # the sense-text cross-attention-map block is interleaved
                    # here in the original; it lives in
                    # sense_text_cross_attn_map_loss.py.
                else:
                    target_latents_pred_unflatten_sense_contour[idx] = torch.zeros_like(latents_pred).to(latents_pred.device, latents_pred.dtype)
                    noised_pred_unflatten_sense_contour[idx] = torch.zeros_like(noised_pred).to(noised_pred.device, noised_pred.dtype)
                    target_latents_unflatten_sense_contour[idx] = torch.zeros_like(target_latent).to(target_latent.device, target_latent.dtype)
                    target_noises_unflatten_sense_contour[idx] = torch.zeros_like(target_noise).to(target_noise.device, target_noise.dtype)

            target_latents_pred_sense_contour, _ = na.flatten(target_latents_pred_unflatten_sense_contour)
            noised_pred_sense_contour, _ = na.flatten(noised_pred_unflatten_sense_contour)
            target_latents_sense_contour, _ = na.flatten(target_latents_unflatten_sense_contour)
            target_noises_sense_contour, _ = na.flatten(target_noises_unflatten_sense_contour)

            loss_sense_contour = F.mse_loss(
                input=schedule.convert_to_pred(
                    x_0=target_latents_pred_sense_contour,
                    x_T=noised_pred_sense_contour,
                    t=timesteps_repeated,
                    pred_type=config.diffusion.loss.type,
                ),
                target=schedule.convert_to_pred(
                    x_0=target_latents_sense_contour,  # gt latent
                    x_T=target_noises_sense_contour,  # pure noise
                    t=timesteps_repeated,
                    pred_type=config.diffusion.loss.type,
                ),
                reduction="none",
            )  # 1d flatten
            loss_sense_contour = na.unflatten(loss_sense_contour, target_latents_shape)  # list with len=bs
            loss_sense_contour_lst = []
            for idx, task_id in enumerate(sample_task_ids):
                if task_id == 9 or task_id == 19:
                    loss_sense_contour_lst.append(loss_sense_contour[idx])
            if len(loss_sense_contour_lst) > 0:
                loss_sense_contour = torch.stack([x.mean() for x in loss_sense_contour_lst])  # loss by sample
                loss_sense_contour = loss_sense_contour.mean()
    return loss_sense_contour, loss_sense_contour_weight


# ---------------------------------------------------------------------------
# Called helpers (common/diffusion)
# ---------------------------------------------------------------------------

def expand_dims(t: torch.Tensor, dims: int) -> torch.Tensor:
    """Expand ``t`` with singleton trailing dimensions.

    / ``Schedule.convert_to_pred`` to align the timestep tensor with the
    latent tensor.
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
    the estimated clean latent z_0.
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


def convert_to_pred(A_fn, B_fn, x_0, x_T, t, pred_type):
    """Convert to prediction target given x_0 and x_T.

    (``Schedule.convert_to_pred``). ``self.A`` / ``self.B`` are passed as
    ``A_fn`` / ``B_fn``. ``PredictionType`` is the same ``str`` enum as in
    ``convert_from_pred``.
    """
    if pred_type == 'x_T':
        return x_T
    if pred_type == 'x_0':
        return x_0
    if pred_type == 'v_cos':
        t = expand_dims(t, x_0.ndim)
        return A_fn(t) * x_T - B_fn(t) * x_0
    if pred_type == 'v_lerp':
        return x_T - x_0
    raise NotImplementedError