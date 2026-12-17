"""Modality Mimic Editing Loss (paper §3.3) core code.

The editing objective of the First Frame Modality Mimic Loss: the V2V
target's sampled first frames are aligned with the paired I2I targets,
where the I2I elements share the first target's original latent,
noise, timestep, noisy latent and caption text embeddings (shared
conditioning). The loss operates on the estimated clean
latent **z_0**: the model's raw prediction is first passed through
``Schedule.convert_from_pred`` (its implementation is included below),
whose first return value is the estimated z_0 (the second is the
estimated z_T).

"""

import torch
import torch.cuda.amp as amp  # needed by the DiT forward below
import torch.nn.functional as F

from .modality_mimic_generation_loss import flatten, unflatten


# ---------------------------------------------------------------------------
# Sample replacement
# ---------------------------------------------------------------------------

def modality_mimic_edit_sample_replace(
    config,
    batch,
    edit_step_num,
    vae_encode,
):
    """Editing-mimicry sample replacement.

    When a V2V sample carries the mimicry flag and the loss is due (``edit_step_num % interval == 0``), the
    sample is rebuilt into an I2I-style sample: its latents become the
    first-frame latents of the reference and target images, its captions
    revert to ``online_caption_ori``, and it is swapped to the batch position
    right after the video target. Together with the noise, timestep and
    noisy latent sharing in ``modality_mimic_edit_pair_prep``, the I2I
    elements and the V2V first frames share identical configurations before
    the DiT forward (original latent, noise, timestep, noisy latent and
    caption text embeddings). ``self.config`` is passed as ``config``;
    ``self.vae_encode`` as ``vae_encode``.
    """
    use_mimic_latent_edit_loss = False
    if len(batch) > 2:
        for idx, sample in enumerate(batch):
            if "use_mimic_latent_edit_loss" in sample and edit_step_num % config.training.get("mimic_latent_edit_loss_interval", 3) == 0 and config.training.use_latent_edit_kl_loss:
                use_mimic_latent_edit_loss = True
                mimic_latent_kl_edit_num = config.training.mimic_latent_edit_kl_num  # config default: mimic_latent_edit_kl_num = 1
                frames = sample["frames"]  
                if mimic_latent_kl_edit_num == 1:
                    ref_tar_image_lst = [frame[:, :1] if frame.ndim == 4 else frame.unsqueeze(1) for frame in frames]
                ref_tar_image_latent_lst = vae_encode(ref_tar_image_lst)
                latent_ref = ref_tar_image_latent_lst[0].clone()
                latent_tar = ref_tar_image_latent_lst[-1].clone()
                sample_replace = {}
                sample_replace["latents"] = ref_tar_image_latent_lst  # I2I latents <- first-frame latents of the reference/target images
                sample_replace["num_items"] = len(ref_tar_image_latent_lst)
                sample_replace["online_caption"] = sample["online_caption_ori"]  # I2I caption <- original captions (shared text conditioning)
                sample_replace["task_id"] = 1  # task type reset to 1
                if idx != 0:
                    batch[idx], batch[0] = batch[0], batch[idx]
                batch[1], batch[-1] = sample_replace, batch[1]
                break
    return batch, use_mimic_latent_edit_loss


# ---------------------------------------------------------------------------
# Shared text embeddings
# ---------------------------------------------------------------------------

def modality_mimic_text_embeddings(
    batch,
    text_encoder,
    get_device,
):
    """Shared text embeddings (train_wan_uive.py L313-L321).

    All captions of the (possibly replaced) batch are encoded together and
    sliced back per sample by ``num_items``, so the replaced I2I sample uses
    the original ``online_caption_ori`` embeddings — the shared text
    conditioning of the mimicry pair.
    """
    all_texts = []
    for sample in batch:
        all_texts.extend(sample["online_caption"])
    all_text_embeddings = text_encoder(all_texts, get_device())

    item_offset = 0
    for sample in batch:
        num_items = sample["num_items"]
        sample["text_emb"] = all_text_embeddings[item_offset : item_offset + num_items]
        item_offset += num_items
    return batch


# ---------------------------------------------------------------------------
# Noise / timestep sampling and noising
# ---------------------------------------------------------------------------

def edit_noise_timestep_noising(
    sample,
    sample_flatten_latents,
    sample_latent_shape,
    sample_seq_len,
    get_device,
    training_timesteps,
    timestep_transform,
    schedule,
    config,
):
    """Editing branch: target/reference noise, timesteps and noising.

    ``self.timestep_transform`` / ``self.schedule`` are passed in. The target
    item is noised with its own sampled timestep; the reference items are
    noised according to ``ref_timesteps`` (zero by default, optionally
    sampled and masked).
    """
    target_item_latent = sample["latents"][-1]  # [T, h, w, c]
    target_item_latent = target_item_latent.flatten(0, -2)  # [seqlens, c]
    target_item_shape = torch.tensor(sample["latents"][-1].shape[:-1], device=get_device())
    target_item_seqlens = target_item_shape.prod()

    target_noises = torch.randn_like(target_item_latent)
    target_timesteps = training_timesteps.sample([1], device=get_device())

    target_timesteps = timestep_transform(
        target_timesteps, torch.stack([target_item_shape])
    )

    timesteps_repeated = target_timesteps.repeat_interleave(target_item_seqlens)
    target_item_latents_noised = schedule.forward(
        target_item_latent, target_noises, timesteps_repeated
    )

    ref_item_latent = sample_flatten_latents[:-target_item_seqlens]
    ref_noise = torch.zeros_like(ref_item_latent)
    ref_items_shapes = torch.stack([torch.tensor(l.shape[:-1], device=get_device()) for l in sample["latents"][: -1]])  # [num_items-1, 3]
    ref_items_seqlens = ref_items_shapes.prod(-1) # [num_items-1]
    ref_timesteps = torch.zeros(size=(sample["num_items"] - 1, ), device=get_device())
    ref_timesteps_repeated = ref_timesteps.repeat_interleave(ref_items_seqlens)
    ref_item_latents_noised = schedule.forward(
        ref_item_latent, ref_noise, ref_timesteps_repeated
    )
    return (
        target_item_latents_noised,
        target_noises,
        target_timesteps,
        ref_item_latents_noised,
        ref_timesteps_repeated,
    )


# ---------------------------------------------------------------------------
# Pair construction (shared conditioning)
# ---------------------------------------------------------------------------

def modality_mimic_edit_pair_prep(
    use_mimic_latent_edit_loss,
    i,
    target_item_latents_noised,
    target_noises,
    target_timesteps,
    kl_num=1,
    first_target_item_latents_noised=None,
    first_target_noises=None,
    first_target_timesteps=None,
):
    """Editing-mimicry pair construction.

    first target item keeps its own noise/timestep/noised latent, and the
    following ``kl_num`` items reuse them; together with the first-frame
    latents and the shared caption text embeddings from the sample
    replacement above, the I2I targets share the conditioning of the V2V
    target. ``kl_num`` defaults to 1 (``mimic_latent_edit_kl_num``).
    """
    if use_mimic_latent_edit_loss:
        if i == 0:
            first_target_item_latents_noised = target_item_latents_noised.clone()  # record the V2V target noised latent
            first_target_noises = target_noises.clone()  # record the V2V target noise
            first_target_timesteps = target_timesteps.clone()  # record the V2V target timestep
            # original: kl_num = self.config.training.mimic_latent_edit_kl_num
            # (kl_num is passed in by the caller here)
        elif i <= kl_num:
            target_item_latents_noised = first_target_item_latents_noised[:target_item_latents_noised.shape[0]]  # I2I noised latent <- V2V target noised latent
            target_noises = first_target_noises[:target_item_latents_noised.shape[0]].clone()  # I2I noise <- V2V target noise
            target_timesteps = first_target_timesteps[:target_item_latents_noised.shape[0]].clone()  # I2I timestep <- V2V target timestep
    return (
        target_item_latents_noised,
        target_noises,
        target_timesteps,
        first_target_item_latents_noised,
        first_target_noises,
        first_target_timesteps,
    )


# ---------------------------------------------------------------------------
# DiT model forward -> z_0
# ---------------------------------------------------------------------------

def edit_dit_model_forward_pred_to_z0(
    dit,
    latents_noised_item_unflatten,
    timesteps,
    text_embeds,
    seq_lens_patchify,
    num_items,
    sample_task_ids,
    gt_sense_text_token_start_idx,
    gt_sense_text_token_end_idx,
    latents_noised,
    noises,
    latents,
    latents_shapes,
    target_seqlens,
    cum_seqlens,
    schedule,
    pred_type,
    rearrange,
):
    """Editing branch: DiT forward, target assembly, prediction -> z_0.

    ``self.dit`` is passed as
    ``dit``, ``self.schedule`` as ``schedule``, and
    ``self.sampler.prediction_type`` as ``pred_type``. The first return value
    is the estimated clean latent z_0 fed to ``modality_mimic_edit_loss``.
    """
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
    pred, _ = flatten(pred)

    target_preds = []
    target_latents_noised = []
    target_noises = []
    target_latents = []
    target_latents_shape = []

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
    return target_latents_pred, noises_pred, target_latents_shape, timesteps_repeated


# ---------------------------------------------------------------------------
# Editing-mimicry loss
# ---------------------------------------------------------------------------

def modality_mimic_edit_loss(
    config,
    use_mimic_latent_edit_loss,
    pred,
    target_latents_noised,
    timesteps_repeated,
    pred_type,
    target_latents_shape,
    schedule,
    jskl_loss_fn=None,
    hellinger_loss_fn=None,
):
    """Editing-mimicry loss.

    ``pred`` / ``target_latents_noised`` /
    ``timesteps_repeated`` come from ``edit_dit_model_forward_pred_to_z0``
    (the DiT forward and target assembly, above). ``self.config`` is passed
    as ``config``, ``self.sampler.prediction_type`` as ``pred_type``,
    ``self.schedule`` as ``schedule``; ``self.jskl_loss`` / ``self.hellinger_loss`` as callables
    ``jskl_loss_fn`` / ``hellinger_loss_fn``. The loss aligns z_0 latents:
    the video edit target is the first unflattened item; the following
    ``kl_num`` items are the image edit targets paired with its sampled
    first frames.
    """
    # config defaults (posttrain_edit_wan2_1_1.3B_mix.yaml):
    # use_latent_edit_kl_loss=True, the others False (KL only)
    mimic_latent_edit_kl_loss = 0.0
    mimic_latent_edit_jskl_loss = 0.0
    mimic_latent_edit_hellinger_loss = 0.0
    mimic_latent_edit_kl_loss_weight = config.training.get("mimic_latent_edit_kl_loss_weight", 0.1)
    mimic_latent_edit_jskl_loss_weight = config.training.get("mimic_latent_edit_jskl_loss_weight", 0.1)
    mimic_latent_edit_hellinger_loss_weight = config.training.get("mimic_latent_edit_hellinger_loss_weight", 0.01)
    if use_mimic_latent_edit_loss:
        # prediction -> estimated z_0 (first return) and z_T (second return)
        target_latents_pred, noises_pred = schedule.convert_from_pred(
            pred=pred,  # model output
            pred_type=pred_type,
            x_t=target_latents_noised,  # noised latent
            t=timesteps_repeated,  # same shape as the flattened pred
        )
        latents_pred_unflatten = unflatten(target_latents_pred, target_latents_shape)  # z_0 latents
        video_edit_tar = latents_pred_unflatten[0]
        kl_num = config.training.mimic_latent_edit_kl_num 
        image_edit_tar = latents_pred_unflatten[1:kl_num+1]
        image_edit_tar_concat = torch.cat(image_edit_tar, dim=0)
        image_edit_tar_concat_view = image_edit_tar_concat.view(
            kl_num, -1
        )
        if kl_num == 1:
            video_edit_tar_view = video_edit_tar[:1].view(
                kl_num, -1
            )
        else:
            video_random_indices = torch.linspace(0, video_edit_tar.size(0)-1, kl_num).long()
            video_edit_tar_view = video_edit_tar[video_random_indices].view(
                kl_num, -1
            )

        if config.training.use_latent_edit_mse_loss:
            mimic_latent_edit_kl_loss = F.mse_loss(
                input=video_edit_tar[:1],
                target=image_edit_tar_concat,
                reduction="none",
            ).mean()       
        else:
            log_prob_image_edit_tar_concat = F.log_softmax(image_edit_tar_concat_view, dim=-1)
            prob_video_edit_tar = F.softmax(video_edit_tar_view, dim=-1)
            mimic_latent_edit_kl_loss = F.kl_div(
                input=log_prob_image_edit_tar_concat,
                target=prob_video_edit_tar,
                reduction="batchmean",
            )

        if config.training.use_latent_edit_jskl_loss:
            mimic_latent_edit_jskl_loss = jskl_loss_fn(
                image_edit_tar_concat_view,
                video_edit_tar_view
            )

        if config.training.use_latent_edit_hellinger_loss:
            mimic_latent_edit_hellinger_loss = hellinger_loss_fn(
                image_edit_tar_concat_view,
                video_edit_tar_view
            )

    return (
        mimic_latent_edit_kl_loss,
        mimic_latent_edit_jskl_loss,
        mimic_latent_edit_hellinger_loss,
        mimic_latent_edit_kl_loss_weight,
        mimic_latent_edit_jskl_loss_weight,
        mimic_latent_edit_hellinger_loss_weight,
    )


# ---------------------------------------------------------------------------
# Loss combination
# ---------------------------------------------------------------------------

def modality_mimic_edit_loss_combination(
    mimic_latent_edit_kl_loss,
    mimic_latent_edit_jskl_loss,
    mimic_latent_edit_hellinger_loss,
    mimic_latent_edit_kl_loss_weight,
    mimic_latent_edit_jskl_loss_weight,
    mimic_latent_edit_hellinger_loss_weight,
):
    """Weighted combination and total-loss addition.

    added to ``loss.mean()`` in the training objective.
    """
    mimic_latent_edit_loss = mimic_latent_edit_kl_loss * mimic_latent_edit_kl_loss_weight + mimic_latent_edit_jskl_loss * mimic_latent_edit_jskl_loss_weight + mimic_latent_edit_hellinger_loss * mimic_latent_edit_hellinger_loss_weight
    return mimic_latent_edit_loss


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
