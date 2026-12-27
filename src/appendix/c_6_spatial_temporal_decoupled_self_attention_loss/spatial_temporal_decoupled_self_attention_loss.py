"""Spatial-temporal Decoupled Self-attention Loss (paper §C.6) core code.

The spatial-temporal decoupled self-attention loss: an attention-level
auxiliary loss for the editing training step that explicitly decouples the
spatial and temporal attention flows within the self-attention score map of
a V2V sample (paper appendix C.6 "Spatial-temporal Decoupled Self-attention
Loss", introduced in January 2026). It is computed at the
same training step and under the same sample configurations as the modality
mimic editing loss, and is applied to editing samples outside the referring
expression segmentation task (``sample["task_id"] != 9``).

At each editing training step a single DiT block is sampled uniformly at
random from the blocks l ∈ {2, …, N_b}; the queries are the first frame
visual tokens of the target element, and the keys/values are the visual
tokens of the entire V2V sample. The scaled dot-product attention scores
form the score map A_self. The key positions are partitioned into
K_1st - the first frame positions of every element in the sample, which
carry the spatially corresponding editing information across elements - and
K_sub - the remaining positions of the subsequent frames, which carry the
temporal dynamics. The average attention scores over the two sets
give the per-sample loss as their difference:

    L_editing,decoupling = s_sub - s_1st

which encourages the first frame of the target element to attend
comparatively more to the first frames of the sample than to the subsequent
frames. Within a batch, the loss is averaged over the samples whose
contribution is non-zero, with the config weight
``self_attn_score_average_loss_weight`` (default 1.0); the training objective
line was

    total_loss = loss.mean() + mimic_latent_edit_loss
        + attn_mask_outside_loss_weight * attn_mask_outside_loss
        + loss_edit_contour_weight * loss_edit_contour
        + loss_sense_contour_weight * loss_sense_contour
        + self_attn_score_average_loss_weight * self_attn_score_average_loss

The per-sample s_sub - s_1st is computed inside the DiT (Wan2_1 submodule),
which returns ``self_attn_score_average_loss_lst`` instead of the raw score
map. The code is extracted from the main-repository commit ``6bda19b``
(2026-01-16) paired with the Wan2_1 submodule commit ``b2c886b``
(2026-01-15), which precedes it and introduces the per-sample
decoupling computation.
"""

import random

import torch
from torch import Tensor
from einops import rearrange

from modality_mimicry.modality_mimic_editing_loss import modality_mimic_text_embeddings, edit_noise_timestep_noising, modality_mimic_edit_pair_prep, edit_dit_model_forward_pred_to_z0
from core_files_for_training.utils.dependencies.Wan2_1.wan.modules.rope_func import edit_na_rope_apply, edit_na_separate_3d_rope
from core_files_for_training.utils.dependencies.Wan2_1.wan.modules.attn_func import get_target_ref_item_len
from appendix.utils import flatten, unflatten

# ---------------------------------------------------------------------------
# training-side sample construction for the decoupled self-attention loss
# (projects/wan2_1/train_wan_uive.py, commit 6bda19b, paired with Wan2_1
# b2c886b)
# ---------------------------------------------------------------------------

def prepare_decoupled_self_attn_loss_sample_6bda19b(
    batch,
    edit_step_num,
    mimic_latent_edit_loss_interval,
    use_latent_edit_kl_loss,
    use_self_attn_weight_loss,
    mimic_latent_edit_kl_num,
    attn_max_frame_num,
    vae_encode,
):
    """Training-step sample construction under ``use_self_attn_weight_loss`` (commit ``6bda19b``, paired with Wan2_1 ``b2c886b``).

    Extracted from the training-step sample loop of the repository project
    code (``projects/wan2_1/train_wan_uive.py``), commit ``6bda19b``: for
    editing samples outside the referring expression segmentation task
    (``sample["task_id"] != 9``), the ``task_id`` is set to 10 and all the
    sample latents are truncated to ``attn_max_frame_num`` (default 6) frames
    under the same flag; the second batch position is rebuilt
    (``sample_replace``) from the VAE-encoded first frames of the sample's
    reference / target images, with ``sample_replace["task_id"] = 1``. The
    config lookups are ``mimic_latent_edit_loss_interval`` (default 3),
    ``use_latent_edit_kl_loss`` and ``mimic_latent_edit_kl_num``. The batch
    is mutated in place.
    """
    use_mimic_latent_edit_loss = False
    if len(batch) > 2:
        for idx, sample in enumerate(batch):
            if "use_mimic_latent_edit_loss" in sample and edit_step_num % mimic_latent_edit_loss_interval == 0 and use_latent_edit_kl_loss:
                use_mimic_latent_edit_loss = True
                mimic_latent_kl_edit_num = mimic_latent_edit_kl_num
                if use_self_attn_weight_loss and sample["task_id"] != 9:
                    sample["task_id"] = 10
                    for _idx in range(len(sample["latents"])):

                        sample["latents"][_idx] = sample["latents"][_idx][:attn_max_frame_num].clone()
                frames = sample["frames"]
                if mimic_latent_kl_edit_num == 1:
                    ref_tar_image_lst = [frame[:, :1] if frame.ndim == 4 else frame.unsqueeze(1) for frame in frames]
                ref_tar_image_latent_lst = vae_encode(ref_tar_image_lst)
                latent_ref = ref_tar_image_latent_lst[0].clone()
                latent_tar = ref_tar_image_latent_lst[-1].clone()
                sample_replace = {}
                # sample_replace["latents"] = [latent_ref.clone(), latent_tar.clone()]
                sample_replace["latents"] = ref_tar_image_latent_lst
                # sample_replace["num_items"] = 2
                sample_replace["num_items"] = len(ref_tar_image_latent_lst)
                sample_replace["online_caption"] = sample["online_caption_ori"]
                sample_replace["task_id"] = 1
                if idx != 0:
                    batch[idx], batch[0] = batch[0], batch[idx]
                batch[1], batch[-1] = sample_replace, batch[1]
                break
    return use_mimic_latent_edit_loss


# ---------------------------------------------------------------------------
# training-side loss aggregation, the necessary parts of edit_training_step
# of commit 6bda19b (paired with Wan2_1 b2c886b)
# ---------------------------------------------------------------------------

def spatial_temporal_decoupled_self_attn_loss_6bda19b(
    self,
    step: int,
    *,
    latents_noised: Tensor,
    item_latents_shapes: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    timesteps: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    self_attn_score_average_loss_weight: float,
    **kwargs,
):
    """Per-batch aggregation of the per-sample decoupling losses, the necessary parts of ``edit_training_step`` of commit ``6bda19b`` (paired with Wan2_1 ``b2c886b``).

    Kept verbatim: the DiT call - the DiT returns
    ``self_attn_score_average_loss_lst`` alongside ``pred`` (the per-sample
    ``s_sub - s_1st`` values) - and the aggregation block below: the list is
    summed and divided by the number of samples whose contribution is
    non-zero. The rest of the training step
    (the attn-mask-outside loss, the convert / mimic blocks and the
    total-loss line) is omitted, and the parameters are reduced accordingly.
    """
    text_embeds = unflatten(text_embeds, text_lens)

    latents_noised_item_unflatten = unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]

    self_attn_score_average_loss_lst = None
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred, self_attn_score_average_loss_lst = self.dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify,
            num_items=num_items,
            sample_task_ids=sample_task_ids,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = flatten(pred)

    self_attn_score_average_loss = 0.0
    if self_attn_score_average_loss_lst is not None:
        attn_score_n_pos = sum([1 for t in self_attn_score_average_loss_lst if t != 0])
        if attn_score_n_pos > 0:
            self_attn_score_average_loss = sum(self_attn_score_average_loss_lst) / attn_score_n_pos
    return self_attn_score_average_loss


# ---------------------------------------------------------------------------
# DiT-side per-sample decoupling computation, Wan2_1 submodule commit b2c886b
# (adopted by main-repo commit 6bda19b, 2026-01-16)
# ---------------------------------------------------------------------------

def edit_self_attn_forward_b2c886b(self, x, sample_seqlens, grid_sizes, num_items, sample_task_ids, freqs, item_seqlens, item_abs_pe_once=False, n_layer=None, layer_num=None, self_attn_mask_layer_lst=None, **kwargs):
    """Wan2_1 submodule ``edit_self_attn_forward`` (``wan/modules/attn_func.py``), commit ``b2c886b`` (adopted by main-repo commit ``6bda19b``, 2026-01-16) - the C.6 decoupling computation.

    The whole function kept verbatim: instead of returning the raw score map,
    when the current block is the per-step sampled one and the batch contains
    task 9 / 10 samples, the target first-frame tokens serve as queries
    against all visual tokens of the sample as keys, the score map is
    computed with ``scaled_dot_product_attention`` against a ``value_ones``
    tensor, and its key positions are partitioned per element into the first
    frame positions (K_1st) and the subsequent frame positions (K_sub); the
    per-sample loss is the difference of the two average attention scores
    and the function returns ``x, self_attn_score_average_loss_lst``.
    """
    # all ref items compute attention with itself while no attention with any other items

    cache = kwargs.get("cache", None)

    x = x.to(dtype=torch.bfloat16)
    q = self.norm_q(self.q(x))  # [total_lens, C]
    k = self.norm_k(self.k(x))  # [total_lens, C]
    v = self.v(x)  # [total_lens, C]

    q = rearrange(q, "l (h d) -> l h d", h=self.num_heads, d=self.head_dim)
    k = rearrange(k, "l (h d) -> l h d", h=self.num_heads, d=self.head_dim)
    v = rearrange(v, "l (h d) -> l h d", h=self.num_heads, d=self.head_dim)

    # support sequence parallel
    q = gather_seq_scatter_heads(q, seq_dim=0, head_dim=1)
    k = gather_seq_scatter_heads(k, seq_dim=0, head_dim=1)
    v = gather_seq_scatter_heads(v, seq_dim=0, head_dim=1)

    # remove padding if sequence parallel
    q = remove_seqeunce_parallel_padding(q, dim=0, unpad_dim_size=sample_seqlens.sum())
    k = remove_seqeunce_parallel_padding(k, dim=0, unpad_dim_size=sample_seqlens.sum())
    v = remove_seqeunce_parallel_padding(v, dim=0, unpad_dim_size=sample_seqlens.sum())


    if self.rope_method == "default":
        q = edit_na_rope_apply(q, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope"))
        k = edit_na_rope_apply(k, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope"))
    elif self.rope_method == "rope3d_by_item": # True
        if not item_abs_pe_once:
            abs_pos_emb = kwargs["item_abs_pos_emb"].unsqueeze(1)
            q += abs_pos_emb
            k += abs_pos_emb
        q = edit_na_separate_3d_rope(q, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope3d_by_item"))
        k = edit_na_separate_3d_rope(k, sample_seqlens, grid_sizes, num_items, freqs, cache=cache.namespace("rope3d_by_item"))

    if layer_num in self_attn_mask_layer_lst and (9 in sample_task_ids or 10 in sample_task_ids):

        self_attn_score_average_loss_lst = [torch.tensor(0.0).to(device=x.device, dtype=x.dtype)] * len(sample_task_ids)
        cur_seq_lens = cur_num_item_sum = 0
        for idx, (num_item, task_id) in enumerate(zip(num_items, sample_task_ids)):
            if task_id == 10:
                ref_num_item = num_item - 1
                ref_seq_lens = cur_seq_lens + item_seqlens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                tar_seq_lens = item_seqlens[cur_num_item_sum + ref_num_item]
                sample_grid_size_lst = grid_sizes[cur_num_item_sum : cur_num_item_sum + num_item].tolist()
                f_tar, h_tar, w_tar = sample_grid_size_lst[-1]
                q_tar_seq_lens = 1 * h_tar * w_tar
                q_tar = q[ref_seq_lens: ref_seq_lens + q_tar_seq_lens]
                k_total = k[cur_seq_lens: ref_seq_lens + tar_seq_lens]
                v_total = v[cur_seq_lens: ref_seq_lens + tar_seq_lens]
                q_reshape = q_tar.unsqueeze(0).transpose(1, 2)
                k_reshape = k_total.unsqueeze(0).transpose(1, 2)
                value_ones = torch.eye(k_total.shape[0], device=k_total.device, dtype=k_total.dtype)
                attn_weight_tar = torch.nn.functional.scaled_dot_product_attention(
                    q_reshape, k_reshape, value_ones, attn_mask=None, dropout_p=0.0, is_causal=False
                )

                attn_weight_first_frame_lst = []
                attn_weight_consequent_frames_lst = []
                for idx, grid_size in enumerate(sample_grid_size_lst):
                    f_item, h_item, w_item = grid_size
                    q_first_frame_seq_lens = 1 * h_item * w_item
                    attn_weight_first_frame_lst.append(attn_weight_tar[:, :, :, item_seqlens[cur_num_item_sum: cur_num_item_sum + idx].sum(): item_seqlens[cur_num_item_sum: cur_num_item_sum + idx].sum() + q_first_frame_seq_lens])
                    attn_weight_consequent_frames_lst.append(attn_weight_tar[:, :, :, item_seqlens[cur_num_item_sum: cur_num_item_sum + idx].sum() + q_first_frame_seq_lens: item_seqlens[cur_num_item_sum: cur_num_item_sum + idx + 1].sum()])
                attn_weight_first_frame = torch.cat(attn_weight_first_frame_lst, dim=3)
                attn_weight_consequent_frames = torch.cat(attn_weight_consequent_frames_lst, dim=3)

                average_self_attn_score_first_frame = attn_weight_first_frame[0].mean()
                average_self_attn_score_consequent_frames = attn_weight_consequent_frames[0].mean()
                average_self_attn_score_loss = average_self_attn_score_consequent_frames - average_self_attn_score_first_frame
                self_attn_score_average_loss_lst[idx] = average_self_attn_score_loss

            cur_seq_lens += item_seqlens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
            cur_num_item_sum += num_item
    else:
        self_attn_score_average_loss_lst = []

    # 1. split ref and target
    ref_items_q, ref_items_k, ref_items_v = [], [], []
    target_items_q, target_items_k, target_items_v = [], [], []

    # list, each is a single item
    all_items_q, all_items_k, all_items_v = \
        list(q.split(item_seqlens.tolist(), dim=0)), \
        list(k.split(item_seqlens.tolist(), dim=0)), \
        list(v.split(item_seqlens.tolist(), dim=0)),

    if cache is not None:
        item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index = \
            cache("get_target_ref_item_len", get_target_ref_item_len, item_seqlens, num_items)
    else:
        item_ref_seqlens, sample_ref_seqlens, sample_target_seqlens, ref_item_index, target_item_index = get_target_ref_item_len(item_seqlens, num_items)

    ref_items_q = [all_items_q[i] for i in ref_item_index]
    ref_items_k = [all_items_k[i] for i in ref_item_index]
    ref_items_v = [all_items_v[i] for i in ref_item_index]
    target_items_q = [all_items_q[i] for i in target_item_index]

    x_ref = None
    if len(ref_items_q) > 0:
        ref_items_q = torch.cat(ref_items_q, dim=0)
        ref_items_k = torch.cat(ref_items_k, dim=0)
        ref_items_v = torch.cat(ref_items_v, dim=0)

        # 2. ref items self attention by item
        x_ref = self.attn(
            q=ref_items_q,
            k=ref_items_k,
            v=ref_items_v,
            cu_seqlens_q=cu_seqlens(item_ref_seqlens),
            cu_seqlens_k=cu_seqlens(item_ref_seqlens),
            max_seqlen_q=max_seqlen(item_ref_seqlens),
            max_seqlen_k=max_seqlen(item_ref_seqlens),
        )

    # 3. target items full attention
    target_items_q = torch.cat(target_items_q, dim=0)
    x_tar = self.attn(
        q=target_items_q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens(sample_target_seqlens),
        cu_seqlens_k=cu_seqlens(sample_seqlens),
        max_seqlen_q=max_seqlen(sample_target_seqlens),
        max_seqlen_k=max_seqlen(sample_seqlens),
    )

    # merge ref and target
    if x_ref is not None:
        x_ref_by_sample = list(x_ref.split(sample_ref_seqlens.tolist(), dim=0))
        x_tar_by_sample = list(x_tar.split(sample_target_seqlens.tolist(), dim=0))

        x = []
        for ref_seq, tar_seq in zip(x_ref_by_sample, x_tar_by_sample):
            x.append(torch.cat([ref_seq, tar_seq], dim=0))
        x = torch.cat(x, dim=0)
    else:
        x = x_tar

    x = rearrange(x, "l h d -> l (h d)")
    x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside

    x = self.o(x)


    return x, self_attn_score_average_loss_lst


def edit_block_forward_b2c886b(self, x, n_layer, layer_num, self_attn_mask_layer_lst, e, sample_seqlens, item_seqlens, num_items, sample_task_ids, grid_sizes, freqs, context, context_lens, cache, item_abs_pe_once=False, **kwargs):
    """Wan2_1 submodule ``edit_block_forward`` (``wan/modules/na_model_edit.py``), commit ``b2c886b``.

    Kept verbatim: the self-attention module now returns
    ``(y, self_attn_score_average_loss_lst)`` and receives ``n_layer`` /
    ``layer_num`` / ``self_attn_mask_layer_lst``; the cross-attention & ffn
    part is unchanged and the block returns
    ``x, self_attn_score_average_loss_lst``.
    """
    with torch.cuda.amp.autocast(dtype=torch.float32, enabled=True):
        e = (self.modulation + e).chunk(6, dim=1)
        e = [ei.squeeze(1) for ei in e]
        assert e[0].dtype == torch.float32

    # self-attention
    y, self_attn_score_average_loss_lst = self.self_attn(
        self.norm1(x) * (1 + e[1]) + e[0],
        sample_seqlens,
        grid_sizes,   # grid_sizes by item here
        num_items,
        sample_task_ids,
        freqs,
        item_seqlens=item_seqlens,
        cache=cache,
        item_abs_pe_once=item_abs_pe_once,
        n_layer=n_layer,
        layer_num=layer_num,
        self_attn_mask_layer_lst=self_attn_mask_layer_lst,
        **kwargs,
    )

    with torch.cuda.amp.autocast(dtype=torch.float32, enabled=True):
        x = x + y * e[2]

    # cross-attention & ffn function
    # cross_attn in a item, no-change
    def cross_attn_ffn(x, context, context_lens, e):
        x = x + self.cross_attn(self.norm3(x), item_seqlens, context, context_lens)
        y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
        with torch.cuda.amp.autocast(dtype=torch.float32, enabled=True):
            x = x + y * e[5]
        return x

    x = cross_attn_ffn(x, context, context_lens, e)
    return x, self_attn_score_average_loss_lst


def edit_model_forward_collect_self_attn_score_average_loss_b2c886b(
    self,
    blocks,
    x,
    e,
    sample_seqlens,
    grid_sizes,
    na_unflatten,
    gradient_checkpointing,
    gradient_checkpointing_enabled,
    training,
    start_checkpoint,
    kwargs,
):
    """Wan2_1 submodule ``EditNaWanModel.forward`` collection loop, commit ``b2c886b``.

    Kept verbatim: a single block is sampled uniformly at random per forward
    (``self_attn_mask_layer_lst = [random.randint(1, n_layer - 1)]``), the
    per-block ``self_attn_score_average_loss_lst`` replaces the previous
    per-block map collection, and the last non-empty list is returned as the
    model output together with the unpatchified ``x``. The tail of the
    forward is kept verbatim: the ``head`` projection, the output
    gathering, the sequence-parallel padding removal, the unflattening of
    ``x`` to the item list, and the unpatchify.
    """
    n_layer = len(blocks)
    layer_num = 0

    self_attn_mask_layer_lst = [random.randint(1, n_layer - 1)]
    self_attn_score_average_loss_lst = []
    for i_layer, block in enumerate(blocks):
        x, self_attn_score_average_loss_lst = gradient_checkpointing(
            enabled=(gradient_checkpointing_enabled and training and i_layer >= start_checkpoint),
            module=block,
            x=x,
            n_layer=n_layer,
            layer_num=layer_num,
            self_attn_mask_layer_lst=self_attn_mask_layer_lst,
            **kwargs,
        )
        layer_num += 1
        if len(self_attn_score_average_loss_lst) > 0:
            self_attn_score_average_loss_lst = self_attn_score_average_loss_lst

    # head
    x = self.head(x, e)

    x = gather_outputs(x, gather_dim=0, padding_dim=None)
    x = remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=sample_seqlens.sum())

    # if attn_weight is not None:
    #     attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
    # if len(self.self_attn_weight_lst) > 0:
    #     self_attn_weight = torch.stack(self.self_attn_weight_lst, dim=0).mean(dim=0)

    # unflatten to a item list
    x = na_unflatten(x, grid_sizes)  # list of [t, h, w, c]
    # if self_attn_weight is not None:
    #     self_attn_weight = na_unflatten(self_attn_weight, grid_sizes)  # list of [t, h, w, c]

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    if len(self_attn_score_average_loss_lst) > 0:
        return [u.float() for u in x], self_attn_score_average_loss_lst
    else:
        return [u.float() for u in x], None

# --------------------------
# Sequence-parallel helpers
# --------------------------

def gather_seq_scatter_heads(x, seq_dim=0, head_dim=1):
    return x


def remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=0):
    size = int(unpad_dim_size)
    return x.narrow(dim, 0, min(size, x.shape[dim])) if size else x


def gather_outputs(x, gather_dim=0, padding_dim=None):
    return x


def gather_heads_scatter_seq(x, seq_dim=0, head_dim=1):
    return x


# ---------------------------------------------------------------------------
# Packed-sequence helpers (from the packed ``na`` utilities)
# ---------------------------------------------------------------------------

def cu_seqlens(seqlens):
    return torch.cat([torch.zeros(1, dtype=seqlens.dtype, device=seqlens.device), seqlens.cumsum(dim=0)])


def max_seqlen(seqlens):
    return int(seqlens.max().item())