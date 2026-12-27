"""Modality Mimic Editing Attention Weight Loss (paper §C.3) core code.

The modality mimic editing attention weight loss: a distribution-level
mimicry measure over the self-attention score maps between a video editing
sample and its corresponding newly constructed I2I counterpart (paper
appendix C.3 "Mimicry on Attention Features", subsection "Modality Mimic
Editing Attention Weight Loss", explored in December
2025).

At each training step a single DiT block is sampled uniformly at random from
the blocks l ∈ {2, …, N_b}, the target first-frame tokens serve as queries
against all visual tokens of the sample as keys, and the per-head score map
is reduced per query position (mean over heads, max over key positions) into
the spatial self-attention score map M. After a
softmax over the flattened maps, the first frame attention
weight KL loss aligns the attention behaviors of the I2I counterpart at the
target's first frame and of the video editing sample in the same training
step:

    L_mimic,editing,attn = D_KL(p^1_v2v,tar-f,attn ‖ p^1_i2i,tar,attn)

The score map was not always collected in the self-attention: the earliest
version collected it in the T2V cross-attention of the DiT (Wan2_1 commit
``a250132``, December 20, 2025) - the target tokens serve as queries against
the text-context keys of the sample, at every layer with the
mean-over-heads / max-over-key-positions reduction. The cross-attention
version is extracted below as the whole class
``NaWanT2VCrossAttention_a250132``.

Extracted from the repository project code
(``projects/wan2_1/train_wan_uive.py``, ``mimic_attn_weight_edit_loss``
block):

* MSE measure with per-map min-max normalization, commit ``fc6ad26``
  (2025-12-20): introduced together with the DiT returning ``attn_weight``,
  the ``use_attn_weight_loss`` gate and the Wan2_1 submodule bump to
  ``a250132`` that collects the score map in the T2V
  cross-attention.
* KL measure, commit ``180d2a0`` (2025-12-23): the main form,
  config weight ``mimic_attn_weight_edit_loss_weight`` (default 5.5), with
  the Wan2_1 pointer bumped to ``5e0385c`` (2025-12-23).
* MSE measure, commit ``a02f96e`` (2025-12-24); the
  Wan2_1 pointer was left at ``5e0385c``, i.e. the MSE measure ran against the
  collection.

In the KL commit the sample-side gate additionally sets ``sample["task_id"]
= 10`` and truncates all the sample latents to ``attn_max_frame_num``
(default 6) frames under the same ``use_attn_weight_loss`` flag; the training
objective line was

    total_loss = loss.mean() + mimic_latent_edit_loss
        + attn_mask_outside_loss_weight * attn_mask_outside_loss
        + mimic_attn_weight_edit_loss_weight * mimic_attn_weight_edit_loss

The score-map collection inside the DiT lives in the ``Wan2_1`` submodule
(``wan/modules/attn_func.py`` ``edit_self_attn_forward``,
``wan/modules/na_model.py`` ``NaWanT2VCrossAttention``,
``wan/modules/na_model_edit.py``) and is extracted in the first sections of
this module, one function group per adding commit (``a250132``,
``5e0385c``). The commit correspondence along this loss is:

* ``fc6ad26`` (main, 2025-12-20) <-> ``a250132`` (Wan2_1, 2025-12-20):
  the T2V cross-attention collection (min-max MSE measure + sample
  gate).
* ``180d2a0`` (main, 2025-12-23) <-> ``5e0385c`` (Wan2_1, 2025-12-23):
  the self-attention collection (KL measure + truncating sample
  gate).
* ``a02f96e`` (main, 2025-12-24) <-> ``5e0385c`` (Wan2_1, unchanged): the MSE
  measure on the same collection.
"""

from typing import List, Optional

import random

import torch
import torch.nn.functional as F
from torch import Tensor
from einops import rearrange
from modality_mimicry.modality_mimic_editing_loss import modality_mimic_text_embeddings, edit_noise_timestep_noising, modality_mimic_edit_pair_prep, edit_dit_model_forward_pred_to_z0
from core_files_for_training.utils.dependencies.Wan2_1.wan.modules.rope_func import edit_na_rope_apply, edit_na_separate_3d_rope
from core_files_for_training.utils.dependencies.Wan2_1.wan.modules.attn_func import get_target_ref_item_len
from appendix.utils import flatten, unflatten


# ---------------------------------------------------------------------------
# training-side sample construction for the attention weight loss, commit
# fc6ad26 (projects/wan2_1/train_wan_uive.py), paired with Wan2_1 a250132
# ---------------------------------------------------------------------------

def prepare_attn_weight_loss_sample_fc6ad26(
    batch,
    edit_step_num,
    mimic_latent_edit_loss_interval,
    use_latent_edit_kl_loss,
    use_attn_weight_loss,
    mimic_latent_edit_kl_num,
    vae_encode,
):
    """Training-step sample construction under ``use_attn_weight_loss`` (commit ``fc6ad26``, paired with Wan2_1 ``a250132``).

    Extracted from the training-step sample loop of the repository project
    code (``projects/wan2_1/train_wan_uive.py``), commit ``fc6ad26``。
    """
    use_mimic_latent_edit_loss = False
    if len(batch) > 2:
        for idx, sample in enumerate(batch):
            if "use_mimic_latent_edit_loss" in sample and edit_step_num % mimic_latent_edit_loss_interval == 0 and use_latent_edit_kl_loss:
                use_mimic_latent_edit_loss = True
                mimic_latent_kl_edit_num = mimic_latent_edit_kl_num
                if use_attn_weight_loss:
                    sample["task_id"] = 10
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
                if use_attn_weight_loss:
                    sample_replace["task_id"] = 10
                else:
                    sample_replace["task_id"] = 1
                if idx != 0:
                    batch[idx], batch[0] = batch[0], batch[idx]
                batch[1], batch[-1] = sample_replace, batch[1]
                break
    return use_mimic_latent_edit_loss

# ---------------------------------------------------------------------------
# DiT-side score-map collection, Wan2_1 submodule commit a250132
# (adopted by main-repo commit fc6ad26, 2025-12-20): reworked, still in the
# T2V cross-attention - gate widened to tasks 9/10, every layer collected
# and averaged, max over key positions
# ---------------------------------------------------------------------------

class NaWanT2VCrossAttention_a250132(WanT2VCrossAttention):
    """Wan2_1 submodule ``NaWanT2VCrossAttention`` (``wan/modules/na_model.py``), commit ``a250132`` (adopted by main-repo commit ``fc6ad26``, 2025-12-20).

    The whole class kept verbatim: the gate becomes
    ``layer_num in attn_mask_layer_lst`` (every layer, since the model sets
    ``attn_mask_layer_lst = [i for i in range(n_layer)]``) and covers tasks
    9/10; the reduction becomes ``.mean(1)[0, :, :].max(-1)[0]`` (mean over
    heads, max over key positions).
    """
    def __init__(
        self,
        dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6
    ):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)
        self.attn = FlashAttentionVarlen()

    def forward(self, x, seq_lens, context, context_lens, num_items, sample_task_ids, attn_weight=None, n_layer=None, layer_num=None, attn_mask_layer_lst=None):
        r"""
        x(Tensor): [total_lens, C]
        context(Tensor): [total_lens, C]
        context_lens(Tensor): [B]
        Return(Tensor): [total_lens, C]
        """
        n, d = self.num_heads, self.head_dim

        q = self.norm_q(self.q(x)).view(-1, n, d)
        k = self.norm_k(self.k(context)).view(-1, n, d)
        v = self.v(context).view(-1, n, d)

        # support sequence parallel here
        q = gather_seq_scatter_heads(q, seq_dim=0, head_dim=1)
        k = gather_seq_scatter_heads(k, seq_dim=0, head_dim=1)
        v = gather_seq_scatter_heads(v, seq_dim=0, head_dim=1)
        # remove padding if sequence parallel
        q = remove_seqeunce_parallel_padding(q, dim=0, unpad_dim_size=seq_lens.sum())
        k = remove_seqeunce_parallel_padding(k, dim=0, unpad_dim_size=context_lens.sum())
        v = remove_seqeunce_parallel_padding(v, dim=0, unpad_dim_size=context_lens.sum())

        x = self.attn(
            q=q.bfloat16(),
            k=k.bfloat16(),
            v=v.bfloat16(),
            cu_seqlens_q=cu_seqlens(seq_lens),
            cu_seqlens_k=cu_seqlens(context_lens),
            max_seqlen_q=max_seqlen(seq_lens),
            max_seqlen_k=max_seqlen(context_lens),
        )

        if layer_num in attn_mask_layer_lst and (9 in sample_task_ids or 10 in sample_task_ids):

            attn_weight = torch.zeros(x.shape[0]).to(device=x.device, dtype=x.dtype)
            cur_seq_lens = cur_context_lens = cur_num_item_sum = 0
            for num_item, task_id in zip(num_items, sample_task_ids):
                if task_id == 10:
                    ref_num_item = num_item - 1
                    ref_seq_lens = cur_seq_lens + seq_lens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                    ref_context_lens = cur_context_lens + context_lens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                    tar_seq_lens = seq_lens[cur_num_item_sum + ref_num_item]
                    tar_context_lens = context_lens[cur_num_item_sum + ref_num_item]
                    q_tar = q[ref_seq_lens: ref_seq_lens + tar_seq_lens]
                    k_tar = k[ref_context_lens: ref_context_lens + tar_context_lens]
                    v_tar = v[ref_context_lens: ref_context_lens + tar_context_lens]
                    q_reshape = q_tar.unsqueeze(0).transpose(1, 2)
                    k_reshape = k_tar.unsqueeze(0).transpose(1, 2)
                    value_ones = torch.eye(k_tar.shape[0], device=k_tar.device, dtype=k_tar.dtype)
                    attn_weight_tar = torch.nn.functional.scaled_dot_product_attention(
                        q_reshape, k_reshape, value_ones, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
                    attn_weight_tar = attn_weight_tar.mean(1)[0, :, :].max(-1)[0]

                    attn_weight[ref_seq_lens: ref_seq_lens + tar_seq_lens] = attn_weight_tar
                cur_seq_lens += seq_lens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
                cur_context_lens += context_lens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
                cur_num_item_sum += num_item
        else:
            attn_weight = None

        x = x.flatten(1)
        x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside

        x = self.o(x)
        return x, attn_weight


def edit_block_cross_attn_ffn_a250132(
    x,
    cross_attn,
    norm3,
    ffn,
    norm2,
    item_seqlens,
    context,
    context_lens,
    e,
    num_items,
    sample_task_ids,
    attn_weight=None,
    n_layer=None,
    layer_num=None,
    attn_mask_layer_lst=None,
):
    """DiT block cross-attention & ffn passing the collection arguments through (commit ``a250132``).

    Extracted from ``edit_block_forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``a250132``: the cross-attention
    module returns ``(x_cross, attn_weight)`` and receives ``num_items`` /
    ``sample_task_ids`` / ``attn_weight`` / ``n_layer`` / ``layer_num`` /
    ``attn_mask_layer_lst``; the ffn part is unchanged and the block returns
    ``x, attn_weight``.
    """
    x_cross, attn_weight = cross_attn(norm3(x), item_seqlens, context, context_lens, num_items, sample_task_ids, attn_weight=attn_weight, n_layer=n_layer, layer_num=layer_num, attn_mask_layer_lst=attn_mask_layer_lst)
    x = x + x_cross
    y = ffn(norm2(x).float() * (1 + e[4]) + e[3])
    with torch.cuda.amp.autocast(dtype=torch.float32, enabled=True):
        x = x + y * e[5]
    return x, attn_weight


def edit_model_forward_collect_attn_weight_a250132(
    self,
    blocks,
    x,
    e,
    sample_seqlens,
    gradient_checkpointing,
    gradient_checkpointing_enabled,
    training,
    start_checkpoint,
    grid_sizes,
    na_unflatten,
    kwargs,
):
    """Reworked model-forward score-map collection (commit ``a250132``).

    Extracted from ``EditNaWanModel.forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``a250132``: every layer is in
    the collected set (``attn_mask_layer_lst = [i for i in range(n_layer)]``),
    each block's expanded ``attn_weight`` is appended to ``attn_weight_lst``
    and the collected maps are stacked and averaged after the loop. The
    tail of the forward is kept verbatim: the ``head`` projection, the
    output gathering, the sequence-parallel padding removal, the
    unflattening of both ``x`` and ``attn_weight`` to item lists, and the
    unpatchify; the function returns ``[u.float() for u in x]`` together
    with the float-converted ``attn_weight`` list (or ``None`` when no
    collection sample is in the batch).
    """
    n_layer = len(blocks)
    layer_num = 0

    attn_mask_layer_lst = [i for i in range(n_layer)]
    attn_weight_lst = []
    for i_layer, block in enumerate(blocks):
        x, attn_weight = gradient_checkpointing(
            enabled=(gradient_checkpointing_enabled and training and i_layer >= start_checkpoint),
            module=block,
            x=x,
            n_layer=n_layer,
            layer_num=layer_num,
            attn_mask_layer_lst=attn_mask_layer_lst,
            **kwargs,
        )
        layer_num += 1
        if attn_weight is not None:
            attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
            attn_weight_lst.append(attn_weight)

    # head
    x = self.head(x, e)

    x = gather_outputs(x, gather_dim=0, padding_dim=None)
    x = remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=sample_seqlens.sum())

    # if attn_weight is not None:
    #     attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
    if len(attn_weight_lst) > 0:
        attn_weight = torch.stack(attn_weight_lst, dim=0).mean(dim=0)

    # unflatten to a item list
    x = na_unflatten(x, grid_sizes)  # list of [t, h, w, c]
    if attn_weight is not None:
        attn_weight = na_unflatten(attn_weight, grid_sizes)  # list of [t, h, w, c]

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    if attn_weight is not None:
        return [u.float() for u in x], [u.float() for u in attn_weight]
    else:
        return [u.float() for u in x], None

# ---------------------------------------------------------------------------
# MSE measure with per-map min-max normalization, the necessary parts of edit_training_step of commit fc6ad26 (paired with Wan2_1 a250132)
# ---------------------------------------------------------------------------

def modality_mimic_editing_attention_weight_loss_mse_minmax_fc6ad26(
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
    use_mimic_latent_edit_loss: bool,
    use_attn_weight_loss: bool,
    mimic_attn_weight_edit_loss_weight: float,
    **kwargs,
):
    """First frame attention weight MSE loss, the necessary parts of ``edit_training_step`` of commit ``fc6ad26`` (paired with Wan2_1 ``a250132``).

    Kept verbatim: the DiT call returning ``pred, attn_weight`` (with the
    unflatten / rearrange preamble), the target score-map construction -
    ``attn_weight_tar`` keeps, per sample, the score map of its last (target)
    item (``attn_weight[cur_num_item_sum + num_item - 1]``) - and the loss
    block below. The rest of the training step (the attn-mask-outside loss,
    the convert / mimic-latent blocks and the total-loss line) is omitted,
    and the parameters are reduced accordingly.
    The loss block is the min-max MSE measure: both score maps are min-max
    normalized before ``F.mse_loss`` (``reduction="none"`` then ``.mean()``),
    commit weight default 0.01.
    """
    text_embeds = unflatten(text_embeds, text_lens)

    latents_noised_item_unflatten = unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred, attn_weight = self.dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify, 
            num_items=num_items,
            sample_task_ids=sample_task_ids,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = flatten(pred)

    if attn_weight is not None:
        attn_weight_tar = []
        cur_num_item_sum = 0
        for num_item in num_items:
            attn_weight_tar.append(attn_weight[cur_num_item_sum + num_item - 1])
            cur_num_item_sum += num_item

    mimic_attn_weight_edit_loss = 0.0
    if use_mimic_latent_edit_loss:
        if use_attn_weight_loss and len(attn_weight_tar) > 0:
            video_attn_weight_tar = attn_weight_tar[0][:1]
            image_attn_weight_tar = attn_weight_tar[1]

            if video_attn_weight_tar.dim() > 0:
                video_attn_weight_tar_min = video_attn_weight_tar.min()
                video_attn_weight_tar_max = video_attn_weight_tar.max()
                if video_attn_weight_tar_max.item() > video_attn_weight_tar_min.item():
                    video_attn_weight_tar = (video_attn_weight_tar - video_attn_weight_tar_min) / (video_attn_weight_tar_max - video_attn_weight_tar_min)
            
            if image_attn_weight_tar.dim() > 0:
                image_attn_weight_tar_min = image_attn_weight_tar.min()
                image_attn_weight_tar_max = image_attn_weight_tar.max()
                if image_attn_weight_tar_max.item() > image_attn_weight_tar_min.item():
                    image_attn_weight_tar = (image_attn_weight_tar - image_attn_weight_tar_min) / (image_attn_weight_tar_max - image_attn_weight_tar_min)

            mimic_attn_weight_edit_loss = F.mse_loss(
                input=image_attn_weight_tar,   
                target=video_attn_weight_tar,
                reduction="none",
            ).mean()

    return mimic_attn_weight_edit_loss

# ---------------------------------------------------------------------------
# training-side sample construction for the attention weight loss, commit
# fc6ad26 (projects/wan2_1/train_wan_uive.py), paired with Wan2_1 180d2a0
# ---------------------------------------------------------------------------

def prepare_attn_weight_loss_sample_180d2a0(
    batch,
    edit_step_num,
    mimic_latent_edit_loss_interval,
    use_latent_edit_kl_loss,
    use_attn_weight_loss,
    mimic_latent_edit_kl_num,
    attn_max_frame_num,
    vae_encode,
):
    """Training-step sample construction under ``use_attn_weight_loss`` (commit ``180d2a0``, paired with Wan2_1 ``5e0385c``).

    Extracted from the training-step sample loop of the repository project
    code (``projects/wan2_1/train_wan_uive.py``), commit ``180d2a0``:
    additionally to the ``fc6ad26`` version, all the sample latents are
    truncated to ``attn_max_frame_num`` (default 6) frames under the same
    flag.

    The sample construction in commit ``a02f96e`` (paired with the same
    Wan2_1 ``5e0385c``) is the same function (up to the truncation range).
    """
    use_mimic_latent_edit_loss = False
    if len(batch) > 2:
        for idx, sample in enumerate(batch):
            if "use_mimic_latent_edit_loss" in sample and edit_step_num % mimic_latent_edit_loss_interval == 0 and use_latent_edit_kl_loss:
                use_mimic_latent_edit_loss = True
                mimic_latent_kl_edit_num = mimic_latent_edit_kl_num
                if use_attn_weight_loss:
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
                if use_attn_weight_loss:
                    sample_replace["task_id"] = 10
                else:
                    sample_replace["task_id"] = 1
                if idx != 0:
                    batch[idx], batch[0] = batch[0], batch[idx]
                batch[1], batch[-1] = sample_replace, batch[1]
                break
    return use_mimic_latent_edit_loss

# ---------------------------------------------------------------------------
# DiT-side score-map collection, Wan2_1 submodule commit 5e0385c
# (adopted by main-repo commit 180d2a0, 2025-12-23)
# ---------------------------------------------------------------------------

def edit_self_attn_forward_5e0385c(self, x, sample_seqlens, grid_sizes, num_items, sample_task_ids, freqs, item_seqlens, item_abs_pe_once=False, n_layer=None, layer_num=None, attn_mask_layer_lst=None, **kwargs):
    """Wan2_1 submodule ``edit_self_attn_forward`` (``wan/modules/attn_func.py``), commit ``5e0385c`` (adopted by main-repo commit ``180d2a0``, 2025-12-23).

    The whole function kept verbatim, moved from the T2V cross-attention to
    the self-attention: after the RoPE application, when the current block is
    the per-step sampled one and the batch contains task 9 / 10 samples, the
    target first-frame tokens serve as queries against all visual tokens of
    the sample as keys, the score map is computed with
    ``scaled_dot_product_attention`` against a ``value_ones`` tensor, reduced
    per query position by ``.mean(1)[0, :, :].max(-1)[0]`` (mean over heads,
    max over key positions) and written into the target token slots; the
    function returns ``x, attn_weight``.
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

    if layer_num in attn_mask_layer_lst and 10 in sample_task_ids:
        attn_weight = torch.zeros(q.shape[0]).to(device=x.device, dtype=x.dtype)
        cur_seq_lens = cur_num_item_sum = 0
        for num_item, task_id, grid_size in zip(num_items, sample_task_ids, grid_sizes):
            if task_id == 10:
                ref_num_item = num_item - 1
                ref_seq_lens = cur_seq_lens + item_seqlens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                tar_seq_lens = item_seqlens[cur_num_item_sum + ref_num_item]
                f_tar, h_tar, w_tar = grid_size.tolist()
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
                attn_weight_tar = attn_weight_tar.mean(1)[0, :, :].max(-1)[0]
                attn_weight[ref_seq_lens: ref_seq_lens + q_tar_seq_lens] = attn_weight_tar

            cur_seq_lens += item_seqlens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
            cur_num_item_sum += num_item
    else:
        attn_weight = None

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


    return x, attn_weight


def edit_block_self_attn_call_5e0385c(
    self_attn,
    x_norm,
    sample_seqlens,
    grid_sizes,
    num_items,
    sample_task_ids,
    freqs,
    item_seqlens,
    cache,
    item_abs_pe_once,
    n_layer,
    layer_num,
    attn_mask_layer_lst,
    **kwargs,
):
    """DiT block self-attention call passing the collection arguments through.

    Extracted from ``edit_block_forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``5e0385c``: the self-attention
    module now returns ``(y, attn_weight)`` and receives ``n_layer`` /
    ``layer_num`` / ``attn_mask_layer_lst``; ``x_norm`` is
    ``self.norm1(x) * (1 + e[1]) + e[0]`` and the block returns
    ``x, attn_weight``.
    """
    y, attn_weight = self_attn(
        x_norm,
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
        attn_mask_layer_lst=attn_mask_layer_lst,
        **kwargs,
    )
    return y, attn_weight


def edit_model_forward_collect_attn_weight_5e0385c(
    self,
    blocks,
    x,
    e,
    sample_seqlens,
    gradient_checkpointing,
    gradient_checkpointing_enabled,
    training,
    start_checkpoint,
    grid_sizes,
    na_unflatten,
    kwargs,
):
    """Model-forward score-map sampling and collection.

    Extracted from ``EditNaWanModel.forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``5e0385c``: a single block is
    sampled uniformly at random per forward
    (``attn_mask_layer_lst = [random.randint(1, n_layer - 1)]``, i.e. the
    second block through the last block), the per-block ``attn_weight`` is
    expanded along the latent channel dimension and collected, the collected
    maps are stacked and averaged, and the result is unflattened into a list
    of ``[t, h, w, c]`` item maps. The tail of the forward is kept
    verbatim: the ``head`` projection, the output gathering, the
    sequence-parallel padding removal, the unflattening of both ``x`` and
    ``attn_weight`` to item lists, and the unpatchify; the function returns
    ``[u.float() for u in x]`` together with the float-converted
    ``attn_weight`` list (or ``None`` when no task 9 / 10 sample is in the
    batch).
    """
    n_layer = len(blocks)
    layer_num = 0

    attn_mask_layer_lst = [random.randint(1, n_layer - 1)]
    attn_weight_lst = []
    for i_layer, block in enumerate(blocks):
        x, attn_weight = gradient_checkpointing(
            enabled=(gradient_checkpointing_enabled and training and i_layer >= start_checkpoint),
            module=block,
            x=x,
            n_layer=n_layer,
            layer_num=layer_num,
            attn_mask_layer_lst=attn_mask_layer_lst,
            **kwargs,
        )
        layer_num += 1
        if attn_weight is not None:
            attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
            attn_weight_lst.append(attn_weight)

    # head
    x = self.head(x, e)

    x = gather_outputs(x, gather_dim=0, padding_dim=None)
    x = remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=sample_seqlens.sum())

    # if attn_weight is not None:
    #     attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
    if len(attn_weight_lst) > 0:
        attn_weight = torch.stack(attn_weight_lst, dim=0).mean(dim=0)

    # unflatten to a item list
    x = na_unflatten(x, grid_sizes)  # list of [t, h, w, c]
    if attn_weight is not None:
        attn_weight = na_unflatten(attn_weight, grid_sizes)  # list of [t, h, w, c]

    # unpatchify
    x = self.unpatchify(x, grid_sizes)
    if attn_weight is not None:
        return [u.float() for u in x], [u.float() for u in attn_weight]
    else:
        return [u.float() for u in x], None

# ---------------------------------------------------------------------------
# KL measure, the necessary parts of edit_training_step of commit 180d2a0 (paired with Wan2_1 5e0385c)
# ---------------------------------------------------------------------------

def modality_mimic_editing_attention_weight_loss_180d2a0(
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
    use_mimic_latent_edit_loss: bool,
    use_attn_weight_loss: bool,
    mimic_attn_weight_edit_loss_weight: float,
    **kwargs,
):
    """First frame attention weight KL loss, the necessary parts of ``edit_training_step`` of commit ``180d2a0`` (paired with Wan2_1 ``5e0385c``).

    Kept verbatim: the DiT call returning ``pred, attn_weight`` (with the
    unflatten / rearrange preamble), the target score-map construction -
    ``attn_weight_tar`` keeps, per sample, the score map of its last (target)
    item (``attn_weight[cur_num_item_sum + num_item - 1]``) - and the loss
    block below. The rest of the training step (the attn-mask-outside loss,
    the convert / mimic-latent blocks and the total-loss line) is omitted,
    and the parameters are reduced accordingly.
    The loss block is the KL measure: ``F.kl_div(input=F.log_softmax(image_map),
    target=F.softmax(video_map), reduction="batchmean")`` over
    ``attn_weight_tar[0][:1].view(1, -1)`` and ``attn_weight_tar[1].view(1, -1)``,
    commit weight default 5.5.
    """
    text_embeds = unflatten(text_embeds, text_lens)

    latents_noised_item_unflatten = unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred, attn_weight = self.dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify, 
            num_items=num_items,
            sample_task_ids=sample_task_ids,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = flatten(pred)

    if attn_weight is not None:
        attn_weight_tar = []
        cur_num_item_sum = 0
        for num_item in num_items:
            attn_weight_tar.append(attn_weight[cur_num_item_sum + num_item - 1])
            cur_num_item_sum += num_item

    mimic_attn_weight_edit_loss = 0.0
    if use_mimic_latent_edit_loss:
        if use_attn_weight_loss and len(attn_weight_tar) > 0:
            video_attn_weight_tar = attn_weight_tar[0][:1].view(1, -1)
            image_attn_weight_tar = attn_weight_tar[1].view(1, -1)

            log_prob_image_attn_weight_tar = F.log_softmax(image_attn_weight_tar, dim=-1)
            prob_video_attn_weight_tar = F.softmax(video_attn_weight_tar, dim=-1)
            mimic_attn_weight_edit_loss = F.kl_div(
                input=log_prob_image_attn_weight_tar,
                target=prob_video_attn_weight_tar,
                reduction="batchmean",
            )

    return mimic_attn_weight_edit_loss

# ---------------------------------------------------------------------------
# MSE measure, the necessary parts of edit_training_step of commit a02f96e (paired with Wan2_1 5e0385c); the other functions of this commit are the same as those of 180d2a0
# ---------------------------------------------------------------------------

def modality_mimic_editing_attention_weight_loss_mse_a02f96e(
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
    use_mimic_latent_edit_loss: bool,
    use_attn_weight_loss: bool,
    mimic_attn_weight_edit_loss_weight: float,
    **kwargs,
):
    """First frame attention weight MSE loss, the necessary parts of ``edit_training_step`` of commit ``a02f96e`` (paired with Wan2_1 ``5e0385c``, the pointer left unchanged).

    Kept verbatim: the DiT call returning ``pred, attn_weight`` (with the
    unflatten / rearrange preamble), the target score-map construction -
    ``attn_weight_tar`` keeps, per sample, the score map of its last (target)
    item (``attn_weight[cur_num_item_sum + num_item - 1]``) - and the loss
    block below. The rest of the training step (the attn-mask-outside loss,
    the convert / mimic-latent blocks and the total-loss line) is omitted,
    and the parameters are reduced accordingly.
    The loss block is the MSE measure: the video target first-frame map
    ``attn_weight_tar[0][:1][:, :, :, 0]`` and the I2I counterpart map
    ``attn_weight_tar[1][:, :, :, 0]`` are flattened and compared with
    ``F.mse_loss`` (``reduction="none"`` then ``.mean()``), commit weight default 0.1.

    The other functions of this commit are the same as those of commit
    ``180d2a0``: the training-side sample construction
    (``prepare_attn_weight_loss_sample_180d2a0``, up to the truncation range)
    and the Wan2_1 self-attention collection (``5e0385c``, unchanged).
    """
    text_embeds = unflatten(text_embeds, text_lens)

    latents_noised_item_unflatten = unflatten(latents_noised, item_latents_shapes)
    latents_noised_item_unflatten = [
        rearrange(t, "t h w c -> c t h w") for t in latents_noised_item_unflatten
    ]
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        pred, attn_weight = self.dit(
            x=latents_noised_item_unflatten,
            t=timesteps,
            context=text_embeds,
            sample_seqlens=seq_lens_patchify,
            num_items=num_items,
            sample_task_ids=sample_task_ids,
        )

    pred = [rearrange(t, "c t h w -> t h w c") for t in pred]
    pred, _ = flatten(pred)

    if attn_weight is not None:
        attn_weight_tar = []
        cur_num_item_sum = 0
        for num_item in num_items:
            attn_weight_tar.append(attn_weight[cur_num_item_sum + num_item - 1])
            cur_num_item_sum += num_item

    mimic_attn_weight_edit_loss = 0.0
    if use_mimic_latent_edit_loss:
        if use_attn_weight_loss and len(attn_weight_tar) > 0:
            video_attn_weight_tar = attn_weight_tar[0][:1][:, :, :, 0].view(1, -1)
            image_attn_weight_tar = attn_weight_tar[1][:, :, :, 0].view(1, -1)

            mimic_attn_weight_edit_loss = F.mse_loss(
                input=image_attn_weight_tar,   
                target=video_attn_weight_tar,
                reduction="none",
            ).mean()

    return mimic_attn_weight_edit_loss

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
