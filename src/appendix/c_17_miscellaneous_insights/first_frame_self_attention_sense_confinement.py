"""First Frame Self-attention Sense Confinement (paper §C.17) core code.

The first frame self-attention sense confinement: an attention-level
auxiliary loss explored in December 2025 to improve the model's ability to
localize the visual editing region corresponding to the editing instruction
(paper appendix C.17 "Miscellaneous Insights", subsection "First Frame
Self-attention Sense Confinement". It employs the
referring expression segmentation (RES) image editing samples and the
corresponding online-generated referring video object segmentation (RVOS)
video editing samples introduced in paper Sec. 3.4; in the code these are
the task 9 samples, whose ground-truth first frame sense contour mask is the
sample's ``ori_mask``.

For each training sample the DiT exposes a target-to-all attention map
A^attn of the target element, computed with the same procedure as the
spatial self-attention score map of Sec. C.3: within the self-attention
layer of a single DiT block sampled uniformly at random at each training
step, the first frame target tokens serve as queries against all visual
tokens of the sample as keys, and the per-head score map is reduced per
query position by the mean over the attention heads and the maximum over
all key positions. The resulting per-query strengths are
unflattened into the patchified latent map (h_p x w_p, a factor of 16
downsampled from pixel space), bilinearly upsampled to the full pixel
resolution, min-max normalized to [0, 1] and binarized at the threshold
0.5, giving the binary attention map A (the normalized pre-binarization map
is A-tilde); M_0 denotes the ground-truth first frame sense contour mask.

The loss had two variants, both penalizing the attention mass that falls
outside the ground-truth referring expression segmentation mask:

    L_sense,attn,out,mse  = (1/hw) * sum_i (A-tilde_i * (1 - M_0,i))^2

    L_sense,attn,out,area = sum_i 1{A_i=1} * 1{M_0,i=0}
                            / (sum_i 1{M_0,i=0} + eps)

Before the self-attention collection, the score map was also
collected in the cross-attention: the earliest version (Wan2_1 commit
``afe239ab``, extracted below) collected it in the T2V cross-attention of
the last block with the mean-over-heads reduction, and a further
cross-attention trial widened the collection to every block, stacking and
averaging the per-block maps, before the collection was moved into the
self-attention (``5e0385c``).

Extracted from the repository project code
(``projects/wan2_1/train_wan_uive.py``, ``attn_mask_outside_loss`` block,
config weight ``attn_mask_outside_loss_weight``, default 0.1):

* MSE measure, commit ``5fef56f`` (2025-12-09).
* area-normalized measure, commit ``180d2a0``
  (2025-12-23).

The training objective line was

    total_loss = loss.mean() + mimic_latent_edit_loss
        + attn_mask_outside_loss_weight * attn_mask_outside_loss
        + mimic_attn_weight_edit_loss_weight * mimic_attn_weight_edit_loss

The score-map collection inside the DiT lives in the ``Wan2_1`` submodule
(``wan/modules/na_model.py`` ``NaWanT2VCrossAttention``,
``wan/modules/na_model_edit.py``, ``wan/modules/attn_func.py``
``edit_self_attn_forward``) and is extracted below, one function
group per adding commit (``afe239ab``, ``5e0385c``).
The commit correspondence along this loss is:

* ``5fef56f`` (main, 2025-12-09) <-> ``afe239ab`` (Wan2_1, 2025-12-09):
  the T2V cross-attention collection at the last block (MSE measure).
* ``180d2a0`` (main, 2025-12-23) <-> ``5e0385c`` (Wan2_1, 2025-12-23):
  the self-attention collection (area-normalized measure).
"""

from typing import List, Optional

import random

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor

from core_files_for_training.utils.dependencies.Wan2_1.wan.modules.rope_func import edit_na_rope_apply, edit_na_separate_3d_rope
from core_files_for_training.utils.dependencies.Wan2_1.wan.modules.attn_func import get_target_ref_item_len
from modality_mimicry.modality_mimic_generation_loss import flatten, unflatten

# ---------------------------------------------------------------------------
# training-side sample construction for the sense confinement loss
# (projects/wan2_1/train_wan_uive.py): introduced by 5fef56f, kept unchanged
# by 180d2a0
# ---------------------------------------------------------------------------

def prepare_sense_confinement_gt_attn_mask_tar(batch, device):
    """Training-step ground-truth mask extraction for the sense confinement loss (commit ``5fef56f``, unchanged at ``180d2a0``).

    Extracted from the training-step sample loop of the repository project
    code (``projects/wan2_1/train_wan_uive.py``), commit ``5fef56f``: for the
    RES / RVOS sense select samples (``sample["task_id"] == 9``) the
    ground-truth first frame sense contour mask is taken from
    ``sample["ori_mask"]`` (moved to the training device with
    ``get_device()``) into the per-batch ``gt_attn_mask_tar`` list, which is
    forwarded to the training step under the ``gt_attn_mask_tar`` key.
    Introduced in commit ``5fef56f`` and kept unchanged in commit
    ``180d2a0``.
    """
    gt_attn_mask_tar = [None] * len(batch)
    for i, sample in enumerate(batch):
        if sample["task_id"] == 9:
            gt_attn_mask_tar[i] = sample["ori_mask"].to(device=device)
    return gt_attn_mask_tar


# ---------------------------------------------------------------------------
# DiT-side score-map collection, Wan2_1 submodule commit afe239ab
# (adopted by main-repo commit 5fef56f, 2025-12-09): the cross-attention
# trial - the earliest version, collected in the T2V cross-attention of the
# last block, mean over heads
# ---------------------------------------------------------------------------

class NaWanT2VCrossAttention_afe239ab(WanT2VCrossAttention):
    """Wan2_1 submodule ``NaWanT2VCrossAttention`` (``wan/modules/na_model.py``), commit ``afe239ab`` (adopted by main-repo commit ``5fef56f``, 2025-12-09).

    The whole class kept verbatim: when the current block is the last one
    (``layer_num == n_layer - 1``) and the batch contains a task 9 sample,
    the target tokens serve as queries against the target text-context keys
    of the sample, the score map is computed with
    ``scaled_dot_product_attention`` against a ``value_ones`` tensor, reduced
    by ``.mean(1)[0, :, 0]`` (mean over heads) and written into the target
    token slots; the cross-attention returns ``x, attn_weight``. In the
    model forward the per-item maps are unflattened into ``[t, h, w, c]``
    and the trainer reads the first frame map as ``attn_prob_tar[0, :, :,
    0]``.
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

    def forward(self, x, seq_lens, context, context_lens, num_items, sample_task_ids, attn_weight=None, n_layer=None, layer_num=None):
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

        if layer_num == n_layer - 1 and 9 in sample_task_ids:

            attn_weight = torch.zeros(x.shape[0]).to(device=x.device, dtype=x.dtype)
            cur_seq_lens = cur_context_lens = cur_num_item_sum = 0
            for num_item, task_id in zip(num_items, sample_task_ids):
                if task_id == 9:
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
                    attn_weight_tar = attn_weight_tar.mean(1)[0, :, 0]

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


def edit_block_cross_attn_ffn_afe239ab(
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
):
    """DiT block cross-attention & ffn passing the collection arguments through (commit ``afe239ab``).

    Extracted from ``edit_block_forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``afe239ab``: the
    cross-attention module returns ``(x_cross, attn_weight)`` and receives
    ``num_items`` / ``sample_task_ids`` / ``attn_weight`` / ``n_layer`` /
    ``layer_num``; the ffn part is unchanged and the block returns
    ``x, attn_weight``.
    """
    x_cross, attn_weight = cross_attn(norm3(x), item_seqlens, context, context_lens, num_items, sample_task_ids, attn_weight=attn_weight, n_layer=n_layer, layer_num=layer_num)
    x = x + x_cross
    y = ffn(norm2(x).float() * (1 + e[4]) + e[3])
    with torch.cuda.amp.autocast(dtype=torch.float32, enabled=True):
        x = x + y * e[5]
    return x, attn_weight


def edit_model_forward_collect_attn_weight_afe239ab(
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
    """Model-forward score-map collection (commit ``afe239ab``).

    Extracted from ``EditNaWanModel.forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``afe239ab``: the block loop
    passes ``n_layer`` / ``layer_num`` through (the collection itself is
    gated by ``layer_num == n_layer - 1`` inside the cross-attention, so
    only the last block returns a non-empty map), the map is expanded along
    the latent channel dimension and unflattened into the per-item
    ``[t, h, w, c]`` maps; the tail of the forward is kept verbatim: the
    ``head`` projection, the output gathering, the sequence-parallel
    padding removal, the unflattening of both ``x`` and ``attn_weight`` to
    item lists, and the unpatchify. The function returns
    ``[u.float() for u in x]`` together with the float-converted
    ``attn_weight`` list (or ``None`` when no task 9 sample is in the
    batch).
    """
    n_layer = len(blocks)
    layer_num = 0
    for i_layer, block in enumerate(blocks):
        x, attn_weight = gradient_checkpointing(
            enabled=(gradient_checkpointing_enabled and training and i_layer >= start_checkpoint),
            module=block,
            x=x,
            n_layer=n_layer,
            layer_num=layer_num,
            **kwargs,
        )
        layer_num += 1

    # head
    x = self.head(x, e)

    x = gather_outputs(x, gather_dim=0, padding_dim=None)
    x = remove_seqeunce_parallel_padding(x, dim=0, unpad_dim_size=sample_seqlens.sum())

    if attn_weight is not None:
        attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)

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
# training-side loss aggregation, commit 5fef56f (projects/wan2_1/
# train_wan_uive.py, attn_mask_outside_loss block, MSE measure), paired
# with Wan2_1 afe239ab
# ---------------------------------------------------------------------------

def first_frame_self_attn_sense_confinement_loss_mse_5fef56f(
    self,
    step: int,
    *,
    # item_latents: List[Tensor],
    latents: Tensor,
    # latents_shapes: List[Tensor],
    item_latents_shapes: Tensor,
    latents_noised: Tensor,
    noises: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    timesteps: Tensor,
    # timesteps_repeated: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    seq_lens: Tensor,
    target_seqlens: Tensor,
    use_mimic_latent_edit_loss: bool,
    gt_attn_mask_tar: List[Tensor],
    # item_seqlens: Tensor,
    **kwargs,
):
    """Complete training-step excerpt of the first frame self-attention sense confinement loss, MSE measure (commit ``5fef56f``, paired with Wan2_1 ``afe239ab``).

    The whole ``edit_training_step`` body kept verbatim (the function
    signature included, ``na.`` translated to the vendored ``unflatten`` /
    ``flatten`` helpers and ``amp.autocast`` to
    ``torch.cuda.amp.autocast``): the text embeddings and the noised
    latents are unflattened, the DiT call returns ``pred, attn_weight``,
    ``pred`` is rearranged and flattened back to the per-token layout, and
    the per-sample MSE measure runs: the target item's first frame
    attention map (``attn_prob_tar[0, :, :, 0]``) is bilinearly upsampled
    by the patchify factor 16 to the full pixel resolution, min-max
    normalized to [0, 1] and binarized at the threshold 0.5; for the task
    9 samples the binary intersection of the binarized map with the
    outside of the ground-truth sense contour mask is penalized by
    ``torch.nn.MSELoss`` against zeros (equal to the fraction of map
    pixels where the binarized attention map is 1 and the ground-truth
    mask is 0), and the batch loss is the mean over the task 9 samples.
    The config weight ``attn_mask_outside_loss_weight`` (default 0.1) is
    applied at the total-loss line. Returns ``pred,
    attn_mask_outside_loss``.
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

    attn_mask_outside_loss = 0.0
    attn_mask_outside_loss_weight = self.config.training.get('attn_mask_outside_loss_weight', 0.1)
    if attn_weight is not None:
        attn_weight_tar = []
        cur_num_item_sum = 0
        for num_item in num_items:
            attn_weight_tar.append(attn_weight[cur_num_item_sum + num_item - 1])
            cur_num_item_sum += num_item
        attn_mask_tar = []
        for attn_prob_tar in attn_weight_tar:
            attn_prob_tar = attn_prob_tar[0, :, :, 0]
            h, w = attn_prob_tar.shape
            target_h, target_w = 16 * h, 16 * w
            attn_prob_tar_resize = F.interpolate(
                attn_prob_tar.unsqueeze(0).unsqueeze(0),  # [1, 1, h, w]
                size=(target_h, target_w),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).squeeze(0)  # [target_h, target_w]
            if attn_prob_tar_resize.dim() > 0:
                attn_prob_tar_resize_min = attn_prob_tar_resize.min()
                attn_prob_tar_resize_max = attn_prob_tar_resize.max()
                if attn_prob_tar_resize_max.item() > attn_prob_tar_resize_min.item():
                    attn_prob_tar_resize = (attn_prob_tar_resize - attn_prob_tar_resize_min) / (attn_prob_tar_resize_max - attn_prob_tar_resize_min)
            attn_mask = torch.zeros_like(attn_prob_tar_resize, device=attn_prob_tar_resize.device, dtype=torch.uint8)
            attn_mask[attn_prob_tar_resize > 0.5] = 1
            attn_mask_tar.append(attn_mask)

        attn_mask_sample = 0
        for task_id, attn_mask_t, gt_attn_mask_t in zip(sample_task_ids, attn_mask_tar, gt_attn_mask_tar):
            if task_id == 9:
                gt_attn_mask_t_zero = (gt_attn_mask_t == 0).float()
                attn_mask_t_nonzero = (attn_mask_t == 1).float()
                intersection_region = attn_mask_t_nonzero * gt_attn_mask_t_zero
                attn_mask_outside_loss_sample = torch.nn.MSELoss()(intersection_region, torch.zeros_like(intersection_region))
                attn_mask_outside_loss += attn_mask_outside_loss_sample
                attn_mask_sample += 1
        if attn_mask_sample > 0:
            attn_mask_outside_loss = attn_mask_outside_loss / attn_mask_sample
    return pred, attn_mask_outside_loss


# ---------------------------------------------------------------------------
# DiT-side score-map collection, Wan2_1 submodule commit 5e0385c
# ---------------------------------------------------------------------------
def edit_self_attn_forward_5e0385c(self, x, sample_seqlens, grid_sizes, num_items, sample_task_ids, freqs, item_seqlens, item_abs_pe_once=False, n_layer=None, layer_num=None, attn_mask_layer_lst=None, **kwargs):
    """Wan2_1 submodule ``edit_self_attn_forward`` (``wan/modules/attn_func.py``), commit ``5e0385c`` (adopted by main-repo commit ``180d2a0``, 2025-12-23).

    The whole function kept verbatim, moved from the T2V cross-attention to
    the self-attention: after the RoPE application, when the current block
    is the per-step sampled one and the batch contains task 9 / 10 samples,
    the target first-frame tokens serve as queries against all visual
    tokens of the sample as keys, the score map is computed with
    ``scaled_dot_product_attention`` against a ``value_ones`` tensor,
    reduced per query position by ``.mean(1)[0, :, :].max(-1)[0]`` (mean
    over heads, max over key positions) and written into the
    target token slots; the function returns ``x, attn_weight``.
    """
    # all ref items compute attention with itself while no attention with any other items

    cache = kwargs.get("cache", None)

    x = x.to(dtype=torch.bfloat16)
    q = self.norm_q(self.q(x))  # [total_lens, C] (in Wan the norm is applied before .view)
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

    if layer_num in attn_mask_layer_lst and (9 in sample_task_ids or 10 in sample_task_ids):
        attn_weight = torch.zeros(q.shape[0]).to(device=x.device, dtype=x.dtype)
        cur_seq_lens = cur_num_item_sum = 0
        for num_item, task_id, grid_size in zip(num_items, sample_task_ids, grid_sizes):
            if task_id == 9 or task_id == 10:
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


def edit_block_forward_5e0385c(self, x, n_layer, layer_num, attn_mask_layer_lst, e, sample_seqlens, item_seqlens, num_items, sample_task_ids, grid_sizes, freqs, context, context_lens, cache, item_abs_pe_once=False, **kwargs):
    """Wan2_1 submodule ``edit_block_forward`` (``wan/modules/na_model_edit.py``), commit ``5e0385c`` (adopted by main-repo commit ``180d2a0``, 2025-12-23).

    The whole function kept verbatim: the self-attention module now returns
    ``(y, attn_weight)`` and receives ``n_layer`` / ``layer_num`` /
    ``attn_mask_layer_lst`` (the collection moved into the self-attention);
    the cross-attention & ffn part is unchanged and the block returns
    ``x, attn_weight``.
    """
    with torch.cuda.amp.autocast(dtype=torch.float32, enabled=True):
        e = (self.modulation + e).chunk(6, dim=1)
        e = [ei.squeeze(1) for ei in e]
        assert e[0].dtype == torch.float32

    # self-attention
    y, attn_weight = self.self_attn(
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
        attn_mask_layer_lst=attn_mask_layer_lst,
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
    return x, attn_weight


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
    """Model-forward score-map sampling and collection (commit ``5e0385c``).

    Extracted from ``EditNaWanModel.forward`` of the Wan2_1 submodule
    (``wan/modules/na_model_edit.py``), commit ``5e0385c``: a single block is
    sampled uniformly at random per forward
    (``attn_mask_layer_lst = [random.randint(1, n_layer - 1)]``, i.e. the
    second block through the last block), the per-block ``attn_weight`` is
    expanded along the latent channel dimension and collected, the collected
    maps are stacked and averaged, and the result is unflattened into a list
    of ``[t, h, w, c]`` item maps. The tail of the forward is kept verbatim:
    the ``head`` projection, the output gathering, the sequence-parallel
    padding removal, the unflattening of both ``x`` and ``attn_weight`` to
    item lists, and the unpatchify; the function returns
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
# training-side loss aggregation, commit 180d2a0 (projects/wan2_1/
# train_wan_uive.py, attn_mask_outside_loss block, area-normalized
# measure), paired with Wan2_1 5e0385c
# ---------------------------------------------------------------------------

def first_frame_self_attn_sense_confinement_loss_180d2a0(
    self,
    step: int,
    *,
    # item_latents: List[Tensor],
    latents: Tensor,
    # latents_shapes: List[Tensor],
    item_latents_shapes: Tensor,
    latents_noised: Tensor,
    noises: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    timesteps: Tensor,
    # timesteps_repeated: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    seq_lens: Tensor,
    target_seqlens: Tensor,
    use_mimic_latent_edit_loss: bool,
    gt_attn_mask_tar: List[Tensor],
    # item_seqlens: Tensor,
    **kwargs,
):
    """Complete training-step excerpt of the first frame self-attention sense confinement loss, area-normalized measure (commit ``180d2a0``, paired with Wan2_1 ``5e0385c``).

    The whole ``edit_training_step`` body kept verbatim (the function
    signature included, ``na.`` translated to the vendored ``unflatten`` /
    ``flatten`` helpers and ``amp.autocast`` to
    ``torch.cuda.amp.autocast``): the text embeddings and the noised
    latents are unflattened, the DiT call returns ``pred, attn_weight``,
    ``pred`` is rearranged and flattened back to the per-token layout, and
    the per-sample area-normalized measure runs: the binarization
    preprocessing is the same as in the ``5fef56f`` version, guarded by
    ``9 in sample_task_ids``; for the task 9 samples the squared binary
    intersection of the binarized map with the outside of the ground-truth
    sense contour mask is summed and divided by the outside region area
    (``gt_attn_mask_t_zero_area``, with the ``1e-8`` stability constant),
    i.e. the fraction of the first frame target attention that leaks
    beyond the ground-truth editing region; the batch loss is
    the mean over the task 9 samples. The config weight
    ``attn_mask_outside_loss_weight`` (default 0.1) is applied at the
    total-loss line. Returns ``pred, attn_mask_outside_loss``.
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

    attn_mask_outside_loss = 0.0
    attn_mask_outside_loss_weight = self.config.training.get('attn_mask_outside_loss_weight', 0.1)
    if attn_weight is not None:
        attn_weight_tar = []
        cur_num_item_sum = 0
        for num_item in num_items:
            attn_weight_tar.append(attn_weight[cur_num_item_sum + num_item - 1])
            cur_num_item_sum += num_item

        if 9 in sample_task_ids:
            attn_mask_tar = []
            for attn_prob_tar in attn_weight_tar:
                attn_prob_tar = attn_prob_tar[0, :, :, 0]
                h, w = attn_prob_tar.shape
                target_h, target_w = 16 * h, 16 * w
                attn_prob_tar_resize = F.interpolate(
                    attn_prob_tar.unsqueeze(0).unsqueeze(0),  # [1, 1, h, w]
                    size=(target_h, target_w),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).squeeze(0)  # [target_h, target_w]
                if attn_prob_tar_resize.dim() > 0:
                    attn_prob_tar_resize_min = attn_prob_tar_resize.min()
                    attn_prob_tar_resize_max = attn_prob_tar_resize.max()
                    if attn_prob_tar_resize_max.item() > attn_prob_tar_resize_min.item():
                        attn_prob_tar_resize = (attn_prob_tar_resize - attn_prob_tar_resize_min) / (attn_prob_tar_resize_max - attn_prob_tar_resize_min)
                attn_mask = torch.zeros_like(attn_prob_tar_resize, device=attn_prob_tar_resize.device, dtype=torch.uint8)
                attn_mask[attn_prob_tar_resize > 0.5] = 1
                attn_mask_tar.append(attn_mask)

            attn_mask_sample = 0
            for task_id, attn_mask_t, gt_attn_mask_t in zip(sample_task_ids, attn_mask_tar, gt_attn_mask_tar):
                if task_id == 9:
                    gt_attn_mask_t_zero = (gt_attn_mask_t == 0).float()
                    attn_mask_t_nonzero = (attn_mask_t == 1).float()
                    intersection_region = attn_mask_t_nonzero * gt_attn_mask_t_zero
                    gt_attn_mask_t_zero_area = gt_attn_mask_t_zero.sum() + 1e-8
                    if gt_attn_mask_t_zero_area > 0:
                        mse_gt_attn_mask_zero_area = (intersection_region ** 2).sum()
                        attn_mask_outside_loss_sample = mse_gt_attn_mask_zero_area / gt_attn_mask_t_zero_area
                    else:
                        attn_mask_outside_loss_sample = torch.tensor(0.0, device=attn_mask_t.device)
                    attn_mask_outside_loss += attn_mask_outside_loss_sample
                    attn_mask_sample += 1

            if attn_mask_sample > 0:
                attn_mask_outside_loss = attn_mask_outside_loss / attn_mask_sample
    return pred, attn_mask_outside_loss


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

