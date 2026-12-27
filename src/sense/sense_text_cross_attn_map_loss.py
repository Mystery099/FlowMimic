"""Sense Text Cross Attention Map Loss (paper §3.4) core code.

Implements the Sense Text Cross Attention Map Loss: the referring-token
range lookup, the attention-map capture in the cross-attention forward,
the per-sample outside-minus-inside objective and the batch aggregation.

Extracted from the repository project code
(``projects/wan2_1/train_wan_uive.py``, the
``loss_sense_text_cross_attn_map`` block and the ``edit_training_step``
call).
"""

import torch
import torch.cuda.amp as amp
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Token-range / mask lookup call site
# ---------------------------------------------------------------------------

def sense_text_token_range_lookup(
    batch,
    text_encoder,
    get_device,
):
    """Referring-token range and sense-contour mask collection from the collate loop.

    Extracted from the training-step sample traversal
    (``prepare_edit_shots_input``) of the repository project code
    (``projects/wan2_1/train_wan_uive.py``): for each sample whose task id is
    9 (referring-expression-segmentation editing), ``find_specific_word``
    locates the referring expression in the output caption and the first (at
    most) three valid hits are promoted to task id 19, keeping the token
    range as ``gt_sense_text_token_start_idx`` /
    ``gt_sense_text_token_end_idx``; the editing-region mask ``ori_mask`` is
    moved to the training device and stored at the sample's index, and the
    per-sample task ids are collected alongside. The mask list is the collate
    dict's ``gt_sense_contour_mask_lst`` and feeds both
    ``sense_text_cross_attn_map_loss_step`` and
    ``editing_region_aware_sense_contour_loss`` (``sense_contour_loss.py``).
    ``self.text_encoder`` is passed as ``text_encoder``, and ``get_device``
    comes from ``common.distributed``.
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


# ---------------------------------------------------------------------------
# Nested-attention utilities. ``flatten`` / ``unflatten`` /
# ``cu_seqlens`` / ``max_seqlen`` are verbatim from ``models/dit/na.py``
# (the ``na`` module of the cross-attention forward). The sequence-parallel
# helpers are the ``common/distributed/ops.py`` forms: the original reads
# the initialized sequence-parallel process group (the group lookup of
# ``common/distributed/advanced.py``); no group is initialized here, so
# each helper is the identity pass-through.
# ---------------------------------------------------------------------------

class FlashAttentionVarlen(nn.Module, CustomFlops):
    def tflops(self, args, kwargs, output) -> float:
        cu_seqlens_q = kwargs["cu_seqlens_q"]
        cu_seqlens_k = kwargs["cu_seqlens_k"]
        _, h, d = output.shape
        seqlens_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]) / 1e6
        seqlens_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]) / 1e6
        return h * (4 * d * (seqlens_q * seqlens_k).sum())

    def forward(self, *args, **kwargs):
        kwargs["deterministic"] = torch.are_deterministic_algorithms_enabled()
        return flash_attn_varlen_func(*args, **kwargs)
    
def flatten(hid):
    # List of (*** c) -> ((L c), (b n)); verbatim from models/dit/na.py.
    assert len(hid) > 0
    shape = torch.stack([torch.tensor(x.shape[:-1], device=hid[0].device) for x in hid])
    hid = torch.cat([x.flatten(0, -2) for x in hid])
    return hid, shape


def unflatten(hid, hid_shape):
    # (L c) or (L ... c) -> List of (*** c); verbatim from models/dit/na.py.
    hid_len = hid_shape.prod(-1)
    hid = hid.split(hid_len.tolist())
    hid = [x.unflatten(0, s.tolist()) for x, s in zip(hid, hid_shape)]
    return hid


def cu_seqlens(seq_len, skip_empty=True):
    # verbatim from models/dit/na.py.
    if skip_empty and (seq_len == 0).any():
        seq_len = seq_len[seq_len > 0]
    return F.pad(seq_len.cumsum(0), (1, 0)).int()


def max_seqlen(seq_len):
    # verbatim from models/dit/na.py.
    return seq_len.max().item()


def get_sequence_parallel_group():
    # the original reads the initialized sequence-parallel process group
    # (common/distributed/advanced.py); no group exists in this
    # extraction, so the helpers below pass tensors through unchanged.
    return None


def get_sequence_parallel_world_size():
    group = get_sequence_parallel_group()
    if group is None:
        return 1
    return group.size()


def gather_seq_scatter_heads(x, seq_dim, head_dim):
    # verbatim from common/distributed/ops.py: with no sequence-parallel
    # group the tensor passes through; the group branch runs the alltoall
    # (SeqAllToAll.apply), unreachable here and omitted.
    group = get_sequence_parallel_group()
    if not group:
        return x
    raise NotImplementedError("sequence-parallel alltoall is unreachable without a group")


def remove_seqeunce_parallel_padding(x, dim, unpad_dim_size):
    # verbatim from common/distributed/ops.py: with no sequence-parallel
    # group the tensor passes through; the group branch removes the
    # alltoall padding (sp_world - unpad_dim_size % sp_world entries).
    group = get_sequence_parallel_group()
    if group is None:
        return x
    raise NotImplementedError("sequence-parallel padding removal is unreachable without a group")


def gather_heads_scatter_seq(x, seq_dim, head_dim):
    # verbatim from common/distributed/ops.py: with no sequence-parallel
    # group the tensor passes through; the group branch pads to the
    # sequence-parallel world size and runs the alltoall back.
    group = get_sequence_parallel_group()
    if not group:
        return x
    raise NotImplementedError("sequence-parallel alltoall is unreachable without a group")


class T5EncoderModel:
    """Holder for the original ``T5EncoderModel.find_specific_word`` method."""

    def __init__(self, tokenizer):
        # tokenizer: HuggingfaceTokenizer with (texts, return_mask=True,
        # add_special_tokens=True) support, as in the reference t5.py.
        self.tokenizer = tokenizer

    @torch.no_grad()
    def find_specific_word(self, text, specific_word, device):
        ids, mask = self.tokenizer(
            [text], return_mask=True, add_special_tokens=True)
        ids = ids.to(device) 
        mask = mask.to(device)
        seq_lens = mask.gt(0).sum(dim=1).long()
        specific_word_ids, specific_word_mask = self.tokenizer(
            [specific_word], return_mask=True, add_special_tokens=False) 
        specific_word_ids = specific_word_ids.to(device) 
        specific_word_mask = specific_word_mask.to(device)
        seq_lens_specific_word = specific_word_mask.gt(0).sum(dim=1).long()
        for idx in range(seq_lens[0]):
            token_chunk = ids[-1][idx: idx + seq_lens_specific_word[0]]
            if torch.allclose(token_chunk, specific_word_ids[0][: seq_lens_specific_word[0]]):
                return idx, idx + seq_lens_specific_word[0]
        return -1, -1


class NaWanT2VCrossAttention(WanT2VCrossAttention):
    """Wan2_1 submodule ``NaWanT2VCrossAttention`` (``wan/modules/na_model.py``).

    The whole class kept verbatim: when the current block is in
    ``attn_mask_layer_lst`` and the batch contains a task 19 sample, the
    reference first-frame visual tokens serve as queries against the target
    text-context keys, the score map is computed with
    ``scaled_dot_product_attention`` against a ``value_ones`` tensor,
    reduced per query position by ``.mean(1)[0, :,
    sense_text_token_start_idx: sense_text_token_end_idx].mean(-1)`` (mean
    over heads, mean over the referring-token range) and written into the
    reference first-frame token slots; the cross-attention returns
    ``x, attn_weight``.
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

    def forward(self, x, seq_lens, context, context_lens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=None, n_layer=None, layer_num=None, attn_mask_layer_lst=None):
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
        
        if layer_num in attn_mask_layer_lst and 19 in sample_task_ids:
            
            attn_weight = torch.zeros(x.shape[0]).to(device=x.device, dtype=x.dtype)
            cur_seq_lens = cur_context_lens = cur_num_item_sum = 0
            for num_item, task_id, sense_text_token_start_idx, sense_text_token_end_idx in zip(num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx):
                if task_id == 19:
                    ref_num_item = num_item - 1
                    ref_seq_lens = cur_seq_lens + seq_lens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                    ref_context_lens = cur_context_lens + context_lens[cur_num_item_sum: cur_num_item_sum + ref_num_item].sum()
                    tar_seq_lens = seq_lens[cur_num_item_sum + ref_num_item]
                    tar_context_lens = context_lens[cur_num_item_sum + ref_num_item]

                    sample_grid_size_lst = grid_sizes[cur_num_item_sum: cur_num_item_sum + num_item].tolist()
                    f_ref, h_ref, w_ref = sample_grid_size_lst[0]
                    ref_seq_lens_first_frame = 1 * h_ref * w_ref

                    q_ref = q[cur_seq_lens: cur_seq_lens + ref_seq_lens_first_frame].clone()
                    k_tar = k[ref_context_lens: ref_context_lens + tar_context_lens].clone()
                    v_tar = v[ref_context_lens: ref_context_lens + tar_context_lens].clone()
                    q_reshape = q_ref.unsqueeze(0).transpose(1, 2)
                    k_reshape = k_tar.unsqueeze(0).transpose(1, 2)
                    value_ones = torch.eye(k_tar.shape[0], device=k_tar.device, dtype=k_tar.dtype) 
                    attn_weight_tar = torch.nn.functional.scaled_dot_product_attention(
                        q_reshape, k_reshape, value_ones, attn_mask=None, dropout_p=0.0, is_causal=False
                    )
                    attn_weight_tar = attn_weight_tar.mean(1)[0, :, sense_text_token_start_idx: sense_text_token_end_idx].mean(-1).clone()

                    attn_weight[ref_seq_lens: ref_seq_lens + ref_seq_lens_first_frame] = attn_weight_tar.clone()
                cur_seq_lens += seq_lens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
                cur_context_lens += context_lens[cur_num_item_sum: cur_num_item_sum + num_item].sum()
                cur_num_item_sum += num_item
        else:
            attn_weight = None
        x = x.flatten(1)
        x = gather_heads_scatter_seq(x, seq_dim=0, head_dim=1)  # pad inside
        x = self.o(x)

        return x, attn_weight
def sense_text_cross_attn_map_loss_step(
    self,
    step: int,
    *,
    item_latents_shapes: Tensor,
    latents_noised: Tensor,
    num_items: Tensor,
    sample_task_ids: Tensor,
    gt_sense_text_token_start_idx: Tensor,
    gt_sense_text_token_end_idx: Tensor,
    timesteps: Tensor,
    text_embeds: Tensor,
    text_lens: Tensor,
    seq_lens_patchify: Tensor,
    gt_sense_contour_mask_lst,
    dit,
    na,
    rearrange,
    loss_weight: float = 1.0,
    **kwargs,
):
    """Sense Text Cross Attention Map Loss, the necessary parts of ``edit_training_step`` of commit ``debccfa`` (paired with Wan2_1 ``229d2882``).

    Kept verbatim: the unflatten / rearrange preamble, the DiT call under
    ``amp.autocast`` returning ``pred, sense_text_cross_attn_map_lst``, the
    ``pred`` rearrangement / flattening, the per-sample target-map
    extraction (``sense_text_cross_attn_map_tar_lst`` keeps, per sample,
    the score map of its last (target) item), and the
    ``loss_sense_text_cross_attn_map`` block below (the per-sample
    outside-minus-inside objective, averaged over the sense-positive
    samples). The rest of the training step is omitted, and the parameters
    are reduced accordingly. ``self.dit`` is passed as ``dit``.
    """
    text_embeds = na.unflatten(text_embeds, text_lens)
    latents_shapes = na.unflatten(item_latents_shapes, num_items.unsqueeze(-1))
    item_seqlens = item_latents_shapes.prod(-1)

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

    sense_text_cross_attn_map_tar_lst = []
    if sense_text_cross_attn_map_lst is not None:
        cur_num_item_sum = 0
        for num_item in num_items:
            sense_text_cross_attn_map_tar_lst.append(sense_text_cross_attn_map_lst[cur_num_item_sum + num_item - 1])
            cur_num_item_sum += num_item

    loss_sense_text_cross_attn_map = 0.0

    loss_sense_text_cross_attn_map_weight = loss_weight
    loss_sense_text_cross_attn_map_lst = None
    if 9 in sample_task_ids or 19 in sample_task_ids:
        # the original initializes on target_latents_pred.device/dtype;
        # here the passed-in attention-map list is used instead.
        loss_sense_text_cross_attn_map_lst = [torch.tensor(0.0).to(sense_text_cross_attn_map_tar_lst[0].device, sense_text_cross_attn_map_tar_lst[0].dtype)] * len(sample_task_ids)

        for idx, (gt_sense_contour_mask, task_id) in enumerate(zip(
            gt_sense_contour_mask_lst,
            sample_task_ids,
        )):
            if task_id == 9 or task_id == 19:
                if task_id == 19 and len(sense_text_cross_attn_map_tar_lst) == len(sample_task_ids):
                    sense_text_cross_attn_map_tar = sense_text_cross_attn_map_tar_lst[idx].clone()
                    gt_sense_contour_mask_first_frame = gt_sense_contour_mask[:1, :, :, 0].squeeze(0).clone()
                    background_gt_sense_contour_mask_first_frame = 1 - gt_sense_contour_mask_first_frame.clone()
                    sense_text_cross_attn_map_tar_first_frame = sense_text_cross_attn_map_tar[:1, :, :, 0].squeeze(0).clone()
                    h, w = sense_text_cross_attn_map_tar_first_frame.shape
                    target_h, target_w = 2 * h, 2 * w
                    sense_text_cross_attn_map_tar_first_frame = F.interpolate(
                        sense_text_cross_attn_map_tar_first_frame.unsqueeze(0).unsqueeze(0),  # [1, 1, h, w]
                        size=(target_h, target_w),
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0).squeeze(0).clone()
                    loss_sense_text_cross_attn_map_lst[idx] = (sense_text_cross_attn_map_tar_first_frame * background_gt_sense_contour_mask_first_frame - sense_text_cross_attn_map_tar_first_frame * gt_sense_contour_mask_first_frame).mean()
    if loss_sense_text_cross_attn_map_lst is not None:
        loss_sense_text_cross_attn_map_n_pos = sum([1 for t in loss_sense_text_cross_attn_map_lst if t != 0])
        if loss_sense_text_cross_attn_map_n_pos > 0:
            loss_sense_text_cross_attn_map = sum(loss_sense_text_cross_attn_map_lst) / loss_sense_text_cross_attn_map_n_pos
    return loss_sense_text_cross_attn_map


# ---------------------------------------------------------------------------
# Model-side plumbing (na_model_edit.py)
# ---------------------------------------------------------------------------

class EditDiTBlock:
    """Holds ``edit_block_forward``.

    In the original module this is the block class method; ``modulation``,
    ``norm1``, ``self_attn``, ``norm3``, ``cross_attn``, ``ffn`` and ``norm2``
    are attributes of that class and are not reproduced here.
    """

    def edit_block_forward(self, x, n_layer, layer_num, attn_mask_layer_lst, e, sample_seqlens, item_seqlens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, freqs, context, context_lens, cache, item_abs_pe_once=False, attn_weight=None, **kwargs):
        with amp.autocast(dtype=torch.float32, enabled=True):
            e = (self.modulation + e).chunk(6, dim=1)
            e = [ei.squeeze(1) for ei in e]
            assert e[0].dtype == torch.float32

        # self-attention
        y = self.self_attn(
            self.norm1(x) * (1 + e[1]) + e[0],
            sample_seqlens,
            grid_sizes,   # grid_sizes by item here
            num_items,
            sample_task_ids,
            freqs,
            item_seqlens=item_seqlens,
            cache=cache,
            item_abs_pe_once=item_abs_pe_once,
            **kwargs,
        )

        with amp.autocast(dtype=torch.float32, enabled=True):
            x = x + y * e[2]

        # cross-attention & ffn function
        # cross_attn in a item, no-change
        def cross_attn_ffn(x, context, context_lens, e, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=None, n_layer=None, layer_num=None, attn_mask_layer_lst=None):
            x_cross, attn_weight = self.cross_attn(self.norm3(x), item_seqlens, context, context_lens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=attn_weight, n_layer=n_layer, layer_num=layer_num, attn_mask_layer_lst=attn_mask_layer_lst)
            x = x + x_cross
            y = self.ffn(self.norm2(x).float() * (1 + e[4]) + e[3])
            with amp.autocast(dtype=torch.float32, enabled=True):
                x = x + y * e[5]
            return x, attn_weight

        x, attn_weight = cross_attn_ffn(x, context, context_lens, e, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, attn_weight=attn_weight, n_layer=n_layer, layer_num=layer_num, attn_mask_layer_lst=attn_mask_layer_lst)
        return x, attn_weight


class EditNaWanModelForward:
    """Block loop that collects the sense attention maps.

    Every layer is in ``attn_mask_layer_lst``, per-layer maps are expanded
    along the channel dim, appended, averaged across layers, and
    unflattened back to per-element ``[t, h, w, c]`` lists.
    """

    def forward_block_loop(self, x, e, grid_sizes, kwargs, gradient_checkpointing):
        # sequence-parallel bookkeeping (gather_outputs /
        # remove_seqeunce_parallel_padding) is unrelated to the loss and
        # omitted; the unpatchify image head is kept below.
        n_layer = len(self.blocks)
        layer_num = 0

        self.attn_mask_layer_lst = [i for i in range(n_layer)]
        self.attn_weight_lst = []
        for i_layer, block in enumerate(self.blocks):
            x, attn_weight = gradient_checkpointing(
                enabled=(self.gradient_checkpointing and self.training and i_layer >= self.start_checkpoint),
                module=block,
                x=x,
                n_layer=n_layer,
                layer_num=layer_num,
                attn_mask_layer_lst=self.attn_mask_layer_lst,
                **kwargs,
            )
            layer_num += 1
            if attn_weight is not None:
                attn_weight = attn_weight.unsqueeze(-1).expand(-1, 64)
                self.attn_weight_lst.append(attn_weight)

        # head
        x = self.head(x, e)

        if len(self.attn_weight_lst) > 0:
            attn_weight = torch.stack(self.attn_weight_lst, dim=0).mean(dim=0)

        # unflatten to an element list
        x = unflatten(x, grid_sizes)  # list of [t, h, w, c]
        if attn_weight is not None:
            attn_weight = unflatten(attn_weight, grid_sizes)  # list of [t, h, w, c]

        # unpatchify
        x = self.unpatchify(x, grid_sizes)
        if attn_weight is not None:
            return [u.float() for u in x], [u.float() for u in attn_weight]
        else:
            return [u.float() for u in x], None
