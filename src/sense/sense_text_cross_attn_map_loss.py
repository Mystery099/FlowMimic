"""Sense Text Cross Attention Map Loss (paper §3.4) core code.

Implements the Sense Text Cross Attention Map Loss: the referring-token
range lookup, the attention-map capture in the cross-attention forward,
the per-sample outside-minus-inside objective and the batch aggregation.
"""

import torch
import torch.nn.functional as F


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


def sense_text_cross_attn_map_capture(
    q, k, v,
    seq_lens, context_lens, num_items, sample_task_ids,
    gt_sense_text_token_start_idx, gt_sense_text_token_end_idx,
    grid_sizes, layer_num, attn_mask_layer_lst,
):
    """Attention-map capture from the cross-attention forward.

    The ``if layer_num in attn_mask_layer_lst and 19 in sample_task_ids``
    branch of ``NaWanEditCrossAttention.forward``. ``q``/``k``/``v`` are the
    cross-attention projections after sequence-parallel handling.
    """
    if layer_num in attn_mask_layer_lst and 19 in sample_task_ids:
        
        # the original allocates torch.zeros(x.shape[0]) with the
        # cross-attention output x; its sequence dim equals q's first dim,
        # so q reproduces the original size here.
        attn_weight = torch.zeros(q.shape[0]).to(device=q.device, dtype=q.dtype)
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
    return attn_weight


def sense_text_cross_attn_map_loss_step(
    sense_text_cross_attn_map_tar_lst,
    gt_sense_contour_mask_lst,
    sample_task_ids,
    loss_weight=1.0,
):
    """Per-sample outside-minus-inside objective + aggregation.

    Mean over sense-positive samples.
    """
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

import torch.cuda.amp as amp


class EditDiTBlock:
    """Holds ``edit_block_forward``.

    In the original module this is the block class method; ``modulation``,
    ``norm1``, ``self_attn``, ``norm3``, ``cross_attn``, ``ffn`` and ``norm2``
    are attributes of that class and are not reproduced here.
    """

    def edit_block_forward(self, x, n_layer, layer_num, attn_mask_layer_lst, e, sample_seqlens, item_seqlens, num_items, sample_task_ids, gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, grid_sizes, freqs, context, context_lens, cache, item_abs_pe_once=False, attn_weight=None, **kwargs):
        with amp.autocast(dtype=torch.float32, enabled=True):
            # TODO: why must be float32?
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
    unflattened back to per-item ``[t, h, w, c]`` lists.
    """

    def forward_block_loop(self, x, e, grid_sizes, kwargs, na, gradient_checkpointing):
        # sequence-parallel bookkeeping and the unpatchify image head are
        # unrelated to the loss and omitted.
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

        # unflatten to a item list
        x = na.unflatten(x, grid_sizes)  # list of [t, h, w, c]
        if attn_weight is not None:
            attn_weight = na.unflatten(attn_weight, grid_sizes)  # list of [t, h, w, c]

        if attn_weight is not None:
            return [u.float() for u in x], [u.float() for u in attn_weight]
        else:
            return [u.float() for u in x], None


# ---------------------------------------------------------------------------
# Training-step call site
# ---------------------------------------------------------------------------

def dit_forward_sense_text_cross_attn_maps(
    dit, latents_noised_item_unflatten, timesteps, text_embeds,
    seq_lens_patchify, num_items, sample_task_ids,
    gt_sense_text_token_start_idx, gt_sense_text_token_end_idx,
    na, rearrange,
):
    """Dit call + target-map assembly from the training step.

    passed as ``dit``; ``amp``/``na``/``rearrange`` come from the original
    module. The surrounding latent plumbing is omitted.
    """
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
    return pred, sense_text_cross_attn_map_tar_lst

# ---------------------------------------------------------------------------
# Token-range lookup call site
# ---------------------------------------------------------------------------

def sense_text_token_range_lookup(
    batch,
    cross_attn_mask_sample_num,
    text_encoder,
    get_device,
):
    """Referring-expression token-range lookup from the collate loop.

    ``find_specific_word`` locates the referring-expression token range in the
    output caption; the first (at most) three valid hits are promoted to
    task id 19 (the sense-text cross-attention-map samples). ``self.text_encoder``
    is passed as ``text_encoder``.
    """
    gt_sense_text_token_start_idx = torch.zeros(len(batch), dtype=torch.long)
    gt_sense_text_token_end_idx = torch.zeros(len(batch), dtype=torch.long)
    for i, sample in enumerate(batch):
        if sample["task_id"] == 9:
            sense_text = sample["sense_text"]
            output_caption = sample["online_caption"][-1]
            if cross_attn_mask_sample_num < 3:
                sense_text_token_start_idx, sense_text_token_end_idx = text_encoder.find_specific_word(output_caption, sense_text, get_device())
                if sense_text_token_start_idx != -1 and sense_text_token_end_idx != -1 and sense_text_token_end_idx > sense_text_token_start_idx:
                    gt_sense_text_token_start_idx[i] = sense_text_token_start_idx
                    gt_sense_text_token_end_idx[i] = sense_text_token_end_idx

                    sample["task_id"] = 19
                    cross_attn_mask_sample_num += 1
    return gt_sense_text_token_start_idx, gt_sense_text_token_end_idx, batch
