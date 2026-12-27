# Mimicry on Attention Features

Core code of the **Modality Mimic Editing Attention Weight Loss** (paper
§C.3, second subsection). A distribution-level mimicry measure over the
self-attention score maps: at each training step a single DiT block is sampled
uniformly at random from the blocks ℓ ∈ {2, …, N_b}, the target first-frame
tokens serve as queries against all visual tokens of the sample as keys, and
the per-head score map is reduced per query position (mean over heads, max
over key positions) into the spatial score map M. The
video editing sample's map and its I2I counterpart's map are softmax-normalized
over the flattened maps, and the loss is the KL divergence between the two
distributions.

The score map was not always collected in the self-attention: the earliest
version collected it in the T2V cross-attention of the DiT (Wan2_1 commit
`a250132`, December 20, 2025) — the target tokens serve as queries against
the text-context keys of the sample, at every layer with the
mean-over-heads / max-over-key-positions reduction. 

Extracted from the repository (`projects/wan2_1/train_wan_uive.py`,
`mimic_attn_weight_edit_loss` block): KL measure at commit `180d2a0`
(2025-12-23), min-max-normalized MSE measure at commit `fc6ad26`
(2025-12-20), MSE measure at commit `a02f96e` (2025-12-24).

The DiT-side score-map collection lives in the `Wan2_1` submodule
(`wan/modules/attn_func.py` `edit_self_attn_forward`,
`wan/modules/na_model_edit.py`) and is extracted in the companion file
(commit `5e0385c`). The commit
correspondence along this loss is: `fc6ad26` ↔ `a250132`, `180d2a0` ↔
`5e0385c`, `a02f96e` ↔ `5e0385c` (pointer unchanged).

| main-repo commit | submodule commit | change |
| --- | --- | --- |
| `fc6ad26` (2025-12-20) | `a250132` (2025-12-20) | collected in the T2V cross-attention: tasks 9/10, all layers collected and averaged, max over key positions |
| `180d2a0` (2025-12-23) | `5e0385c` (2025-12-23) | single block sampled uniformly at random per forward (`random.randint(1, n_layer - 1)`, i.e. the second block through the last block), `value_ones` score map, mean over heads / max over key positions |
| `a02f96e` (2025-12-24) | `5e0385c` (2025-12-23) | the MSE measure runs against the collection|

## Files

[`modality_mimic_editing_attention_weight_loss.py`](modality_mimic_editing_attention_weight_loss.py) — Modality Mimic Editing Attention Weight Loss, ordered along the training pipeline. The DiT-side collection is extracted one function group per adding submodule commit.

- `prepare_attn_weight_loss_sample_fc6ad26` — the training-step sample
  construction (commit `fc6ad26`, paired with Wan2_1 `a250132`): under
  `use_attn_weight_loss` the sample's `task_id` is set to 10 and the second
  batch position is rebuilt from the VAE-encoded first frames of the
  reference / target images.
- `NaWanT2VCrossAttention_a250132` — the whole Wan2_1
  `NaWanT2VCrossAttention` class (commit `a250132`, adopted by main
  `fc6ad26`) — the cross-attention based collection — kept verbatim: gate
  `layer_num in attn_mask_layer_lst` (every layer) covering tasks 9/10;
  reduction mean over heads / max over key positions.
- `edit_block_cross_attn_ffn_a250132` — the block cross-attention & ffn
  plumbing passing `attn_mask_layer_lst` through (commit `a250132`).
- `edit_model_forward_collect_attn_weight_a250132` — the model forward:
  `attn_mask_layer_lst = [i for i in range(n_layer)]`, per-block expanded
  maps appended to `attn_weight_lst`, stacked and averaged after the loop.
- `modality_mimic_editing_attention_weight_loss_mse_minmax_fc6ad26` — the
  necessary parts of `edit_training_step` of commit `fc6ad26` (paired with
  Wan2_1 `a250132`), kept verbatim: the DiT call returning
  `pred, attn_weight`, the target score-map construction (`attn_weight_tar`
  keeps, per sample, the score map of its last (target) item,
  `attn_weight[cur_num_item_sum + num_item - 1]`), and the min-max MSE
  measure (`F.mse_loss`, `reduction="none"` then `.mean()`, commit weight
  default 0.01). The rest of the training step is omitted and the parameters
  are reduced accordingly.
- `prepare_attn_weight_loss_sample_180d2a0` — the same construction (commit
  `180d2a0`, paired with Wan2_1 `5e0385c`), additionally truncating all the
  sample latents to `attn_max_frame_num` (default 6) frames.
- `edit_self_attn_forward_5e0385c` — the whole Wan2_1 `edit_self_attn_forward`
  function (Wan2_1 `wan/modules/attn_func.py`, commit `5e0385c`, adopted by
  main `180d2a0`), kept verbatim: after the RoPE
  application, when the current block is the per-step sampled one and the
  batch contains task 9/10 samples, the target first-frame tokens serve as
  queries against all visual tokens of the sample as keys, and the score map
  is computed with `scaled_dot_product_attention` against a `value_ones`
  tensor, reduced per query position (mean over heads, max over key
  positions) and written into the target token slots; the function returns
  `x, attn_weight`.
- `edit_block_self_attn_call_5e0385c` — the block self-attention call
  plumbing (Wan2_1 `wan/modules/na_model_edit.py`, commit `5e0385c`): the
  module now returns `(y, attn_weight)` and receives `n_layer` / `layer_num`
  / `attn_mask_layer_lst`.
- `edit_model_forward_collect_attn_weight_5e0385c` — the model-forward
  sampling and collection (same file/commit): a single block sampled
  uniformly at random per forward (`random.randint(1, n_layer - 1)`, i.e.
  the second block through the last block), the per-block map expanded along
  the latent channel dimension and collected, stacked and averaged, then
  unflattened into a list of `[t, h, w, c]` item maps.
- `modality_mimic_editing_attention_weight_loss` — the necessary parts of
  `edit_training_step` of commit `180d2a0` (paired with Wan2_1 `5e0385c`),
  kept verbatim, including the KL measure: `F.kl_div(input=F.log_softmax(p_i2i),
  target=F.softmax(p_v2v), reduction="batchmean")` over the flattened target
  first-frame maps `attn_weight_tar[0][:1]` and `attn_weight_tar[1]`, gated
  by `use_mimic_latent_edit_loss` and `use_attn_weight_loss`;
  `attn_weight_tar` is obtained from the DiT output as in the `fc6ad26`
  function above.
- `modality_mimic_editing_attention_weight_loss_mse_a02f96e` — the necessary
  parts of `edit_training_step` of commit `a02f96e` (paired with Wan2_1
  `5e0385c`, the pointer left unchanged), kept verbatim, including the MSE
  measure (commit weight default 0.1): the same maps through the `[..., 0]`
  first-frame slice, `F.mse_loss` (`reduction="none"` then `.mean()`). The
  other functions of this commit are the same as those of `180d2a0` (the
  training-side sample construction, up to the truncation range, and the
  Wan2_1 `5e0385c` collection).

```text
total_loss = loss.mean() + mimic_latent_edit_loss
    + attn_mask_outside_loss_weight * attn_mask_outside_loss
    + mimic_attn_weight_edit_loss_weight * mimic_attn_weight_edit_loss
```

## Objective sketch

```text
L_mimic,editing,attn = D_KL(softmax(F(M_v2v,tar-f)) ‖ softmax(F(M_i2i,tar)))
```
