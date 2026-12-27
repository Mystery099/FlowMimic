# First Frame Self-attention Sense Confinement

Core code of the **First Frame Self-attention Sense Confinement** (paper
§C.17 "Miscellaneous Insights", explored in December
2025). An attention-level auxiliary loss that improves the model's ability
to localize the visual editing region corresponding to the editing
instruction. It employs the referring expression segmentation (RES) image
editing samples and the corresponding online-generated referring video
object segmentation (RVOS) video editing samples of paper Sec. 3.4; in the
code these are the task 9 samples, whose ground-truth first frame sense
contour mask is the sample's `ori_mask`.

For each training sample the DiT exposes a target-to-all attention map
A^attn of the target element, computed with the same procedure as the
spatial self-attention score map of Sec. C.3: within the self-attention
layer of a single DiT block sampled uniformly at random at each training
step, the first frame target tokens serve as queries against all visual
tokens of the sample as keys, and the per-head score map is reduced per
query position by the mean over the attention heads and the maximum over
all key positions. The resulting per-query strengths are
unflattened into the patchified latent map (h_p × w_p, a factor of 16
downsampled from pixel space), bilinearly upsampled to the full pixel
resolution, min-max normalized to [0, 1] and binarized at the threshold
0.5, giving the binary attention map A; M_0 denotes the ground-truth first
frame sense contour mask.

The loss had two variants, both penalizing the attention mass that falls
outside the ground-truth referring expression segmentation mask: first an
MSE measure, subsequently replaced by an area-normalized
formulation that measures the fraction of the first frame
target attention leaking beyond the ground-truth editing region. Within a
batch the loss is averaged over the task 9 samples, with the config weight
`attn_mask_outside_loss_weight` (default 0.1).

The score map is collected inside the DiT (Wan2_1 submodule), which returns
`attn_weight`. Before settling on the self-attention, cross-attention-based
collection was also tried: the earliest version collected the map in the
T2V cross-attention of the last block with the mean-over-heads reduction
(Wan2_1 commit `afe239ab`, December 9, 2025), and a further cross-attention
trial widened the collection to every block, stacking and averaging the
per-block maps.

| main-repo commit | submodule commit | change |
| --- | --- | --- |
| `5fef56f` (2025-12-09) | `afe239ab` (2025-12-09) | the loss is introduced: the DiT returns the target first frame attention map collected in the T2V cross-attention of the last block (`attn_weight`), and the training step penalizes the binarized attention outside the ground-truth sense contour mask with the MSE measure |
| `180d2a0` (2025-12-23) | `5e0385c` (2025-12-23) | the map moves to the self-attention of a single randomly sampled block (mean over heads / max over key positions) and the loss becomes the area-normalized measure |

## Files

[`first_frame_self_attention_sense_confinement.py`](first_frame_self_attention_sense_confinement.py) — First Frame Self-attention Sense Confinement, one function group per commit along the training pipeline

- `prepare_sense_confinement_gt_attn_mask_tar` — the training-step
  ground-truth mask extraction (commit `5fef56f`, unchanged at `180d2a0`):
  for the task 9 samples the ground-truth first frame sense contour mask is
  taken from `sample["ori_mask"]` into the per-batch `gt_attn_mask_tar`
  list.
- `NaWanT2VCrossAttention_afe239ab` — the whole Wan2_1
  `NaWanT2VCrossAttention` class (commit `afe239ab`, adopted by main
  `5fef56f`), kept verbatim: at the last block (`layer_num == n_layer - 1`)
  for task 9 samples the target-to-target-context score map is computed
  with `scaled_dot_product_attention` against a `value_ones` tensor and
  reduced by `.mean(1)[0, :, 0]`; the cross-attention returns
  `x, attn_weight`.
- `edit_block_cross_attn_ffn_afe239ab` — the block plumbing (same commit):
  the cross-attention module returns `(x_cross, attn_weight)` and receives
  the collection arguments; the block returns `x, attn_weight`.
- `edit_model_forward_collect_attn_weight_afe239ab` — the model-forward
  collection (same commit): the block loop passes `n_layer` / `layer_num`
  through, the map is expanded along the latent channel dimension and
  unflattened into the per-item `[t, h, w, c]` maps.
- `first_frame_self_attn_sense_confinement_loss_mse_5fef56f` — the complete
  `edit_training_step` excerpt (commit `5fef56f`, paired with Wan2_1
  `afe239ab`), signature and body kept verbatim: the unflattening of the
  text embeddings and noised latents, the DiT call under
  `torch.cuda.amp.autocast` returning `pred, attn_weight`, the `pred`
  rearrangement / flattening, and the per-sample MSE measure — the target
  first frame attention map is bilinearly upsampled by the patchify factor
  16, min-max normalized and binarized at 0.5; `MSELoss` over the binary
  intersection with the outside of the ground-truth mask, averaged over the
  task 9 samples; returns `pred, attn_mask_outside_loss`.
- `get_target_ref_item_len` — the Wan2_1 helper (commit
  `5e0385c`), kept verbatim: partitions the per-item sequence lengths into
  the reference items and the target item of each sample.
- `edit_self_attn_forward_5e0385c` — the whole Wan2_1
  `edit_self_attn_forward` function (commit `5e0385c`, adopted by
  main `180d2a0`), kept verbatim: after the RoPE application, for task 9 /
  10 samples the target first-frame tokens serve as queries against all
  visual tokens of the sample as keys, the score map is computed with
  `scaled_dot_product_attention` against a `value_ones` tensor, reduced per
  query position by `.mean(1)[0, :, :].max(-1)[0]` (mean over heads, max
  over key positions), and the function returns
  `x, attn_weight`.
- `edit_block_forward_5e0385c` — the whole Wan2_1 `edit_block_forward`
  function (same commit), kept verbatim: the self-attention module returns
  `(y, attn_weight)` and receives `n_layer` / `layer_num` /
  `attn_mask_layer_lst`; the block returns `x, attn_weight`.
- `edit_model_forward_collect_attn_weight_5e0385c` — the model-forward
  sampling and collection (same commit): a single block sampled uniformly
  at random per forward (`attn_mask_layer_lst = [random.randint(1, n_layer
  - 1)]`), the collected maps stacked and averaged, unflattened into the
  per-item `[t, h, w, c]` maps and returned as the model output.
- `first_frame_self_attn_sense_confinement_loss_180d2a0` — the complete
  `edit_training_step` excerpt (commit `180d2a0`, paired
  with Wan2_1 `5e0385c`), signature and body kept verbatim: the same
  unflattening / DiT call / rearrangement as the `5fef56f` form, then the
  area-normalized measure — the squared binary intersection is summed and
  divided by the outside region area (`+ 1e-8`), guarded by `9 in
  sample_task_ids`, averaged over the task 9 samples; returns `pred,
  attn_mask_outside_loss`.

The training objective line was

```text
total_loss = loss.mean() + mimic_latent_edit_loss
    + attn_mask_outside_loss_weight * attn_mask_outside_loss
    + mimic_attn_weight_edit_loss_weight * mimic_attn_weight_edit_loss
```

## Objective sketch

```text
A^attn_i = max_k ( (1/n_h) * sum_j A_v2v,tar-f^(l)[j, i, k] )     

L_sense,attn,out,mse  = (1/hw) * sum_i (A~_i * (1 - M_0,i))^2    

L_sense,attn,out,area = sum_i 1{A_i=1} * 1{M_0,i=0}
                        / (sum_i 1{M_0,i=0} + eps)            
```
