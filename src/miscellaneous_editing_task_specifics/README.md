# Miscellaneous Editing Task Specifics

Core code of the three edit-side sub-tasks in paper §3.6
(**Miscellaneous editing task specifics**): the **Video Inpainting Task**,
the **Video Expanding Task (outpainting)** and the **I2V Task**. On the
edit side these task-specific schemes are applied during sample preparation
(`prepare_edit_shots_input`):

1. **Video Inpainting Task** — a black region is carved into the reference
   (`moving_random_rectangle` / `fixed_random_rectangle` crop modes) and the
   sample's caption is switched to the inpainting caption
   (`online_caption_inpaint_black`), so the model fills the black region from
   the visible context.
2. **Video Expanding Task (outpainting)** — the reference video is decoded,
   randomly cropped to a smaller window (`random_crop_video`) and re-encoded;
   `apply_crop_mode` then decides whether the target is a reconstruction
   (`recon`), a black-region inpainting, or a single-image reference.
3. **I2V Task** — the reference is a single image (`num_items == 2`), built by
   the `i2v` crop mode.

## Files

The core code is split into two files, the trainer-side sample-preparation
branches and the dataset reader:

[`video_inpainting_expanding_i2v.py`](video_inpainting_expanding_i2v.py) — the sample-preparation branches and their helpers

- `expand_video_branch` — the `elif "expand_video" in sample` branch: appends
  the flagged sample to `t_batch` and caches it in `motion_sample_cache` while
  the motion batch is not full (`motion_sample < t_batch_motion_size`, default
  3).
- `outpaint_region_branch` — the `elif "outpaint_region" in sample` branch:
  re-samples the reference latent (`vae_sample_single`), decodes it to pixel
  space, randomly crops it with `random_crop_video`, re-encodes it back to a
  latent and stores the resulting `crop_mode` on the sample.
- `apply_crop_mode` — the crop-mode handling: `i2v` keeps a single-image
  reference (`num_items = 2`, `online_caption_ref_sin` caption); `recon`
  duplicates the caption and latent for reconstruction;
  `moving_random_rectangle` / `fixed_random_rectangle` switch to the
  inpainting caption `online_caption_inpaint_black` so the black region is
  filled; other crop modes leave the sample unchanged.
- `append_outpaint_to_t_batch` — the tail of the `outpaint_region` branch:
  appends the cropped sample to `t_batch` while the motion batch is not full.
- `update_ori_mask_cache` — the `if "ori_mask0" in sample` cache update of
  the training-step sample traversal: walks the batch and appends each such
  sample's `ori_mask0` mask to `ori_mask_cache` (max length 3);
  the masks are constructed dataset-side as `ori_mask0`
  (`data_paradigm/datasets/sense.py` L431), and the cache feeds the
  `random_df0` crop mode.
- `random_crop_video` — the outpainting crop. Samples a `crop_mode` from a
  weighted list and builds the cropped video accordingly (random windows,
  fixed side/centre strips, a moving rectangle, a fixed rectangle, the `i2v`
  black passthrough, the `recon` passthrough, and the deforming-polygon modes
  `random_df` / `random_df0`, the latter falling back to
  `fixed_random_rectangle` when the cache is empty); returns
  `(cropped_video, crop_mode)`.
- The private polygon helpers — `_distribute` (frames across segments),
  `_make_polygon_concave`, `_smooth_polygon`, `_add_random_occlusion`,
  `_reduce_random_occlusion`.
- The VAE round-trip helpers — `vae_sample_single`, `vae_encode`,
  `vae_decode`.

[`video_inpainting_expanding_i2v_dataset.py`](video_inpainting_expanding_i2v_dataset.py) — the original data-pipeline reader

- `VideoParquetDatasetSingleShotWanEditInpaintingExpandingI2V` — the most original
  source that constructs the outpaint-region and expand-video samples
  consumed by the trainer branches above (kept verbatim, its project-internal
  imports retained); its `__iter__` builds the `outpaint_region` /
  `expand_video` flagged samples together with the corresponding inpainting /
  outpainting captions.
- `random_crop_latent` — the dataset-side latent crop (`random` /
  `fixed_width` / `fixed_height`).
- `_decode_frames` / `_decode_video` — the frame/video decoding helpers.

All the trainer-side code is extracted verbatim (modulo `self.*` →
function-parameter conversion) from `projects/wan2_1/train_wan_uive.py`,
class `MultiShotVideoDiffusionTrainer`: the `expand_video` branch (L184-190)
and `outpaint_region` branch (L191-222, crop-mode handling L205-219) of
`prepare_edit_shots_input`, the `ori_mask0` cache update (L364-367),
`random_crop_video` (L511-946) with its private helpers (L948-1182), and
`vae_sample_single` (L2005-2028) / `vae_encode` (L2030-2043) /
`vae_decode` (L3184-3226).
