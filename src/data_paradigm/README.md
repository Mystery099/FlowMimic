# Data paradigms

This package constructs training samples from image-editing pairs and video
records. Class docstrings describe each variant's role and conditioning order;
the historical class names are retained for configuration compatibility.

| Directory | Responsibility | Starting points |
| --- | --- | --- |
| `datasets/` | Build task-specific image samples and synthesize editing videos from still-image pairs. | [Single-reference editing](datasets/ref_sin.py), [first-frame propagation](datasets/ffp.py) |
| `generators/` | Sample motion and render images through per-frame sampling grids. | [Shared motion interface](generators/_base_generator.py), [standard motion](generators/ref_sin.py), [recamera](generators/recamera.py) |
| `readers/` | Shared image-editing formatters that convert stored records into reference/target conditioning items. | [Edit formatters](readers/edit_formatters.py) |

For the mathematical definitions of the shared motion and warping, see the
pixel-pair temporal warped flow field section of the paper (arXiv:2607.18227).

## Try a source-target pair

Select a motion type, seed, and frame count and save an aligned side-by-side
MP4 with `generate_video_pair`. That entry point preserves image size even
for one frame; the training `generate_motion_videos` entry point retains its
separate single-frame augmentation behavior.

## Naming and task variants

- `EditImageShotsDataset_*` constructs image-editing samples. A name containing
  `first_frame_propagation` does not itself imply that the image class creates a
  video.
- `EditImageShotsDatasetNf_*` constructs synthetic clips from images. The
  reference selection, motion generator, and task-eligibility checks are specific
  to each class; auxiliary references can remain single-frame images.
- `ref_sin` denotes single-reference editing and `ref_mul` multi-reference editing.
  A selected source image and an auxiliary subject/style reference have different
  roles even when both appear before the target.
- First-frame propagation conditions on a source video and an edited first frame
  to predict the edited video. In the active propagation branches, the dataset
  copies that edited frame from the synthesized target clip.

## Sample and tensor conventions

Image-editing formatters generally provide
`(items, edit_tags, edit_caption, output_caption, custom_tags)`. The mask-reader
override `EditImageShotsDatasetMask` retains a separate two-value
`(items, edit_tags)` contract. A formatter must match its reader.

| Field or value | Meaning |
| --- | --- |
| `frames` | Ordered item list, with references before the final target; each tensor is `[C, T, H, W]`, with `T=1` for an image. |
| `online_caption` | Captions/instructions associated with the constructed items; content and dropout depend on the task. |
| `online_caption_ori` | Original caption list retained by variants that support mimicry conditioning; it is not present in every reader. |
| `ref_image_index` | Selected editable source among the references, when provided. Auxiliary references need not share its geometry. |
| `latent`, `text_emb` with `fake_latent` / `fake_txt_emb` | Placeholder tensors for workload estimation. Their uninitialized values are not encoded image or text features. |
| `latents` in offline readers | Per-item encoded latent tensors, commonly `[T, H, W, C]`. |
| `clip_n_frames` | Temporal bookkeeping consumed by batching/training. Several paths use latent-frame counts, while some image-derived paths initialize placeholder counts; inspect the producing method instead of treating this as raw video length. |

The image-derived readers use the fake flags to distinguish workload placeholders
from features that must be encoded later. Spatial sizes and frame counts can
change when a task reorders references or synthesizes clips; downstream code must
respect the final item list and the producer's metadata contract.

## Motion-generator conventions

The usual input is a list of `[C, 1, H, W]` images with one requested frame count
per item. The output is a list of `[C, T, H, W]` clips and a motion label. The global
and recamera variants return **per-item label lists** instead. Their historical
return annotations do not fully express this difference.

The shared generator reuses a trajectory seed for multi-frame items. Its
single-frame branch applies a separate zoom/crop augmentation; this does not
promise pixel alignment of auxiliary references. The recamera generator uses a
light source trajectory and a shared reference/target trajectory. The LIM
implementation defaults to still-frame repetition and currently requires every
requested frame count to exceed one.

Motion sampling uses Python, NumPy, and/or Torch randomness depending on the
path. Passing a generator's `random_seed` can reset the global Python RNG; it is
not an independent per-instance RNG. Preserve RNG call order when refactoring.
