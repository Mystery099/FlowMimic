<h1 align="center">🦋 FlowMimic: Mask-free Visual Editing and Generation with Pixel-pair Warped Flow Field for Online Video Editing Data Generation and Modality Mimicry</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2607.18227" target="_blank"><img src="https://img.shields.io/badge/arXiv-FlowMimic-red.svg" alt="arXiv link"></a>&nbsp;
  <a href="https://huggingface.co/datasets/FlowMimic/Uncompressed" target="_blank"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Page-ff9d00.svg" alt="HuggingFace Page"></a>&nbsp;
  <a href="https://github.com/Mystery099/FlowMimic" target="_blank"><img src="https://img.shields.io/badge/GitHub-Code-blue" alt="GitHub"></a>
</p>

## 📖 Introduction
+ In line with the prevailing direction of vision research, we explore the integration of both generation and editing capabilities for video and image modalities within a single model. Current approaches to collecting video editing data typically depend on labour-intensive, time-consuming curated procedures—involving object mask annotation, the use of error-introducing pair synthesis via I2V model and ControlNet-like guidance, and VLM-based quality filtering or refinement—and demonstrate limited task scalability. As a result, the diversity of editing tasks remains substantially narrower than that available for image editing models. We develop a pixel-pair temporal warped flow field that can directly generate corresponding video editing samples in real time from image editing samples, and we demonstrate across multiple levels of video editing tasks that a model can learn video editing using only such data.

+ We regard the image modality as a particular form of the video modality. Accordingly, we design a modality mimic generation loss and a modality mimic editing loss to relatively align the capabilities—and thereby the output distributions—of the two modalities through mutual imitation.

+ Moreover, language-based visual editing entails the comprehension of the editing instruction and the reference visual content, the localization of the region corresponding to that instruction within the reference visual contents, and the modification of that region alone. Existing approaches predominantly rely on external aids, such as fine-tuning an additional MLLM or explicitly supplying a mask sequence as auxiliary input during inference. In contrast, we aspire for the model to internalize this capability. To that end, we introduce sense-related tasks—for instance, referring expression segmentation—along with corresponding editing-region-aware latent-level loss and attention-level loss.

This repository for now​ provides the implementation of the pixel-pair temporal warped flow field data paradigm and the core losses presented in the main text of the paper. The organized and refactored portions​ of the code would be placed on the ``organize_and_refactor`` branch in the current style — adding existing file contents, adding files to existing subfolders, or creating new subfolders — and we would fix any errors or omissions the organization or refactoring may have introduced as we find them. The code was organized and refactored from the original project remote repositories — the repository before mid-September 2025 and the repository from mid-September 2025 onward.

## 🌱 Start here

| I want to… | Read |
| --- | --- |
| Extend a data task or motion generator | [Data paradigms](src/data_paradigm/README.md) |
| The core losses in the main text of the paper | [Modality mimicry](src/modality_mimicry/README.md) · [Sense losses](src/sense/sense_contour_loss.md) |

## 🍀 Illustrating the Data Paradigm: Single-reference Editing Examples

> The example images below were generated with AI. Our image editing training samples include images with different aspect ratios; these are shown here merely as examples. In our experiments, the video editing training samples are constructed online during training. We therefore cap the number of video frames at 61 due to memory limits. In practice, if online construction were not a strict requirement, these samples could be fully pre-built offline in batches to cover longer sequences — e.g., more than 100 frames — which would speed up training and extend the frame-length range at inference. We recommend this approach.

### Example 1 · Pan Left Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: terracotta mug](assets/examples_data_paradiagm/pan_left/source.png) | ![Target: blue mug](assets/examples_data_paradiagm/pan_left/target.png) |
| **Source image caption:** A red ceramic mug on a wooden table, with a green plant against a sunlit beige wall. | **Target image caption:** A blue ceramic mug on a wooden table, with a green plant against a sunlit beige wall. |

**Editing instruction:** Change the mug from red to blue.

**Use diff captions for the source-target pair.** Keep the wording and sentence
structure identical except for the words that describe the intended edit. Here,
only the color word changes: **red → blue**. For other edits, change only the
relevant attribute or object words and keep all shared descriptions the same.

### Generated video · source (left) - target (right)

[![Aligned source and target video preview](assets/examples_data_paradiagm/pan_left/preview.gif)](assets/examples_data_paradiagm/pan_left/preview.mp4)

**Source video caption:** A red ceramic mug on a wooden table, with a green plant against a sunlit beige wall. The camera pans left.

**Target video caption:** A blue ceramic mug on a wooden table, with a green plant against a sunlit beige wall. The camera pans left.

**`pan_left` · seed `42` · 49 frames · 12 fps.**

**Generate this example** from the repository root:

```bash
python -m pip install -r examples/requirements-data-paradigm.txt
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/pan_left/source.png \
  --target assets/examples_data_paradiagm/pan_left/target.png \
  --motion-type pan_left --seed 42 --num-frames 49 \
  --fps 12 --output outputs/pan_left.mp4
```

### Example 2 · Random Rotation Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: travertine coffee table](assets/examples_data_paradiagm/rotation_random/source.png) | ![Target: green marble coffee table](assets/examples_data_paradiagm/rotation_random/target.png) |
| **Source image caption:** A sculptural low coffee table made of warm matte travertine stone with subtle pores, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. | **Target image caption:** A sculptural low coffee table made of deep forest-green polished marble with delicate pale veining and a refined glossy reflection, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. |

**Editing instruction:** Change only the table material from warm matte travertine stone to deep forest-green polished marble.

**Diff-caption pair:** `warm matte travertine stone` → `deep forest-green polished marble`.

#### Generated video · source (left) - target (right)

[![Rotation-edit source and target video preview](assets/examples_data_paradiagm/rotation_random/preview.gif)](assets/examples_data_paradiagm/rotation_random/rotation_random.mp4)

**Source video caption:** A sculptural low coffee table made of warm matte travertine stone with subtle pores, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. The camera rotates randomly.

**Target video caption:** A sculptural low coffee table made of deep forest-green polished marble with delicate pale veining and a refined glossy reflection, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. The camera rotates randomly.

**`random_rotation` · seed `31415` · 25 frames · 12 fps.**

**Generate this example** from the repository root:

```bash
python -m pip install -r examples/requirements-data-paradigm.txt
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/rotation_random/source.png \
  --target assets/examples_data_paradiagm/rotation_random/target.png \
  --motion-type random_rotation --seed 31415 --num-frames 25 \
  --fps 12 --output outputs/random_rotation.mp4
```

### Example 3 · Stretch-global Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: white Carrara marble Greek winged angel](assets/examples_data_paradiagm/stretch_global/source.png) | ![Target: translucent glass Greek winged angel](assets/examples_data_paradiagm/stretch_global/target.png) |
| **Source image caption:** A classical Greek winged angel statue carved from warm white Carrara marble with subtle gray veining and a matte honed finish, displayed on a pale stone pedestal in a warm ivory museum gallery. | **Target image caption:** A classical Greek winged angel statue made from clear translucent pale-aqua glass with realistic refraction, glossy highlights, and subtle internal reflections, displayed on a pale stone pedestal in a warm ivory museum gallery. |

**Editing instruction:** Replace the angel statue material from white Carrara marble with translucent pale-aqua glass.

**Diff-caption pair:** `warm white Carrara marble with subtle gray veining and a matte honed finish` → `clear translucent pale-aqua glass with realistic refraction, glossy highlights, and subtle internal reflections`.

#### Generated video · source (left) - target (right)

[![Stretch-global source and target video preview](assets/examples_data_paradiagm/stretch_global/preview.gif)](assets/examples_data_paradiagm/stretch_global/stretch_global.mp4)

**Source video caption:** A classical Greek winged angel statue carved from warm white Carrara marble with subtle gray veining and a matte honed finish, displayed on a pale stone pedestal in a warm ivory museum gallery. The image stretches globally.

**Target video caption:** A classical Greek winged angel statue made from clear translucent pale-aqua glass with realistic refraction, glossy highlights, and subtle internal reflections, displayed on a pale stone pedestal in a warm ivory museum gallery. The image stretches globally.

**`stretch_global` (stretch-global) · seed `2718` · 37 frames · 12 fps.**

**Generate this example** from the repository root:

```bash
python -m pip install -r examples/requirements-data-paradigm.txt
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/stretch_global/source.png \
  --target assets/examples_data_paradiagm/stretch_global/target.png \
  --motion-type stretch_global --seed 2718 --num-frames 37 \
  --fps 12 --output outputs/stretch_global.mp4
```

### Example 4 · Random Zoom Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: strawberry on a ceramic pedestal plate](assets/examples_data_paradiagm/zoom_random/source.png) | ![Target: watermelon slice on a ceramic pedestal plate](assets/examples_data_paradiagm/zoom_random/target.png) |
| **Source image caption:** A ripe red strawberry with green leaves on a cream ceramic pedestal plate against a soft peach studio background. | **Target image caption:** A triangular watermelon slice with red flesh, black seeds, and a green rind on a cream ceramic pedestal plate against a soft peach studio background. |

**Editing instruction:** Replace the strawberry with a triangular watermelon slice.

**Diff-caption pair:** `red strawberry with green leaves` → `triangular watermelon slice with red flesh, black seeds, and a green rind`.

#### Generated video · source (left) - target (right)

[![Zoom-random source and target video preview](assets/examples_data_paradiagm/zoom_random/preview.gif)](assets/examples_data_paradiagm/zoom_random/zoom_random.mp4)

**Source video caption:** A ripe red strawberry with green leaves on a cream ceramic pedestal plate against a soft peach studio background. The camera zooms randomly.

**Target video caption:** A triangular watermelon slice with red flesh, black seeds, and a green rind on a cream ceramic pedestal plate against a soft peach studio background. The camera zooms randomly.

**`zoom_random` · seed `2026` · 81 frames · 12 fps.**

**Generate this example** from the repository root:

```bash
python -m pip install -r examples/requirements-data-paradigm.txt
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/zoom_random/source.png \
  --target assets/examples_data_paradiagm/zoom_random/target.png \
  --motion-type zoom_random --seed 2026 --num-frames 81 \
  --motion-params '{"min_scale": 0.4, "max_scale": 1.6}' \
  --fps 12 --output outputs/zoom_random.mp4
```

### Example 5 · Stretch-local Motion · Head Replacement

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: fox-headed figure in a cream linen suit](assets/examples_data_paradiagm/stretch_local/source.png) | ![Target: rabbit-headed figure in a cream linen suit](assets/examples_data_paradiagm/stretch_local/target.png) |
| **Source image caption:** An elegant anthropomorphic adult figure with a realistic red fox head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. | **Target image caption:** An elegant anthropomorphic adult figure with a realistic white rabbit head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. |

**Editing instruction:** Replace only the red fox head and neck fur with a white rabbit head and neck fur. Preserve the suit, shirt, shoulders, lighting, background, framing, and all other visual content.

**Diff-caption pair:** `red fox head` → `white rabbit head`.

#### Generated video · source (left) - target (right)

[![Stretch-local head-replacement source and target video preview](assets/examples_data_paradiagm/stretch_local/preview.gif)](assets/examples_data_paradiagm/stretch_local/stretch_local.mp4)

**Source video caption:** An elegant anthropomorphic adult figure with a realistic red fox head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. The camera stretches locally.

**Target video caption:** An elegant anthropomorphic adult figure with a realistic white rabbit head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. The camera stretches locally.

**`stretch_local` · seed `2027` · 81 frames · 12 fps.**

**Generate this example** from the repository root:

```bash
python -m pip install -r examples/requirements-data-paradigm.txt
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/stretch_local/source.png \
  --target assets/examples_data_paradiagm/stretch_local/target.png \
  --motion-type stretch_local --seed 2027 --num-frames 81 \
  --fps 12 --output outputs/stretch_local.mp4
```

The MP4 places **source video on the left and target video on the right**, with
identical motion on both sides. A JSON file beside it records the inputs and
settings. The default preview uses at most 512 pixels per image edge; change
`--size` to control resolution. Use your own equally sized, corresponding editing
pair by replacing `--source` and `--target`.

```bash
python examples/generate_video_pair.py --list-motions
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/pan_left/source.png \
  --target assets/examples_data_paradiagm/pan_left/target.png \
  --motion-type pan_random --seed 7 --num-frames 81 \
  --output outputs/pan_random.mp4
```

### Available motion types

The standard paired-video example supports **39 motion types**. Use any exact
name below with `--motion-type`; `--help` and `--list-motions` show the same list.

| Motion family | Available `--motion-type` values |
| --- | --- |
| Pan | `pan_left`, `pan_right`, `pan_up`, `pan_down`, `pan_random` |
| Reveal pan | `pan_left_reveal`, `pan_right_reveal`, `pan_up_reveal`, `pan_down_reveal`, `pan_random_reveal` |
| Zoom | `zoom_in`, `zoom_out`, `zoom_random` |
| Rotation | `anticlockwise_rotation`, `clockwise_rotation`, `random_rotation` |
| Elastic | `elastic_motion` |
| Stretch | `stretch_global`, `stretch_local` |
| Pan + global stretch | `pan_down_stretch_global`, `pan_up_stretch_global`, `pan_left_stretch_global`, `pan_right_stretch_global` |
| Zoom + global stretch | `zoom_in_stretch_global`, `zoom_out_stretch_global`, `zoom_random_stretch_global` |
| Rotation + global stretch | `clockwise_rotation_stretch_global`, `anticlockwise_rotation_stretch_global`, `random_rotation_stretch_global` |
| Pan + local stretch | `pan_down_stretch_local`, `pan_up_stretch_local`, `pan_left_stretch_local`, `pan_right_stretch_local` |
| Zoom + local stretch | `zoom_in_stretch_local`, `zoom_out_stretch_local`, `zoom_random_stretch_local` |
| Rotation + local stretch | `clockwise_rotation_stretch_local`, `anticlockwise_rotation_stretch_local`, `random_rotation_stretch_local` |

[Example images and usage](assets/examples_data_paradiagm/README.md)

## 🍂 Core loss implementations in the main text of the paper

| Paper section | Implementation |
| --- | --- |
| §3.3 First Frame Modality Mimic Loss | [modality mimicry](src/modality_mimicry/README.md) |
| §3.4 Sense Losses | [sense contour loss](src/sense/sense_contour_loss.md) · [sense text cross attention map loss](src/sense/sense_text_cross_attn_map_loss.md) |

## 🙏 Acknowledgments

This work builds upon the [Wan2.1](https://github.com/Wan-Video/Wan2.1) video generation models, for which we are grateful to the authors.

The organization of this repository and the substantial refactor of the original codes were carried out with the assistance of DeepSeek-V4-Pro, for which thanks are expressed. Should any errors, missing parts or unclear passages remain — for instance, some auto-generated comments and markdowns — they will be corrected in subsequent revisions. Since early October 2026, all the code — including the video editing sample examples in this README and the implementations in both the main text and the appendix of the paper — has been organized and refactored intermittently, and for now we refactor part of it in this repository in a simplified, consolidated form.

## 🌿 Citation 
If you find this research useful for your work, or you would like to build upon the findings or contents described herein, the following BibTeX could be used for citation:

```bibtex
@article{zhang2026flowmimic,
  title   = {FlowMimic: Mask-free Visual Editing and Generation with Pixel-pair Warped Flow Field for Online Video Editing Data Generation and Modality Mimicry},
  author  = {Zhang, Dingyun and Gong, Lixue and Liu, Wei},
  journal = {arXiv preprint arXiv:2607.18227},
  year    = {2026}
}
```