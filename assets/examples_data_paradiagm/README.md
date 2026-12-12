# Example editing pairs

[Repository](../../README.md)

We take single-reference editing as an example.

## Example 1 · Pan Left Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: terracotta mug](pan_left/source.png) | ![Target: blue mug](pan_left/target.png) |
| **Source image caption:** A red ceramic mug on a wooden table, with a green plant against a sunlit beige wall. | **Target image caption:** A blue ceramic mug on a wooden table, with a green plant against a sunlit beige wall. |

**Editing instruction:** Change the mug from red to blue.

**Use diff captions for the source-target pair.** Keep the wording and sentence
structure identical except for the words that describe the intended edit. Here,
only the color word changes: **red → blue**. For other edits, change only the
relevant attribute or object words and keep all shared descriptions the same.

### Generated video · source (left) - target (right)

[![Aligned source and target video preview](pan_left/preview.gif)](pan_left/preview.mp4)

**Source video caption:** A red ceramic mug on a wooden table, with a green plant against a sunlit beige wall. The camera pans left.

**Target video caption:** A blue ceramic mug on a wooden table, with a green plant against a sunlit beige wall. The camera pans left.

**`pan_left` · seed `42` · 49 frames · 12 fps.**
[Open or download the MP4](pan_left/preview.mp4).
The animation above previews the generated video; the MP4 retains its full
1024 × 512 output resolution.

## Example 2 · Random Rotation Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: travertine coffee table](rotation_random/source.png) | ![Target: green marble coffee table](rotation_random/target.png) |
| **Source image caption:** A sculptural low coffee table made of warm matte travertine stone with subtle pores, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. | **Target image caption:** A sculptural low coffee table made of deep forest-green polished marble with delicate pale veining and a refined glossy reflection, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. |

**Editing instruction:** Change only the table material from warm matte travertine stone to deep forest-green polished marble.

**Diff-caption pair:** `warm matte travertine stone` → `deep forest-green polished marble`.

#### Generated video · source (left) - target (right)

[![Rotation-edit source and target video preview](rotation_random/preview.gif)](rotation_random/rotation_random.mp4)

**Source video caption:** A sculptural low coffee table made of warm matte travertine stone with subtle pores, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. The camera rotates randomly.

**Target video caption:** A sculptural low coffee table made of deep forest-green polished marble with delicate pale veining and a refined glossy reflection, in a sunlit modern gallery with a linen book and a small branch in a ceramic cup. The camera rotates randomly.

**`random_rotation` · seed `31415` · 25 frames · 12 fps.** [Open or download the MP4](rotation_random/rotation_random.mp4).

## Example 3 · Stretch-global Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: white Carrara marble Greek winged angel](stretch_global/source.png) | ![Target: translucent glass Greek winged angel](stretch_global/target.png) |
| **Source image caption:** A classical Greek winged angel statue carved from warm white Carrara marble with subtle gray veining and a matte honed finish, displayed on a pale stone pedestal in a warm ivory museum gallery. | **Target image caption:** A classical Greek winged angel statue made from clear translucent pale-aqua glass with realistic refraction, glossy highlights, and subtle internal reflections, displayed on a pale stone pedestal in a warm ivory museum gallery. |

**Editing instruction:** Replace the angel statue material from white Carrara marble with translucent pale-aqua glass.

**Diff-caption pair:** `warm white Carrara marble with subtle gray veining and a matte honed finish` → `clear translucent pale-aqua glass with realistic refraction, glossy highlights, and subtle internal reflections`.

#### Generated video · source (left) - target (right)

[![Stretch-global source and target video preview](stretch_global/preview.gif)](stretch_global/stretch_global.mp4)

**Source video caption:** A classical Greek winged angel statue carved from warm white Carrara marble with subtle gray veining and a matte honed finish, displayed on a pale stone pedestal in a warm ivory museum gallery. The image stretches globally.

**Target video caption:** A classical Greek winged angel statue made from clear translucent pale-aqua glass with realistic refraction, glossy highlights, and subtle internal reflections, displayed on a pale stone pedestal in a warm ivory museum gallery. The image stretches globally.

**`stretch_global` · seed `2718` · 37 frames · 12 fps.** [Open or download the MP4](stretch_global/stretch_global.mp4).

## Example 4 · Random Zoom Motion

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: strawberry on a ceramic pedestal plate](zoom_random/source.png) | ![Target: watermelon slice on a ceramic pedestal plate](zoom_random/target.png) |
| **Source image caption:** A ripe red strawberry with green leaves on a cream ceramic pedestal plate against a soft peach studio background. | **Target image caption:** A triangular watermelon slice with red flesh, black seeds, and a green rind on a cream ceramic pedestal plate against a soft peach studio background. |

**Editing instruction:** Replace the strawberry with a triangular watermelon slice.

**Diff-caption pair:** `red strawberry with green leaves` → `triangular watermelon slice with red flesh, black seeds, and a green rind`.

#### Generated video · source (left) - target (right)

[![Zoom-random source and target video preview](zoom_random/preview.gif)](zoom_random/zoom_random.mp4)

**Source video caption:** A ripe red strawberry with green leaves on a cream ceramic pedestal plate against a soft peach studio background. The camera zooms randomly.

**Target video caption:** A triangular watermelon slice with red flesh, black seeds, and a green rind on a cream ceramic pedestal plate against a soft peach studio background. The camera zooms randomly.

**`zoom_random` · seed `2026` · 81 frames · 12 fps.** [Open or download the MP4](zoom_random/zoom_random.mp4).

### Example 5 · Stretch-local Motion · Head Replacement

| Source · before editing | Target · after editing |
| :---: | :---: |
| ![Source: fox-headed figure in a cream linen suit](stretch_local/source.png) | ![Target: rabbit-headed figure in a cream linen suit](stretch_local/target.png) |
| **Source image caption:** An elegant anthropomorphic adult figure with a realistic red fox head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. | **Target image caption:** An elegant anthropomorphic adult figure with a realistic white rabbit head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. |

**Editing instruction:** Replace only the red fox head and neck fur with a white rabbit head and neck fur. Preserve the suit, shirt, shoulders, lighting, background, framing, and all other visual content.

**Diff-caption pair:** `red fox head` → `white rabbit head`.

#### Generated video · source (left) - target (right)

[![Stretch-local head-replacement source and target video preview](stretch_local/preview.gif)](stretch_local/stretch_local.mp4)

**Source video caption:** An elegant anthropomorphic adult figure with a realistic red fox head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. The camera stretches locally.

**Target video caption:** An elegant anthropomorphic adult figure with a realistic white rabbit head, wearing a cream linen double-breasted suit and ivory shirt against a softly textured sage-green studio background. The camera stretches locally.

**`stretch_local` · seed `2027` · 81 frames · 12 fps.** [Open or download the MP4](stretch_local/stretch_local.mp4).

From the repository root:

```bash
python -m pip install -r examples/requirements-data-paradigm.txt
python examples/generate_video_pair.py \
  --source assets/examples_data_paradiagm/pan_left/source.png \
  --target assets/examples_data_paradiagm/pan_left/target.png \
  --motion-type pan_left --seed 42 --num-frames 49 \
  --fps 12 --output outputs/data_paradigm.mp4
```

The MP4 places **source video on the left and target video on the right**, with
identical motion on both sides. A JSON file beside it records the inputs and
settings. Use your own equally sized, corresponding editing pair by replacing
`--source` and `--target`.
