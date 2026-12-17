"""Miscellaneous editing task specifics (§3.6) — video inpainting / expanding / I2V.

Paper §3.6 "Miscellaneous editing task specifics" covers three sub-tasks on
the edit side:

- **Video Inpainting Task** — zero out a masked region of the reference
  elements so the model fills the hole from the visible context.
- **Video Expanding Task (outpainting)** — the reference video is decoded,
  randomly cropped to a smaller window and re-encoded (``random_crop_video``);
  the crop mode decides whether the target is the clean ref, a reconstruction
  or a black-region inpainting (``expand_video`` / ``outpaint_region``
  branches).
- **I2V Task** — the reference is a single image (``num_items == 2``).

All code is extracted verbatim (modulo ``self.*`` → function-parameter
conversion, see each docstring) from
``projects/wan2_1/train_wan_uive.py``, class
``MultiShotVideoDiffusionTrainer``:

- sample-prep branches: method ``prepare_edit_shots_input`` (L163-509); the
  extracted ``expand_video`` branch is L184-190, the ``outpaint_region``
  branch L191-222 (crop-mode handling L205-219), the inpainting ``mask``
  branches L266-284, the ``ori_mask0`` cache update L364-367.
- ``random_crop_video``: L511-946 (plus its private helpers L948-1182).
- ``vae_sample_single`` (L2005-2028), ``vae_encode`` (L2030-2043),
  ``vae_decode`` (L3184-3226).
"""

import random

import cv2
import numpy as np
import torch
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from einops import rearrange
from omegaconf import ListConfig
from torch import Tensor
from typing import List


# ---------------------------------------------------------------------------
# §3.6 sample-prep branches — `prepare_edit_shots_input`
# ---------------------------------------------------------------------------

def expand_video_branch(sample, motion_sample, t_batch_motion_size, t_batch, motion_sample_cache):
    """The ``elif "expand_video" in sample`` branch.

    From ``train_wan_uive.py`` L184-190: a sample flagged with
    ``expand_video`` is appended to ``t_batch`` and cached in
    ``motion_sample_cache`` while the motion batch is not full.

    ``self.*`` mapping: ``t_batch_motion_size`` =
    ``self.config.training.get("t_batch_motion_size", 3)``;
    ``motion_sample_cache`` = ``self.motion_sample_cache``.
    """
    if motion_sample < t_batch_motion_size:
        t_batch.append(sample)
        motion_sample_cache.append(sample)
        if len(motion_sample_cache) > 3:
            del motion_sample_cache[0]
        motion_sample += 1
    return motion_sample


def outpaint_region_branch(
    sample, vae_sample_single, vae_decode, vae_encode, random_crop_video, device
):
    """The ``elif "outpaint_region" in sample`` branch.

    From ``train_wan_uive.py`` L191-204: the reference latent is re-sampled,
    decoded to pixel space, randomly cropped by ``random_crop_video`` and
    re-encoded back into a latent; the resulting ``crop_mode`` is stored on
    the sample for ``apply_crop_mode``.

    ``self.*`` mapping: ``vae_sample_single`` = ``self.vae_sample_single``;
    ``vae_decode`` = ``self.vae.decode`` (the raw WanVAE model's decode, not
    the trainer's ``vae_decode`` method); ``vae_encode`` = ``self.vae_encode``;
    ``random_crop_video`` = ``self.random_crop_video``; ``device`` =
    ``get_device()``.
    """
    ref_latent = sample["latents"][0].clone()
    ref_latent = vae_sample_single(ref_latent)
    ref_latent = rearrange(ref_latent, "t h w c -> c t h w").to(device)
    ref_video = vae_decode([ref_latent])[0].float()
    ref_video = (((ref_video.clip(-1, 1) * 0.5 + 0.5) * 255)).round().cpu().numpy().astype(np.uint8)

    cropped_ref_video, crop_mode = random_crop_video(ref_video)
    cropped_ref_video = torch.from_numpy(cropped_ref_video).float() / 127.5 - 1.0
    cropped_ref_latent = vae_encode([cropped_ref_video])[0]
    sample["latents"][0] = cropped_ref_latent

    sample["crop_mode"] = crop_mode
    return sample, crop_mode


def apply_crop_mode(sample, crop_mode):
    """The crop-mode three-way handling (Video Expanding / Inpainting Task).

    From ``train_wan_uive.py`` L205-219: ``none`` keeps the clean reference,
    ``recon`` duplicates the reference caption+latent for reconstruction, and
    ``moving_random_rectangle`` / ``fixed_random_rectangle`` switch to the
    inpainting caption (``online_caption_inpaint_black``) so the black
    cropped region is filled.
    """
    if crop_mode == "i2v":
        sample["num_items"] = 2
        sample["online_caption"] = sample["online_caption_ref_sin"].copy()
        sample["latents"] = sample["latents"][1:].copy()
        sample["none"] = True
    elif crop_mode == "recon":
        sample["num_items"] = 2
        sample["online_caption"] = sample["ori_caption"] + sample["ori_caption"]
        sample["latents"] = sample["latents"][:1].copy() + sample["latents"][:1].copy()
        sample["none"] = True
    elif crop_mode == "moving_random_rectangle" or crop_mode == "fixed_random_rectangle":
        sample["num_items"] = 2
        sample["online_caption"] = sample["online_caption_inpaint_black"].copy()
        sample["latents"] = sample["latents"][:1].copy() + sample["latents"][-1:].copy()
        sample["none"] = True
    return sample


def append_outpaint_to_t_batch(sample, motion_sample, t_batch_motion_size, t_batch):
    """The tail of the ``outpaint_region`` branch.

    From ``train_wan_uive.py`` L220-222: the cropped sample is appended to
    ``t_batch`` while the motion batch is not full.

    ``self.*`` mapping: ``t_batch_motion_size`` =
    ``self.config.training.get("t_batch_motion_size", 3)``.
    """
    if motion_sample < t_batch_motion_size:
        t_batch.append(sample)
        motion_sample += 1
    return motion_sample


def update_ori_mask_cache(batch, ori_mask_cache=[]):
    """The ``if "ori_mask0" in sample`` cache update (Video Expanding Task).

    From ``train_wan_uive.py`` L364-367, the per-sample check of the
    training-step sample traversal: each sample carrying ``ori_mask0``
    appends it to ``ori_mask_cache`` (max length 3); the cache feeds the
    ``random_df0`` crop mode of ``random_crop_video``.

    ``self.*`` mapping: ``ori_mask_cache`` = ``self.ori_mask_cache``
    (initialised empty in ``projects/video_diffusion/train.py`` L198);
    the masks are constructed dataset-side as ``results["ori_mask0"]``
    (``data_paradigm/datasets/sense.py`` L431).
    """
    for i, sample in enumerate(batch):
        if "ori_mask0" in sample:
            ori_mask_cache.append(sample["ori_mask0"])
            if len(ori_mask_cache) > 3:
                del ori_mask_cache[0]
    return ori_mask_cache

# ---------------------------------------------------------------------------
# random_crop_video — the outpainting crop
# ---------------------------------------------------------------------------

def random_crop_video(video: np.ndarray, min_ratio: float = 0.3, max_ratio: float = 0.5, ori_mask_cache=None) -> np.ndarray:
    """Randomly crop a decoded reference video into a masked window.

    From ``train_wan_uive.py`` L511-946. Samples a ``crop_mode`` from a
    weighted list and builds the cropped video accordingly (random windows,
    fixed side/centre strips, a moving rectangle, a fixed rectangle, the
    ``recon`` passthrough, a ``random_df`` deforming polygon and ``random_df0``
    which reuses a cached mask (falling back to ``fixed_random_rectangle``
    when the cache is empty). Despite the annotation, it returns the tuple
    ``(cropped_video, crop_mode)``.

    ``self.*`` mapping: ``ori_mask_cache`` = ``self.ori_mask_cache`` (list of
    cached reference masks, filled by ``update_ori_mask_cache`` from the
    dataset-side ``ori_mask0`` masks); the private helpers ``self._distribute``,
    ``self._make_polygon_concave``, ``self._smooth_polygon``,
    ``self._add_random_occlusion`` and ``self._reduce_random_occlusion`` are
    module-level functions defined in the "Called helpers" section below.
    """
    if video.ndim == 4 and video.shape[0] == 3:
        video = np.transpose(video, (1, 2, 3, 0))
    T, H, W, C = video.shape
    crop_modes = [
        'random', 'fixed_width', 'fixed_height', 'fixed_width_left', 'fixed_width_right', 'fixed_height_top',
        'fixed_height_bottom','cen_random', 'cen_fixed_width', 'cen_fixed_height',
        "i2v", "moving_random_rectangle", "fixed_random_rectangle", "recon", "random_df", "random_df0"
    ]
    weights = [0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 0.6, 11, 1, 15, 0, 0, 0]
    crop_mode = random.choices(crop_modes, weights=weights, k=1)[0]
    if crop_mode == "random_df0" and len(ori_mask_cache) == 0:
        crop_mode = "fixed_random_rectangle"
    black_background = np.zeros_like(video)
    if crop_mode == 'random':
        min_ratio = max(0.1, min(1.0, min_ratio))
        max_ratio = max(min_ratio, min(1.0, max_ratio))
        crop_h_ratio = random.uniform(min_ratio, max_ratio)
        crop_h = int(H * crop_h_ratio)
        crop_w_ratio = random.uniform(min_ratio, max_ratio)
        crop_w = int(W * crop_w_ratio)

        max_top = H - crop_h
        max_left = W - crop_w
        if max_top < 0 or max_left < 0:
            return video
        top = random.randint(0, max_top)
        left = random.randint(0, max_left)
        bottom = top + crop_h
        right = left + crop_w
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background
    elif crop_mode == 'fixed_width':
        crop_w_ratio = random.uniform(1/6, 1/5)
        crop_w = int(W * crop_w_ratio)
        available_space = W - crop_w
        center_start = available_space // 2
        region_size = available_space // 3
        region_size = max(1, region_size)
        min_left = max(0, center_start - region_size // 2)
        max_left = min(available_space, center_start + region_size // 2)

        if min_left >= max_left:
            left = center_start
        else:
            left = random.randint(min_left, max_left)
        right = left + crop_w
        top = 0
        bottom = H
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background

    elif crop_mode == 'fixed_height':
        crop_h_ratio = random.uniform(1/6, 1/5)
        crop_h = int(H * crop_h_ratio)
        available_space = H - crop_h
        center_start = available_space // 2
        region_size = available_space // 3
        region_size = max(1, region_size)
        min_top = max(0, center_start - region_size // 2)
        max_top = min(available_space, center_start + region_size // 2)

        if min_top >= max_top:
            top = center_start
        else:
            top = random.randint(min_top, max_top)
        bottom = top + crop_h
        left = 0
        right = W
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background

    elif crop_mode == 'fixed_width_left':
        crop_w_ratio = random.uniform(1/6, 1/5)
        crop_w = int(W * crop_w_ratio)
        left = 0
        right = crop_w
        top = 0
        bottom = H
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background

    elif crop_mode == 'fixed_width_right':
        crop_w_ratio = random.uniform(1/6, 1/5)
        crop_w = int(W * crop_w_ratio)
        left = W - crop_w
        right = W
        top = 0
        bottom = H
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background

    elif crop_mode == 'fixed_height_top':
        crop_h_ratio = random.uniform(1/6, 1/5)
        crop_h = int(H * crop_h_ratio)
        top = 0
        bottom = crop_h
        left = 0
        right = W
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background

    elif crop_mode == 'fixed_height_bottom':
        crop_h_ratio = random.uniform(1/6, 1/5)
        crop_h = int(H * crop_h_ratio)
        top = H - crop_h
        bottom = H
        left = 0
        right = W
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background

    elif crop_mode == 'cen_random':
        min_ratio = max(0.1, min(1.0, min_ratio))
        max_ratio = max(min_ratio, min(1.0, max_ratio))
        crop_h_ratio = random.uniform(min_ratio, max_ratio)
        crop_h = int(H * crop_h_ratio)
        crop_w_ratio = random.uniform(min_ratio, max_ratio)
        crop_w = int(W * crop_w_ratio)
        crop_h = max(2, crop_h)
        crop_w = max(2, crop_w)
        top = (H - crop_h) // 2
        left = (W - crop_w) // 2
        bottom = top + crop_h
        right = left + crop_w
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background
    elif crop_mode == 'cen_fixed_width':
        crop_w_ratio = random.uniform(1/6, 1/5)
        crop_w = int(W * crop_w_ratio)
        left = (W - crop_w) // 2
        right = left + crop_w
        top = 0
        bottom = H
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background
    elif crop_mode == 'cen_fixed_height':
        crop_h_ratio = random.uniform(1/6, 1/5)
        crop_h = int(H * crop_h_ratio)
        top = (H - crop_h) // 2
        bottom = top + crop_h
        left = 0
        right = W
        black_background[:, top:bottom, left:right, :] = video[:, top:bottom, left:right, :]
        cropped_video = black_background
    elif crop_mode == "i2v":
        cropped_video = black_background
    elif crop_mode == "moving_random_rectangle":
        result_video = video.copy()
        width_len = random.randint(int(0.3 * W), int(0.5 * W))
        height_len = random.randint(int(0.3 * H), int(0.5 * H))
        enter_from_outside = random.random() < 0.1
        if enter_from_outside:
            direction = random.randint(0, 3)
            if direction == 0:
                start_x = -width_len
                start_y = random.randint(0, H - height_len)
                speed_x = random.uniform(W / T * 0.5, W / T * 1.5)
                speed_y = random.uniform(-H / T * 0.5, H / T * 0.5)
            elif direction == 1:
                start_x = W
                start_y = random.randint(0, H - height_len)
                speed_x = random.uniform(-W / T * 1.5, -W / T * 0.5)
                speed_y = random.uniform(-H / T * 0.5, H / T * 0.5)
            elif direction == 2:
                start_x = random.randint(0, W - width_len)
                start_y = -height_len
                speed_x = random.uniform(-W / T * 0.5, W / T * 0.5)
                speed_y = random.uniform(H / T * 0.5, H / T * 1.5)
            else:
                start_x = random.randint(0, W - width_len)
                start_y = H
                speed_x = random.uniform(-W / T * 0.5, W / T * 0.5)
                speed_y = random.uniform(-H / T * 1.5, -H / T * 0.5)
        else:
            speed_x = random.uniform(-W / T * 1.5, W / T * 1.5)
            speed_y = random.uniform(-H / T * 1.5, H / T * 1.5)
            start_x = random.randint(0, W - width_len)
            start_y = random.randint(0, H - height_len)

        for frame_idx in range(T):
            current_x = int(start_x + frame_idx * speed_x)
            current_y = int(start_y + frame_idx * speed_y)
            img_x1 = max(0, current_x)
            img_y1 = max(0, current_y)
            img_x2 = min(W, current_x + width_len)
            img_y2 = min(H, current_y + height_len)
            if img_x1 < img_x2 and img_y1 < img_y2:
                block_x1 = img_x1 - current_x
                block_y1 = img_y1 - current_y
                block_x2 = block_x1 + (img_x2 - img_x1)
                block_y2 = block_y1 + (img_y2 - img_y1)
                result_video[frame_idx, img_y1:img_y2, img_x1:img_x2, :] = 0
        cropped_video = result_video
    elif crop_mode == "fixed_random_rectangle":
        result_video = video.copy()
        min_block_ratio = 0.3
        max_block_ratio = 0.6
        block_width_ratio = random.uniform(min_block_ratio, max_block_ratio)
        block_height_ratio = random.uniform(min_block_ratio, max_block_ratio)
        block_width = max(10, int(W * block_width_ratio))
        block_height = max(10, int(H * block_height_ratio))
        max_left = W - block_width
        max_top = H - block_height

        if max_left > 0 and max_top > 0:
            on_border = random.random() < 0.1
            if on_border:
                border_position = random.choice(['top', 'bottom', 'left', 'right'])
                if border_position == 'top':
                    top = 0
                    left = random.randint(0, max_left)
                elif border_position == 'bottom':
                    top = H - block_height
                    left = random.randint(0, max_left)
                elif border_position == 'left':
                    left = 0
                    top = random.randint(0, max_top)
                else:  # 'right'
                    left = W - block_width
                    top = random.randint(0, max_top)
            else:
                left = random.randint(0, max_left)
                top = random.randint(0, max_top)
            right = min(left + block_width, W)
            bottom = min(top + block_height, H)
            for frame_idx in range(T):
                result_video[frame_idx, top:bottom, left:right, :] = 0
        cropped_video = result_video

    elif crop_mode == "recon":
        cropped_video = video.copy()

    elif crop_mode == "random_df0":
        result_video = video.copy()
        ori_mask = random.choice(ori_mask_cache)
        C_m, F_m, H_m, W_m = ori_mask.shape
        ori_mask_reshape = torch.nn.functional.interpolate(ori_mask.unsqueeze(0), size=(T, H, W), mode='trilinear', align_corners=False).squeeze(0)
        ori_mask_reshape_b = torch.zeros_like(ori_mask_reshape)
        ori_mask_reshape_b[ori_mask_reshape > 0] = 1
        ori_mask_reshape_b = ori_mask_reshape_b.numpy().transpose(1, 2, 3, 0)
        cropped_video = result_video * (1 - ori_mask_reshape_b) + black_background * ori_mask_reshape_b

    elif crop_mode == "random_df":

        result_video = video.copy()

        target_area_ratio = random.uniform(0.5, 0.8)
        deform_type = random.choice(["stretch_global"])

        min_stretch_x = random.uniform(0.1, 0.3)
        max_stretch_x = random.uniform(3.0, 4.0)
        min_stretch_y = random.uniform(0.1, 0.3)
        max_stretch_y = random.uniform(3.0, 4.0)
        stretch_x_seq = []
        stretch_y_seq = []
        num_segments = random.randint(2, 10)
        segment_frames = _distribute(T, num_segments)

        segment_stretch_x = []
        segment_stretch_y = []
        for i in range(num_segments):
            stretch_x = random.uniform(min_stretch_x, max_stretch_x)
            stretch_y = random.uniform(min_stretch_y, max_stretch_y)
            segment_stretch_x.append(stretch_x)
            segment_stretch_y.append(stretch_y)

        current_stretch_x = 1.0
        current_stretch_y = 1.0
        for seg_idx in range(num_segments):
            frames_in_segment = segment_frames[seg_idx]
            target_stretch_x = segment_stretch_x[seg_idx]
            target_stretch_y = segment_stretch_y[seg_idx]

            for frame_idx in range(frames_in_segment):
                progress = (frame_idx + 1) / frames_in_segment
                stretch_x = current_stretch_x + progress * (target_stretch_x - current_stretch_x)
                stretch_y = current_stretch_y + progress * (target_stretch_y - current_stretch_y)

                stretch_x_seq.append(stretch_x)
                stretch_y_seq.append(stretch_y)

            current_stretch_x = target_stretch_x
            current_stretch_y = target_stretch_y
        def generate_random_polygon(target_area_ratio, H, W):
            num_vertices = random.randint(5, 16)
            angles = np.linspace(0, 2*np.pi, num_vertices, endpoint=False)
            np.random.shuffle(angles)
            radii = np.random.uniform(0.3, 1.0, num_vertices)

            vertices = []
            for i in range(num_vertices):
                angle = angles[i]
                radius = radii[i]
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
                vertices.append([x, y])

            vertices_array = np.array(vertices, dtype=np.float32)

            hull = cv2.convexHull(vertices_array)

            polygon = hull.reshape(-1, 2)

            if random.random() < 0.5:
                polygon = _make_polygon_concave(polygon)

            polygon_area = cv2.contourArea(polygon)

            target_area = target_area_ratio * H * W

            if polygon_area > 0:
                scale_factor = np.sqrt(target_area / polygon_area) * 0.8
                center = np.mean(polygon, axis=0)
                polygon = (polygon - center) * scale_factor + center

            return polygon

        base_polygon = generate_random_polygon(target_area_ratio, H, W)

        base_polygon = _smooth_polygon(base_polygon)

        polygon_center = np.mean(base_polygon, axis=0)

        start_x = random.uniform(0, W)
        start_y = random.uniform(0, H)

        offset_x = start_x - polygon_center[0]
        offset_y = start_y - polygon_center[1]

        base_polygon[:, 0] += offset_x
        base_polygon[:, 1] += offset_y

        control_points = []
        for _ in range(random.randint(1, 3)):
            cx = random.uniform(0, W)
            cy = random.uniform(0, H)
            control_points.append((cx, cy))

        end_x = random.uniform(0, W)
        end_y = random.uniform(0, H)

        occlusion_changes = []
        current_frame = 0
        current_state = "normal"  # normal, added, reduced

        while current_frame < T:
            frames_to_next = random.randint(3, 10)
            current_frame += frames_to_next

            if current_frame >= T:
                break

            if current_state == "normal":
                change_type = random.choice(["add", "reduce"])
                occlusion_changes.append((current_frame, change_type))
                current_state = "added" if change_type == "add" else "reduced"
            elif current_state == "added":
                occlusion_changes.append((current_frame, "reduce"))
                current_state = "reduced"
            else:  # reduced
                occlusion_changes.append((current_frame, "add"))
                current_state = "added"

        for frame_idx in range(T):
            t = frame_idx / T

            if len(control_points) == 1:
                cx, cy = control_points[0]
                current_x = (1-t)**2 * start_x + 2*(1-t)*t * cx + t**2 * end_x
                current_y = (1-t)**2 * start_y + 2*(1-t)*t * cy + t**2 * end_y
            elif len(control_points) == 2:
                cx1, cy1 = control_points[0]
                cx2, cy2 = control_points[1]
                current_x = (1-t)**3 * start_x + 3*(1-t)**2*t * cx1 + 3*(1-t)*t**2 * cx2 + t**3 * end_x
                current_y = (1-t)**3 * start_y + 3*(1-t)**2*t * cy1 + 3*(1-t)*t**2 * cy2 + t**3 * end_y
            else:
                current_x = start_x + t * (end_x - start_x)
                current_y = start_y + t * (end_y - start_y)

            if frame_idx < len(stretch_x_seq):
                current_stretch_x = stretch_x_seq[frame_idx]
                current_stretch_y = stretch_y_seq[frame_idx]
            else:
                current_stretch_x = 1.0
                current_stretch_y = 1.0

            current_polygon = base_polygon.copy()

            center_x = np.mean(current_polygon[:, 0])
            center_y = np.mean(current_polygon[:, 1])

            current_polygon[:, 0] = center_x + (current_polygon[:, 0] - center_x) * current_stretch_x
            current_polygon[:, 1] = center_y + (current_polygon[:, 1] - center_y) * current_stretch_y

            current_center_x = np.mean(current_polygon[:, 0])
            current_center_y = np.mean(current_polygon[:, 1])

            move_x = current_x - current_center_x
            move_y = current_y - current_center_y

            current_polygon[:, 0] += move_x
            current_polygon[:, 1] += move_y

            current_polygon = np.clip(current_polygon, -W*0.5, W*1.5)
            mask = np.zeros((H, W), dtype=np.uint8)

            int_polygon = current_polygon.reshape((-1, 1, 2)).astype(np.int32)
            if len(int_polygon) >= 3:
                cv2.fillPoly(mask, [int_polygon], 255)
            for change_frame, change_type in occlusion_changes:
                if frame_idx == change_frame:
                    if change_type == "add":
                        mask = _add_random_occlusion(mask, current_polygon, frame_idx, H, W)
                    else:  # reduce
                        mask = _reduce_random_occlusion(mask, current_polygon, frame_idx, H, W)
                    break
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

            mask = cv2.GaussianBlur(mask, (5, 5), 1)

            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            if np.sum(mask) == 0:
                continue
            mask_bool = mask > 127
            for c in range(C):
                result_video[frame_idx, :, :, c][mask_bool] = 0

        cropped_video = result_video

    cropped_video = np.transpose(cropped_video, (3, 0, 1, 2))
    return cropped_video, crop_mode


# ---------------------------------------------------------------------------
# Called helpers
# ---------------------------------------------------------------------------

def _add_random_occlusion(base_mask, polygon, frame_idx, H, W):
    """Random occlusion added to a deforming-polygon mask.

    From ``train_wan_uive.py`` L948-1056 (``self._add_random_occlusion``);
    called by ``random_crop_video``.
    """
    if len(polygon) < 3:
        return base_mask
    edge_point_idx = random.randint(0, len(polygon)-1)
    edge_point = polygon[edge_point_idx]

    prev_idx = (edge_point_idx - 1) % len(polygon)
    next_idx = (edge_point_idx + 1) % len(polygon)

    prev_point = polygon[prev_idx]
    next_point = polygon[next_idx]

    edge_dir1 = edge_point - prev_point
    edge_dir2 = next_point - edge_point

    if np.linalg.norm(edge_dir1) > 0 and np.linalg.norm(edge_dir2) > 0:
        avg_dir = (edge_dir1 / np.linalg.norm(edge_dir1) +
                edge_dir2 / np.linalg.norm(edge_dir2)) / 2
    elif np.linalg.norm(edge_dir1) > 0:
        avg_dir = edge_dir1 / np.linalg.norm(edge_dir1)
    else:
        avg_dir = edge_dir2 / np.linalg.norm(edge_dir2)

    normal = np.array([-avg_dir[1], avg_dir[0]])
    normal = normal / np.linalg.norm(normal) if np.linalg.norm(normal) > 0 else np.array([1, 0])

    shape_type = random.choice(["circle", "triangle", "square", "blob"])

    if shape_type == "circle":
        radius = random.uniform(0.05, 0.15) * min(H, W)
        center = edge_point + normal * radius * 0.5

        circle_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(circle_mask, (int(center[0]), int(center[1])), int(radius), 255, -1)

    elif shape_type == "triangle":
        size = random.uniform(0.08, 0.2) * min(H, W)
        center = edge_point + normal * size * 0.3
        angle = np.arctan2(normal[1], normal[0])
        points = []

        for i in range(3):
            angle_i = angle + i * 2 * np.pi / 3
            x = center[0] + size * np.cos(angle_i)
            y = center[1] + size * np.sin(angle_i)
            points.append([x, y])

        points = np.array(points, dtype=np.int32)
        triangle_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(triangle_mask, [points], 255)

    elif shape_type == "square":
        size = random.uniform(0.08, 0.18) * min(H, W)
        center = edge_point + normal * size * 0.3

        half_size = size / 2
        angle = np.arctan2(normal[1], normal[0])

        points = []
        for i in range(4):
            angle_i = angle + i * np.pi / 2
            x = center[0] + half_size * np.cos(angle_i)
            y = center[1] + half_size * np.sin(angle_i)
            points.append([x, y])

        points = np.array(points, dtype=np.int32)

        square_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(square_mask, [points], 255)

    else:  # blob
        size = random.uniform(0.1, 0.25) * min(H, W)
        center = edge_point + normal * size * 0.2

        num_points = random.randint(5, 8)
        angles = np.linspace(0, 2*np.pi, num_points, endpoint=False)
        radii = np.random.uniform(0.5, 1.0, num_points) * size

        points = []
        for i in range(num_points):
            x = center[0] + radii[i] * np.cos(angles[i])
            y = center[1] + radii[i] * np.sin(angles[i])
            points.append([x, y])

        points = np.array(points, dtype=np.int32)

        hull = cv2.convexHull(points)

        blob_mask = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(blob_mask, [hull], 255)

    if shape_type == "circle":
        added_mask = circle_mask
    elif shape_type == "triangle":
        added_mask = triangle_mask
    elif shape_type == "square":
        added_mask = square_mask
    else:
        added_mask = blob_mask

    kernel = np.ones((5, 5), np.uint8)
    dilated_base = cv2.dilate(base_mask, kernel, iterations=1)
    dilated_added = cv2.dilate(added_mask, kernel, iterations=1)

    combined_mask = cv2.bitwise_or(base_mask, dilated_added)

    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)

    return combined_mask


def _reduce_random_occlusion(base_mask, polygon, frame_idx, H, W):
    """Random occlusion removed from a deforming-polygon mask.

    From ``train_wan_uive.py`` L1058-1121 (``self._reduce_random_occlusion``);
    called by ``random_crop_video``.
    """
    if len(polygon) < 3:
        return base_mask

    min_x, min_y = np.min(polygon, axis=0)
    max_x, max_y = np.max(polygon, axis=0)

    internal_point = None
    for _ in range(100):
        x = random.uniform(min_x, max_x)
        y = random.uniform(min_y, max_y)

        point_inside = cv2.pointPolygonTest(polygon.reshape(-1, 1, 2).astype(np.float32),
                                        (x, y), False) > 0

        if point_inside:
            internal_point = (x, y)
            break

    if internal_point is None:
        internal_point = (np.mean(polygon[:, 0]), np.mean(polygon[:, 1]))

    shape_type = random.choice(["circle", "square", "triangle"])
    size = random.uniform(0.1, 0.3) * min(H, W)

    reduced_mask = np.zeros((H, W), dtype=np.uint8)

    if shape_type == "circle":
        radius = size / 2
        cv2.circle(reduced_mask, (int(internal_point[0]), int(internal_point[1])),
                int(radius), 255, -1)

    elif shape_type == "square":
        half_size = size / 2
        x1 = int(internal_point[0] - half_size)
        y1 = int(internal_point[1] - half_size)
        x2 = int(internal_point[0] + half_size)
        y2 = int(internal_point[1] + half_size)
        cv2.rectangle(reduced_mask, (x1, y1), (x2, y2), 255, -1)

    else:  # triangle

        angle = random.uniform(0, 2*np.pi)
        points = []

        for i in range(3):
            angle_i = angle + i * 2 * np.pi / 3
            x = internal_point[0] + size * np.cos(angle_i)
            y = internal_point[1] + size * np.sin(angle_i)
            points.append([x, y])

        points = np.array(points, dtype=np.int32)
        cv2.fillPoly(reduced_mask, [points], 255)

    kernel = np.ones((3, 3), np.uint8)
    dilated_reduced = cv2.dilate(reduced_mask, kernel, iterations=1)

    result_mask = cv2.subtract(base_mask, dilated_reduced)

    result_mask = cv2.morphologyEx(result_mask, cv2.MORPH_CLOSE, kernel)
    if np.sum(result_mask) == 0:
        return base_mask

    return result_mask


def _distribute(total_frames, num_segments):
    """Distribute frames across segments with shuffled remainders.

    From ``train_wan_uive.py`` L1123-1132 (``self._distribute``); called by
    ``random_crop_video``.
    """
    base_frames = total_frames // num_segments
    remainder = total_frames % num_segments

    frames_per_segment = [base_frames] * num_segments
    for i in range(remainder):
        frames_per_segment[i] += 1

    random.shuffle(frames_per_segment)
    return frames_per_segment


def _make_polygon_concave(polygon):
    """Push one vertex inward to make a convex hull concave.

    From ``train_wan_uive.py`` L1134-1160 (``self._make_polygon_concave``);
    called by ``random_crop_video``.
    """
    if len(polygon) < 4:
        return polygon

    idx = random.randint(0, len(polygon)-1)

    prev_idx = (idx - 1) % len(polygon)
    next_idx = (idx + 1) % len(polygon)

    prev_vertex = polygon[prev_idx]
    current_vertex = polygon[idx]
    next_vertex = polygon[next_idx]

    dir1 = current_vertex - prev_vertex
    dir2 = next_vertex - current_vertex

    if np.linalg.norm(dir1) > 0 and np.linalg.norm(dir2) > 0:
        dir1_normalized = dir1 / np.linalg.norm(dir1)
        dir2_normalized = dir2 / np.linalg.norm(dir2)

        push_dir = -(dir1_normalized + dir2_normalized)
        push_dir_normalized = push_dir / np.linalg.norm(push_dir) if np.linalg.norm(push_dir) > 0 else np.array([0, 0])

        push_distance = random.uniform(0.1, 0.3) * np.linalg.norm(dir1)
        polygon[idx] = current_vertex + push_dir_normalized * push_distance

    return polygon


def _smooth_polygon(polygon, iterations=2):
    """Average each polygon vertex with its neighbours.

    From ``train_wan_uive.py`` L1162-1182 (``self._smooth_polygon``); called
    by ``random_crop_video``.
    """
    if len(polygon) < 3:
        return polygon

    for _ in range(iterations):
        smoothed = []
        n = len(polygon)

        for i in range(n):
            prev = polygon[(i-1) % n]
            curr = polygon[i]
            next_v = polygon[(i+1) % n]

            smoothed_x = (prev[0] + curr[0] + next_v[0]) / 3
            smoothed_y = (prev[1] + curr[1] + next_v[1]) / 3

            smoothed.append([smoothed_x, smoothed_y])

        polygon = np.array(smoothed)

    return polygon

def vae_sample_single(single_sample, device, vae_dtype, scaling_factor, shifting_factor, latent_channels):
    """Re-sample a single latent through the diagonal-Gaussian posterior.

    From ``train_wan_uive.py`` L2005-2028 (``self.vae_sample_single``).

    ``self.*`` mapping: ``device`` = ``get_device()``; ``vae_dtype`` =
    ``self.config.vae.dtype``; ``scaling_factor`` =
    ``self.config.vae.scaling_factor``; ``shifting_factor`` =
    ``self.config.vae.get("shifting_factor", 0.0)``; ``latent_channels`` =
    ``self.config.vae.model.latent_channels``.
    """
    dtype = getattr(torch, vae_dtype)
    device_kwargs = {"device": device, "non_blocking": True}

    scale = scaling_factor
    shift = shifting_factor
    if isinstance(scale, ListConfig):
        scale = torch.tensor(scale, device=device, dtype=dtype)
        scale = scale.view(1, 1, 1, latent_channels)
    if isinstance(shift, ListConfig):
        shift = torch.tensor(shift, device=device, dtype=dtype)
        shift = shift.view(1, 1, 1, latent_channels)

    def _sample(x):
        x = rearrange(x, "f h w c -> f c h w")
        dist = DiagonalGaussianDistribution(x.to(**device_kwargs))
        x = dist.sample()
        x = rearrange(x, "f c h w -> f h w c")
        x = (x - shift) * scale
        return x

    single_sample = _sample(single_sample)
    return single_sample


@torch.no_grad()
def vae_encode(samples: List[Tensor], device, vae_encode_fn, use_sample) -> List[Tensor]:
    """Encode a list of pixel samples into latents.

    From ``train_wan_uive.py`` L2030-2043 (``self.vae_encode``). ``samples``
    are each ``[C, T, H, W]``.

    ``self.*`` mapping: ``device`` = ``get_device()``; ``vae_encode_fn`` =
    ``self.vae.encode`` (the WanVAE model's encode); ``use_sample`` =
    ``self.config.vae.get("use_sample", False)``.
    """
    # samples: each with [C, T, H, W]
    latents = []
    assert not use_sample, "wan vae interface return latent directly"
    if len(samples) > 0:

        latents = vae_encode_fn(samples, device)  # already scale
        latents = [rearrange(latent, "c f h w -> f h w c") for latent in latents]

    return latents


@torch.no_grad()
def vae_decode(latents: List[Tensor], device, vae_dtype, scaling_factor, shifting_factor, vae_decode_fn) -> List[Tensor]:
    """Decode a list of latents back to pixel samples.

    From ``train_wan_uive.py`` L3184-3226 (``self.vae_decode``). ``latents``
    are each ``[t, h, w, c]``.

    ``self.*`` mapping: ``device`` = ``get_device()``; ``vae_dtype`` =
    ``self.config.vae.dtype``; ``scaling_factor`` =
    ``self.config.vae.scaling_factor``; ``shifting_factor`` =
    ``self.config.vae.get("shifting_factor", 0.0)``; ``vae_decode_fn`` =
    ``self.vae.decode`` (the WanVAE model's decode).
    """
    # latents: each [t,h,w,c]
    samples = []
    if len(latents) > 0:
        dtype = getattr(torch, vae_dtype)
        scale = scaling_factor
        shift = shifting_factor

        if isinstance(scale, ListConfig):
            scale = torch.tensor(scale, device=device, dtype=dtype)
        if isinstance(shift, ListConfig):
            shift = torch.tensor(shift, device=device, dtype=dtype)

        # Group latents of the same shape to batches if enabled.
        # if self.config.vae.grouping:
        #     latents, indices = na.pack(latents)
        # else:
        latents = [rearrange(latent, "t h w c -> c t h w") for latent in latents]

        # wan vae scale inside
        samples = vae_decode_fn(latents)
        # Vae process by each group.
        # for latent in latents:
        #     latent = latent.to(device, dtype)
        #     latent = latent / scale + shift
        #     latent = rearrange(latent, "t h w c -> c t h w")
        #     # latent = latent.squeeze(2)

        #     if hasattr(self.vae, "postprocess"):
        #         sample = self.vae.postprocess(sample)
        #     samples.append(sample)

        # Ungroup back to individual sample with the original order.
        # if self.config.vae.grouping:
        #     samples = na.unpack(samples, indices)
        # else:
        #     # samples = [sample.squeeze(0) for sample in samples]
        #     samples = samples

    return samples
