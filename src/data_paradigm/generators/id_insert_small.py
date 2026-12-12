"""FlowMimic motion / flow-field generator ``WarpFieldGenerator_id_insert_small``.

It shares the standard motion families with the insertion
paradigm but, for two-image inputs, first crops the differing object region
into a third middle item (``[scene, cropped_subject, full_subject]``) so the
small inserted subject is synthesized as its own reference shot.
"""

from typing import List, Optional, Dict, Tuple
import random

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from ._base_generator import WarpFieldGeneratorBase


class WarpFieldGenerator_id_insert_small(WarpFieldGeneratorBase):
    """Small-subject insertion motion generator.

    Mirrors the reference defaults (the ``zoom_in`` / ``zoom_random``
    stretch-combination types are absent, their slots filled with repeated
    ``zoom_out_stretch_*`` names). ``_generate_rotation_stretch_grid`` and
    ``_generate_reveal_pan_grid`` retain the reference quirks (single-token
    rotation split and the ``(i+1)/transition_frames`` reveal progress).
    """

    def __init__(
        self,
        motion_types: Optional[List[str]] = None,
        motion_params: Optional[Dict[str, Dict]] = None,
        random_seed: Optional[int] = None,
        force_float32_on_cpu: bool = True,
        pre_zoom: bool = False
    ):
        self.force_float32_on_cpu = force_float32_on_cpu
        self.pre_zoom = pre_zoom

        if motion_types is None:
            self.motion_types = [
                "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                "pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal",
                "zoom_in", "zoom_out", "zoom_random",
                "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                "stretch_global", "stretch_local", "elastic_motion",
                "pan_down_stretch_global", "pan_up_stretch_global", "pan_left_stretch_global", "pan_right_stretch_global",
                "zoom_out_stretch_global", "zoom_out_stretch_global", "zoom_out_stretch_global", #"zoom_in_stretch_global", "zoom_out_stretch_global", "zoom_random_stretch_global",
                "clockwise_rotation_stretch_global", "anticlockwise_rotation_stretch_global", "random_rotation_stretch_global",
                "pan_down_stretch_local", "pan_up_stretch_local", "pan_left_stretch_local", "pan_right_stretch_local",
                "zoom_out_stretch_local", "zoom_out_stretch_local", "zoom_out_stretch_local", # "zoom_in_stretch_local", "zoom_out_stretch_local", "zoom_random_stretch_local",
                "clockwise_rotation_stretch_local", "anticlockwise_rotation_stretch_local", "random_rotation_stretch_local"
            ]
        else:
            self.motion_types = motion_types

        if motion_params is None:
            self.motion_params = {
                "pan_left": {"distance": 0.3},
                "pan_right": {"distance": 0.3},
                "pan_up": {"distance": 0.3},
                "pan_down": {"distance": 0.3},
                "pan_random": {"max_distance": 0.3, "min_segments": 2, "max_segments": 5},
                "pan_left_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
                "pan_right_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
                "pan_up_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
                "pan_down_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
                "pan_random_reveal": {"max_distance": 0.5, "min_segments": 2, "max_segments": 5, "edge_smoothness": 0.1},
                "zoom_in": {"min_scale": 1.0, "max_scale": 1.5},
                "zoom_out": {"min_scale": 1.0, "max_scale": 1.5},
                "zoom_random": {"min_scale": 1.0, "max_scale": 1.5, "min_segments": 2, "max_segments": 4},
                "anticlockwise_rotation": {"max_angle": 30},
                "clockwise_rotation": {"max_angle": 30},
                "random_rotation": {
                    "min_angle": -45,
                    "max_angle": 45,
                    "min_segments": 2,
                    "max_segments": 4
                },
                "elastic_motion": {"alpha": 50, "sigma": 5},
                "stretch_global": {
                    "min_stretch_x": 0.8,
                    "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8,
                    "max_stretch_y": 1.2,
                    "min_segments": 2,
                    "max_segments": 4
                },
                "stretch_local": {
                    "min_strength": 0.1,
                    "max_strength": 0.3,
                    "min_radius": 0.1,
                    "max_radius": 0.3,
                    "min_points": 1,
                    "max_points": 3
                },
                "pan_down_stretch_global": {
                    "pan_distance": 0.3,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "pan_up_stretch_global": {
                    "pan_distance": 0.3,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "pan_left_stretch_global": {
                    "pan_distance": 0.3,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "pan_right_stretch_global": {
                    "pan_distance": 0.3,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "zoom_in_stretch_global": {
                    "min_scale": 1.0, "max_scale": 1.5,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "zoom_out_stretch_global": {
                    "min_scale": 1.0, "max_scale": 1.5,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "zoom_random_stretch_global": {
                    "min_scale": 1.0, "max_scale": 1.5,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "clockwise_rotation_stretch_global": {
                    "max_angle": 30,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "anticlockwise_rotation_stretch_global": {
                    "max_angle": 30,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "random_rotation_stretch_global": {
                    "min_angle": -45, "max_angle": 45,
                    "min_stretch_x": 0.8, "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8, "max_stretch_y": 1.2
                },
                "pan_down_stretch_local": {
                    "pan_distance": 0.3,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "pan_up_stretch_local": {
                    "pan_distance": 0.3,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "pan_left_stretch_local": {
                    "pan_distance": 0.3,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "pan_right_stretch_local": {
                    "pan_distance": 0.3,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "zoom_in_stretch_local": {
                    "min_scale": 1.0, "max_scale": 1.5,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "zoom_out_stretch_local": {
                    "min_scale": 1.0, "max_scale": 1.5,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "zoom_random_stretch_local": {
                    "min_scale": 1.0, "max_scale": 1.5,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "clockwise_rotation_stretch_local": {
                    "max_angle": 30,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "anticlockwise_rotation_stretch_local": {
                    "max_angle": 30,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                },
                "random_rotation_stretch_local": {
                    "min_angle": -45, "max_angle": 45,
                    "min_strength": 0.1, "max_strength": 0.3,
                    "min_radius": 0.1, "max_radius": 0.3
                }
            }
        else:
            self.motion_params = motion_params

        if random_seed is not None:
            random.seed(random_seed)
        self._rng = random.Random(random_seed)

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:
        if len(images) == 2:
            img1 = images[0]
            img2 = images[1]

            img1_clone = F.interpolate(
                            img1.clone(),
                            size=(10 * img1.shape[2], 10 * img1.shape[3]),
                            mode='bilinear',
                            align_corners=True
                        )
            img1_clone_ori = (img1_clone.float().clip(-1, 1) * 0.5 + 0.5) * 255
            img2_clone = F.interpolate(
                            img2.clone(),
                            size=(10 * img2.shape[2], 10 * img2.shape[3]),
                            mode='bilinear',
                            align_corners=True
                        )
            img2_clone_ori = (img2_clone.float().clip(-1, 1) * 0.5 + 0.5) * 255

            img1_np = self.to_numpy(img1_clone_ori)
            img2_np = self.to_numpy(img2_clone_ori)

            diff_mask = self._find_object_difference(img1_np, img2_np)

            if diff_mask is not None:
                y_indices, x_indices = np.where(diff_mask > 0)
                if len(y_indices) > 0:
                    min_y, max_y = np.min(y_indices), np.max(y_indices)
                    min_x, max_x = np.min(x_indices), np.max(x_indices)

                    bbox_height = max_y - min_y + 1
                    bbox_width = max_x - min_x + 1

                    if bbox_height > 0 and bbox_width > 0:
                        crop_img2 = img2_clone[:, :, min_y:max_y+1, min_x:max_x+1]
                        crop_img2 = self._resize_to_minimum(crop_img2, img2, min_size=300)

                        images = [img1, crop_img2, img2]
                        num_frames_lst = [num_frames_lst[0], 1, num_frames_lst[1]]

        motion_weights = []
        for motion in self.motion_types:
            if any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
                motion_weights.append(0.05)
            else:
                motion_weights.append(1.0)
        motion_type = random.choices(
            self.motion_types,
            weights=motion_weights,
            k=1
        )[0]
        params = self.motion_params.get(motion_type, {})

        sequence_seed = random.randint(0, 2**32 - 1)

        videos = []
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1 and num_frames_lst[0] > 1:
                video = self._generate_single_video(img, motion_type, params, num_frames_lst[idx], sequence_seed)
            else:
                if idx == 0 or idx == 2:
                    video = img.clone()
                else:
                    single_frame_motion_types = [
                        # "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                        # "zoom_out",
                        "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                        "flip_horizontal",
                    ]
                    single_motion_type = random.choice(single_frame_motion_types)
                    single_params = self.motion_params.get(single_motion_type, {})
                    if "rotation" in single_motion_type:
                        single_params["max_angle"] = 15
                        single_params["min_angle"] = -15

                    if single_motion_type.startswith("flip"):
                        temp_video = self._generate_single_video(img, single_motion_type, single_params, 2, sequence_seed)
                    else:
                        temp_video = self._generate_single_video(img, single_motion_type, single_params, 25, sequence_seed)
                    video = temp_video[:, -1:, :, :].clone()
                    # video = self._random_crop(video).clone()
                    # video = img.clone()
            videos.append(video)

        return videos, motion_type

    def to_numpy(self, img_tensor):
        img_float = img_tensor.squeeze(1).permute(1, 2, 0).float().cpu()
        return img_float.numpy()

    def _resize_to_minimum(self, image: torch.Tensor, ori_image: torch.Tensor, min_size: int = 300) -> torch.Tensor:
        C_crop, _, H_crop, W_crop = image.shape
        C_ori, _, H_ori, W_ori = ori_image.shape

        scale_h = H_ori / H_crop
        scale_w = W_ori / W_crop
        scale = min(scale_h, scale_w)

        target_H = int(H_crop * scale)
        target_W = int(W_crop * scale)

        if target_H < min_size or target_W < min_size:
            min_scale = max(min_size / H_crop, min_size / W_crop)
            scale = max(scale, min_scale)
            target_H = int(H_crop * scale)
            target_W = int(W_crop * scale)

        target_H = ((target_H + 15) // 16) * 16
        target_W = ((target_W + 15) // 16) * 16

        if target_H > H_ori or target_W > W_ori:
            scale_adjust_h = H_ori / target_H
            scale_adjust_w = W_ori / target_W
            scale_adjust = min(scale_adjust_h, scale_adjust_w)

            target_H = int(target_H * scale_adjust)
            target_W = int(target_W * scale_adjust)

            target_H = ((target_H + 15) // 16) * 16
            target_W = ((target_W + 15) // 16) * 16

        resized_image = F.interpolate(
            image,
            size=(target_H, target_W),
            mode='bilinear',
            align_corners=True
        )

        return resized_image

    def _find_object_difference(self, img1: np.ndarray, img3: np.ndarray, threshold: float = 0.08) -> Optional[np.ndarray]:
        if img1.shape != img3.shape:
            img3 = cv2.resize(img3, (img1.shape[1], img1.shape[0]))

        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray3 = cv2.cvtColor(img3, cv2.COLOR_RGB2GRAY)

        if gray1.shape != gray3.shape:
            gray3 = cv2.resize(gray3, (gray1.shape[1], gray1.shape[0]))

        diff = cv2.absdiff(gray1, gray3)
        diff_uint8 = diff.astype(np.uint8)

        _, thresh = cv2.threshold(diff_uint8, int(255 * threshold), 255, cv2.THRESH_BINARY)

        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None
        max_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(thresh)
        cv2.drawContours(mask, [max_contour], -1, 255, -1)

        return mask

    def _random_crop(self, video: torch.Tensor) -> torch.Tensor:
        C, T, H, W = video.shape

        crop_percent_h = random.uniform(0.05, 0.10)
        crop_percent_w = random.uniform(0.05, 0.10)

        crop_h = int(H * (1 - crop_percent_h))
        crop_w = int(W * (1 - crop_percent_w))

        crop_h = max(16, crop_h)
        crop_w = max(16, crop_w)

        crop_h = (crop_h // 16) * 16
        crop_w = (crop_w // 16) * 16

        crop_h = min(crop_h, H)
        crop_w = min(crop_w, W)

        max_start_h = int(0.1 * (H - crop_h))
        max_start_w = int(0.1 * (W - crop_w))

        max_start_h = max(0, max_start_h)
        max_start_w = max(0, max_start_w)

        start_h = random.randint(0, max_start_h)
        start_w = random.randint(0, max_start_w)

        end_h = start_h + crop_h
        end_w = start_w + crop_w

        if end_h > H:
            start_h = max(0, H - crop_h)
            end_h = start_h + crop_h

        if end_w > W:
            start_w = max(0, W - crop_w)
            end_w = start_w + crop_w

        cropped_video = video[:, :, start_h:end_h, start_w:end_w]

        _, _, crop_h_result, crop_w_result = cropped_video.shape
        if crop_h_result % 16 != 0 or crop_w_result % 16 != 0:
            return video
        return cropped_video

    def _generate_single_video(self, image: torch.Tensor, motion_type: str, params, num_frames: int, seed: int) -> torch.Tensor:
        dtype = image.dtype
        if self.force_float32_on_cpu and dtype == torch.bfloat16:
            image = image.float()
            convert_back = True
        else:
            convert_back = False
        C, _, H, W = image.shape

        rng = random.Random(seed)

        y_coords = torch.linspace(-1, 1, H)
        x_coords = torch.linspace(-1, 1, W)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1)  # [H, W, 2]

        if self.pre_zoom:
            zoom_factor = 1.5
            base_grid = base_grid / zoom_factor
        # else:
        #     zoom_factor = rng.uniform(0.8, 1.1)
        #     base_grid = base_grid / zoom_factor

        if motion_type.startswith("pan") and "stretch" in motion_type:
            grid_sequence = self._generate_pan_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("zoom") and "stretch" in motion_type:
            grid_sequence = self._generate_zoom_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif "rotation" in motion_type and "stretch" in motion_type:
            grid_sequence = self._generate_rotation_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("pan"):
            grid_sequence = self._generate_pan_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("zoom"):
            grid_sequence = self._generate_zoom_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type == "random_rotation":
            grid_sequence = self._generate_rotation_grid_random(base_grid, params, num_frames, rng)
        elif motion_type == "elastic_motion":
            grid_sequence = self._generate_elastic_grid(base_grid, params, num_frames, rng)
        elif motion_type.startswith("flip"):
            grid_sequence = self._generate_flip_grid(base_grid, motion_type, num_frames, rng)
        elif motion_type == "stretch_global":
            grid_sequence = self._generate_stretch_global_grid(base_grid, params, num_frames, rng)
        elif motion_type == "stretch_local":
            grid_sequence = self._generate_stretch_local_grid(base_grid, params, num_frames, rng)
        else:
            grid_sequence = self._generate_rotation_grid(base_grid, motion_type, params, num_frames, rng)

        grid_sequence = grid_sequence.detach()

        input_image = image.squeeze(1)  # [C, H, W]
        input_image = input_image.unsqueeze(0)  # [1, C, H, W]

        frames = []
        if motion_type.endswith("_reveal"):
            padding_mode = 'border'
        else:
            padding_mode = 'reflection'
        for i in range(num_frames):
            grid = grid_sequence[i].unsqueeze(0)  # [1, H, W, 2]
            grid = grid.detach()
            if grid.dtype != input_image.dtype:
                grid = grid.to(input_image.dtype)

            frame = F.grid_sample(
                input_image,  # [1, C, H, W]
                grid,  # [1, H, W, 2]
                mode='bilinear',
                padding_mode=padding_mode,
                align_corners=True
            )  # [1, C, H, W]
            del grid

            frames.append(frame.squeeze(0))  # [C, H, W]
        video = torch.stack(frames, dim=1)  # [C, T, H, W]
        if convert_back:
            video = video.to(dtype)

        del grid_sequence, input_image, base_grid, frames, grid_y, grid_x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return video

    def _generate_rotation_stretch_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        grid_sequence = []

        rotation_type = motion_type.split("_")[0]
        stretch_type = "global" if "global" in motion_type else "local"

        max_angle = params.get("max_angle", 30)
        min_angle = params.get("min_angle", -45)
        max_angle = params.get("max_angle", 45)

        if stretch_type == "global":
            stretch_grid = self._generate_stretch_global_grid(base_grid, params, num_frames, rng)
        else:
            stretch_grid = self._generate_stretch_local_grid(base_grid, params, num_frames, rng)

        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1)
            else:
                progress = 0
            grid = stretch_grid[i].clone()

            if rotation_type == "clockwise_rotation":
                angle = -progress * max_angle
            elif rotation_type == "anticlockwise_rotation":
                angle = progress * max_angle
            else:  # random_rotation
                angle = rng.uniform(min_angle, max_angle) * progress

            angle_rad = torch.deg2rad(torch.tensor(angle))

            cos_a = torch.cos(angle_rad)
            sin_a = torch.sin(angle_rad)
            rotation_matrix = torch.tensor([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])

            grid = torch.einsum('ij, hwj -> hwi', rotation_matrix, grid)

            grid_sequence.append(grid)

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_reveal_pan_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        forward_motion_type = motion_type.replace("_reveal", "")

        forward_sequence = self._generate_pan_grid(
            base_grid=base_grid,
            motion_type=forward_motion_type,
            params=params,
            num_frames=num_frames,
            rng=rng
        )

        reversed_sequence = forward_sequence.flip(dims=[0])

        if not torch.allclose(reversed_sequence[-1], base_grid):
            last_frame_offset = reversed_sequence[-1] - base_grid

            transition_frames = min(5, num_frames)
            for i in range(transition_frames):
                progress = (i + 1) / transition_frames
                reversed_sequence[-(i+1)] = base_grid + last_frame_offset * (1 - progress)

        return reversed_sequence
