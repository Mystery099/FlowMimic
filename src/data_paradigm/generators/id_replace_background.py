"""FlowMimic motion generator ``WarpFieldGenerator_id_replace_background``.

Background-replacement variant of the replacement-paradigm motion generator.
It reuses the shared motion families and grid builders of
``WarpFieldGenerator_id_replace`` and differs only in its default motion catalogue
and in how single-frame auxiliary images are handled when the primary item is
multi-frame.
"""

from typing import List, Tuple
import random

import torch
import torch.nn.functional as F

from .id_replace import WarpFieldGenerator_id_replace

# 3.2 · Pixel-pair Temporal Warped Flow Field (background-replacement paradigm) · related: src/data_paradigm/datasets/id_replace_background.py
class WarpFieldGenerator_id_replace_background(WarpFieldGenerator_id_replace):
    """Background-replacement motion configuration.

    Same pan / reveal / zoom / rotation / stretch / elastic families as
    ``WarpFieldGenerator_id_replace``, with a background-focused catalogue: the
    zoom-out-stretch composite entries are repeated (raising their sampling
    weight) and the zoom-in composites are dropped. Single-frame auxiliary
    images receive a static identity zoom instead of the base class
    zoom/crop perturbation.
    """

    _DEFAULT_MOTION_TYPES = [
                "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                "pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal",
                "zoom_in", "zoom_out", "zoom_random",
                "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                "stretch_global", "stretch_local", "elastic_motion",
                "pan_down_stretch_global", "pan_up_stretch_global", "pan_left_stretch_global", "pan_right_stretch_global",
                # "zoom_in_stretch_global", "zoom_out_stretch_global", "zoom_random_stretch_global",
                "zoom_out_stretch_global", "zoom_out_stretch_global", "zoom_out_stretch_global",
                "clockwise_rotation_stretch_global", "anticlockwise_rotation_stretch_global", "random_rotation_stretch_global",
                "pan_down_stretch_local", "pan_up_stretch_local", "pan_left_stretch_local", "pan_right_stretch_local",
                # "zoom_in_stretch_local", "zoom_out_stretch_local", "zoom_random_stretch_local",
                "zoom_out_stretch_local", "zoom_out_stretch_local", "zoom_out_stretch_local",
                "clockwise_rotation_stretch_local", "anticlockwise_rotation_stretch_local", "random_rotation_stretch_local"
            ]

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:
        """Construct paired motion clips with the background catalogue.

        Same shared-trajectory construction as the base class. The single-frame
        branch differs: when the primary item is multi-frame, auxiliary
        single-frame images are rendered with an identity zoom (scale 1.0) and
        kept pixel-aligned; otherwise they pass through unchanged.
        """
        if len(images) != len(num_frames_lst):
            raise ValueError("images and num_frames_lst must have the same length")
        if any(frames < 1 for frames in num_frames_lst):
            raise ValueError("num_frames_lst values must be positive")

        motion_weights = []
        for motion in self.motion_types:
            if any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
                motion_weights.append(0.05)
            else:
                motion_weights.append(1.0)
        motion_type = self._rng.choices(
            self.motion_types,
            weights=motion_weights,
            k=1
        )[0]
        params = self.motion_params.get(motion_type, {})

        sequence_seed = self._rng.randint(0, 2**32 - 1)

        videos = []
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1:
                video = self._generate_single_video(img, motion_type, params, num_frames_lst[idx], sequence_seed)
            else:
                video = img.clone()
            videos.append(video)

        return videos, motion_type

    def _generate_single_video(self, image: torch.Tensor, motion_type: str, params, num_frames: int, seed: int) -> torch.Tensor:
        """Render one clip; same as the replacement paradigm, except the pre-zoom.
        """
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
                grid = grid.to(device=input_image.device, dtype=input_image.dtype)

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
