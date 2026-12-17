"""FlowMimic motion / flow-field generator ``WarpFieldGenerator_id_deletion``.

It shares the standard motion families and grid builders with
``WarpFieldGenerator_ref_sin``, but — unlike the fixed parameter table of
``WarpFieldGenerator_ref_sin`` — the motion strength is resampled on every
call: a scale factor grows linearly with the clip length (13 frames -> 0.0,
61 frames -> 1.0) and stretches the sampled parameter ranges, so longer clips
receive stronger motion.
"""

from typing import List, Optional, Dict, Tuple
import random
from copy import deepcopy

import torch
import torch.nn.functional as F

from ._base_generator import WarpFieldGeneratorBase


class WarpFieldGenerator_id_deletion(WarpFieldGeneratorBase):
    """Deletion editing motion generator with frame-adaptive strength sampling.

    The ``motion_params`` table is rebuilt inside ``generate_motion_videos`` on
    every call (reference behavior); the value passed to the constructor is
    therefore ignored by the repository implementation and kept unused here too.
    Grid builders, the reveal-motion down-weighting, the single-frame zoom-in
    branch and the 16-px-aligned random crop are inherited from
    ``WarpFieldGeneratorBase``.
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

        self.motion_params = deepcopy(motion_params) if motion_params is not None else {}

        if random_seed is not None:
            random.seed(random_seed)
        self._rng = random.Random(random_seed)

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:
        """Sample frame-adaptive motion strength, then build the clips.

        The scale factor is a linear ramp over the clip length
        (13 frames -> 0.0, 61 frames -> 1.0) and stretches the upper bounds of
        the per-motion parameter ranges below. The clip loop (motion selection,
        reveal down-weighting, single-frame zoom-in branch) is inherited from
        ``WarpFieldGeneratorBase.generate_motion_videos``.
        """
        current_frames = num_frames_lst[0]

        frame_min = 13
        frame_max = 61
        factor_min = 0.0
        factor_max = 1.0

        if current_frames <= frame_min:
            scale_factor = factor_min
        elif current_frames >= frame_max:
            scale_factor = factor_max
        else:
            t = (current_frames - frame_min) / (frame_max - frame_min)
            scale_factor = factor_min + t * (factor_max - factor_min)

        def scale_param(min_val, max_val, factor):
            new_max = min_val + (max_val - min_val) * factor
            return new_max

        self.motion_params = {
            "pan_left": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
            "pan_right": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
            "pan_up": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
            "pan_down": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
            "pan_random": {"max_distance": random.uniform(0.5, 1.0), "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor))},
            "pan_left_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
            "pan_right_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
            "pan_up_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
            "pan_down_reveal": {"distance": 0.5, "edge_smoothness": 0.1},
            "pan_random_reveal": {"max_distance": 0.5, "min_segments": 2, "max_segments": 6, "edge_smoothness": 0.1},
            "zoom_in": {"min_scale": 1.0, "max_scale": scale_param(5.0, 10.0, scale_factor)},
            "zoom_out": {"min_scale": 1.0, "max_scale": scale_param(5.0, 10.0, scale_factor)},
            "zoom_random": {"min_scale": 1.0, "max_scale": scale_param(1.5, 5.0, scale_factor), "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor))},
            "anticlockwise_rotation": {"max_angle": random.uniform(45, scale_param(45, 1000, scale_factor))},
            "clockwise_rotation": {"max_angle": random.uniform(45, scale_param(45, 1000, scale_factor))},
            "random_rotation": {
                "min_angle": -random.uniform(45, scale_param(45, 1000, scale_factor)),
                "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_segments": 2,
                "max_segments": int(scale_param(6, 10, scale_factor))
            },
            "elastic_motion": {"alpha": random.uniform(50, 100), "sigma": random.uniform(5, 15)},
            "stretch_global": {
                "min_stretch_x": 1.0,
                "max_stretch_x": 1.5,
                "min_stretch_y": 1.0,
                "max_stretch_y": 1.5,
                "min_segments": 2,
                "max_segments": int(scale_param(6, 10, scale_factor))
            },
            "stretch_local": {
                "min_strength": 0.3,
                "max_strength": 0.5,
                "min_radius": 0.3,
                "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_points": 1,
                "max_segments": int(scale_param(6, 10, scale_factor))
            },
            "pan_down_stretch_global": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_up_stretch_global": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_left_stretch_global": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_right_stretch_global": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "zoom_in_stretch_global": {
                "min_scale": 1.0, "max_scale": random.uniform(5.0, 10.0),
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "zoom_out_stretch_global": {
                "min_scale": 1.0, "max_scale": random.uniform(5.0, 10.0),
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "zoom_random_stretch_global": {
                "min_scale": 1.0, "max_scale": random.uniform(5.0, 10.0),
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "clockwise_rotation_stretch_global": {
                "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "anticlockwise_rotation_stretch_global": {
                "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "random_rotation_stretch_global": {
                "min_angle": -random.uniform(45, scale_param(45, 1000, scale_factor)), "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_stretch_x": 1.0, "max_stretch_x": 1.5,
                "min_stretch_y": 1.0, "max_stretch_y": 1.5,
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_down_stretch_local": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_up_stretch_local": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_left_stretch_local": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "pan_right_stretch_local": {
                "pan_distance": {"distance": random.uniform(0.5, scale_param(1.0, 1.5, scale_factor))},
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "zoom_in_stretch_local": {
                "min_scale": 1.0, "max_scale": random.uniform(5.0, 10.0),
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "zoom_out_stretch_local": {
                "min_scale": 1.0, "max_scale": random.uniform(5.0, 10.0),
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "zoom_random_stretch_local": {
                "min_scale": 1.0, "max_scale": random.uniform(5.0, 10.0),
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "clockwise_rotation_stretch_local": {
                "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "anticlockwise_rotation_stretch_local": {
                "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            },
            "random_rotation_stretch_local": {
                "min_angle": -random.uniform(45, scale_param(45, 1000, scale_factor)), "max_angle": random.uniform(45, scale_param(45, 1000, scale_factor)),
                "min_strength": 0.3, "max_strength": 0.5,
                "min_radius": 0.3, "max_radius": scale_param(0.5, 0.6, scale_factor),
                "min_segments": 2, "max_segments": int(scale_param(6, 10, scale_factor)),
            }
        }

        return super().generate_motion_videos(images, num_frames_lst)

    def _generate_single_video(self, image: torch.Tensor, motion_type: str, params, num_frames: int, seed: int) -> torch.Tensor:
        """Render a video by bilinear inverse sampling.

        Same dispatch and ``grid_sample`` loop as ``WarpFieldGenerator_ref_sin``;
        the pre-zoom is applied only when the ``pre_zoom`` flag is enabled
        (disabled by default).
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

        if self.pre_zoom:
            zoom_factor = 1.3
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
