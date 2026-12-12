"""FlowMimic pixel-pair temporal warped flow field generator ``WarpFieldGenerator``.

Standalone base generator. It shares the grid builders and sampler with
``WarpFieldGenerator_global`` (which already carries the identical pan / zoom /
rotation / stretch / elastic families) and only changes the default motion
types (``stretch_global`` / ``stretch_local`` are enabled here) plus the
``generate_motion_videos`` entry point, which samples one shared motion type
and clones single-frame inputs instead of applying the single-frame
zoom/crop augmentation.
"""

from typing import List, Optional, Dict, Tuple
import random

import torch

from .global_motion import WarpFieldGenerator_global

# 3.2 · Pixel-pair Temporal Warped Flow Field (base paradigm) · related: src/data_paradigm/datasets/generic.py
class WarpFieldGenerator(WarpFieldGenerator_global):
    """Sample one shared flow-field trajectory and warp every multi-frame item with it.

    Defaults match the reference base generator: the standard pan / reveal /
    zoom / rotation families plus ``stretch_global``, ``stretch_local`` and
    ``elastic_motion``. Returns ``[C, T, H, W]`` clips and a single motion label.
    """

    def __init__(
        self,
        motion_types: Optional[List[str]] = None,
        motion_params: Optional[Dict[str, Dict]] = None,
        random_seed: Optional[int] = None,
        force_float32_on_cpu: bool = True
    ):
        self.force_float32_on_cpu = force_float32_on_cpu

        if motion_types is None:
            self.motion_types = [
                "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                "pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal",
                "zoom_in", "zoom_out", "zoom_random",
                "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                "stretch_global", "stretch_local", "elastic_motion"
            ]
        else:
            self.motion_types = motion_types

        if motion_params is None:
            self.motion_params = {
                "pan_left": {"distance": 0.5},
                "pan_right": {"distance": 0.5},
                "pan_up": {"distance": 0.5},
                "pan_down": {"distance": 0.5},
                "pan_random": {"max_distance": 0.8, "min_segments": 2, "max_segments": 5},
                "pan_left_reveal": {"distance": 1.1, "edge_smoothness": 0.1},
                "pan_right_reveal": {"distance": 1.1, "edge_smoothness": 0.1},
                "pan_up_reveal": {"distance": 1.1, "edge_smoothness": 0.1},
                "pan_down_reveal": {"distance": 1.1, "edge_smoothness": 0.1},
                "pan_random_reveal": {"max_distance": 1.1, "min_segments": 2, "max_segments": 5, "edge_smoothness": 0.1},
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
                }
            }
        else:
            self.motion_params = motion_params

        if random_seed is not None:
            random.seed(random_seed)
        self._rng = random.Random(random_seed)

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:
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
            if num_frames_lst[idx] > 1:
                video = self._generate_single_video(img, motion_type, params, num_frames_lst[idx], sequence_seed)
            else:
                video = img.clone()
            videos.append(video)

        return videos, motion_type
