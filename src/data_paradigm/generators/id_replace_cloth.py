"""FlowMimic motion / flow-field generator ``WarpFieldGenerator_id_replace_cloth``.

Online training-video-pair generator: given an image pair it samples a motion
type (pan / pan-reveal / zoom / rotation / global & local stretch / elastic,
composed where applicable), builds a per-frame sampling grid and
inverse-samples the image with ``grid_sample`` to synthesise the paired video.
"""

import random

import torch
import torch.nn.functional as F
from ._base_generator import WarpFieldGeneratorBase

# 3.2 · Pixel-pair Temporal Warped Flow Field (clothing-replacement paradigm) · related: src/data_paradigm/datasets/id_replace.py
class WarpFieldGenerator_id_replace_cloth(WarpFieldGeneratorBase):
    """Provide clothing-specific motion parameters and grid rendering.

    Used by clothing replacement examples with garment references. Follows the
    shared image-list/per-item-frame-count interface and returns ``[C, T, H, W]``
    clips plus the motion label; auxiliary images can remain single-frame augmented
    references.
    """

    _DEFAULT_MOTION_TYPES = [
                "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                "pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal",
                "zoom_in", "zoom_out", "zoom_random",
                "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                "stretch_global", "stretch_local", "elastic_motion",
                "pan_down_stretch_global", "pan_up_stretch_global", "pan_left_stretch_global", "pan_right_stretch_global",
                "zoom_in_stretch_global", "zoom_out_stretch_global", "zoom_random_stretch_global",
                "clockwise_rotation_stretch_global", "anticlockwise_rotation_stretch_global", "random_rotation_stretch_global",
                "pan_down_stretch_local", "pan_up_stretch_local", "pan_left_stretch_local", "pan_right_stretch_local",
                "zoom_in_stretch_local", "zoom_out_stretch_local", "zoom_random_stretch_local",
                "clockwise_rotation_stretch_local", "anticlockwise_rotation_stretch_local", "random_rotation_stretch_local"
            ]

    _DEFAULT_MOTION_PARAMS = {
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
        
        if motion_type.endswith("_reveal"):
            zoom_factor = rng.uniform(1.3, 1.8)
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
