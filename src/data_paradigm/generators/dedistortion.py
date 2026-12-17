"""FlowMimic motion / flow-field generator ``WarpFieldGenerator_dedistore``.

Online training-video-pair generator for the paper's appendix "Dedistortion Task"
(C.10): it samples a base motion type (pan / zoom / rotation / global & local
stretch) composed with an elastic, distortion-like displacement field, builds a
per-frame sampling grid and inverse-samples the image with ``grid_sample`` to
synthesise the paired "distorted -> restored" video.

Ported from the repository implementation; the class name ``dedistore`` is kept
as-is to match the original source.
"""

from typing import List, Optional, Dict, Tuple
import random

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from ._base_generator import WarpFieldGeneratorBase

# C.10 · Additional Editing Tasks — Dedistortion Task (standard motions compounded with an elastic displacement field) · related: src/data_paradigm/datasets/dedistortion.py
class WarpFieldGenerator_dedistore(WarpFieldGeneratorBase):
    """Generate paired distorted and base-motion clips for restoration.

    Consumes ``[C, 1, H, W]`` images and per-item frame counts. In combined elastic
    modes, adds elastic displacement only to the first multi-frame item while other
    items use the shared base trajectory. The single-frame branch returns the last
    frame of an elastic warp. Returns clips and one motion label.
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
                "pan_down_elastic_motion", "pan_up_elastic_motion", "pan_left_elastic_motion", "pan_right_elastic_motion",
                "zoom_in_elastic_motion", "zoom_out_elastic_motion", "zoom_random_elastic_motion",
                "clockwise_rotation_elastic_motion", "anticlockwise_rotation_elastic_motion", "random_rotation_elastic_motion",
                "stretch_global_elastic_motion", "stretch_local_elastic_motion",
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
                },
                "pan_down_elastic_motion": {
                    "pan_distance": 0.3,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "pan_up_elastic_motion": {
                    "pan_distance": 0.3,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "pan_left_elastic_motion": {
                    "pan_distance": 0.3,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "pan_right_elastic_motion": {
                    "pan_distance": 0.3,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "zoom_in_elastic_motion": {
                    "min_scale": 1.0,
                    "max_scale": 1.5,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "zoom_out_elastic_motion": {
                    "min_scale": 1.0,
                    "max_scale": 1.5,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "zoom_random_elastic_motion": {
                    "min_scale": 1.0,
                    "max_scale": 1.5,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "clockwise_rotation_elastic_motion": {
                    "max_angle": 30,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "anticlockwise_rotation_elastic_motion": {
                    "max_angle": 30,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "random_rotation_elastic_motion": {
                    "min_angle": -45,
                    "max_angle": 45,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "stretch_global_elastic_motion": {
                    "min_stretch_x": 0.8,
                    "max_stretch_x": 1.2,
                    "min_stretch_y": 0.8,
                    "max_stretch_y": 1.2,
                    "min_segments": 2,
                    "max_segments": 4,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                },
                "stretch_local_elastic_motion": {
                    "min_strength": 0.1,
                    "max_strength": 0.3,
                    "min_radius": 0.1,
                    "max_radius": 0.3,
                    "min_points": 1,
                    "max_points": 3,
                    "elastic_alpha": 50,
                    "elastic_sigma": 5
                }
            }
        else:
            self.motion_params = motion_params
        
        if random_seed is not None:
            random.seed(random_seed)
    
    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:
        motion_weights = []
        for motion in self.motion_types:
            if any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
                motion_weights.append(0.00)  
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
        
        is_combined_motion = "_elastic_motion" in motion_type
        
        base_grid_sequences = []
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1:
                C, _, H, W = img.shape
                y_coords = torch.linspace(-1, 1, H)
                x_coords = torch.linspace(-1, 1, W)
                grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
                base_grid = torch.stack((grid_x, grid_y), dim=-1)  # [H, W, 2]
                
                base_motion_type = motion_type.replace("_elastic_motion", "") if is_combined_motion else motion_type
                base_params = self.motion_params.get(base_motion_type, {})
                
                base_grid_sequence = self._generate_grid_sequence(
                    base_grid, 
                    base_motion_type,
                    base_params,
                    num_frames_lst[idx], 
                    random.Random(sequence_seed)
                )
                base_grid_sequences.append(base_grid_sequence)
            else:
                base_grid_sequences.append(None)
        
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1:
                base_grid_sequence = base_grid_sequences[idx]
                if is_combined_motion and idx == 0:
                    elastic_params = {
                        "alpha": params.get("elastic_alpha", 50),
                        "sigma": params.get("elastic_sigma", 5)
                    }
                    displacement_sequence = self._generate_elastic_displacement_sequence(
                        base_grid_sequence, 
                        elastic_params, 
                        num_frames_lst[idx], 
                        random.Random(sequence_seed)
                    )
    
                    grid_sequence = base_grid_sequence + displacement_sequence
                else:
                    grid_sequence = base_grid_sequence
                video = self._generate_video_from_grid(img, grid_sequence, motion_type)
            else:
                single_frame_motion_types = [
                    "elastic_motion",
                ]
                single_motion_type = random.choice(single_frame_motion_types)
                temp_video = self._generate_single_video(img, single_motion_type, params, 25, sequence_seed)
                video = temp_video[:, -1:, :, :]  
            
            videos.append(video)
        
        return videos, motion_type

    def _generate_video_from_grid(self, image: torch.Tensor, grid_sequence: torch.Tensor, motion_type: str) -> torch.Tensor:
        dtype = image.dtype
        if self.force_float32_on_cpu and dtype == torch.bfloat16:
            image = image.float()
            convert_back = True
        else:
            convert_back = False
        
        C, _, H, W = image.shape
        grid_sequence = grid_sequence.detach()
        
        input_image = image.squeeze(1)  # [C, H, W]
        input_image = input_image.unsqueeze(0)  # [1, C, H, W]
        
        frames = []
        if motion_type.endswith("_reveal"):
            padding_mode = 'border' 
        else:
            padding_mode = 'reflection'
        
        for i in range(grid_sequence.shape[0]):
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
        
        return video
    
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
        
        if "_elastic_motion" in motion_type:
            base_motion_type = motion_type.replace("_elastic_motion", "")
            base_grid_sequence = self._generate_grid_sequence(base_grid, base_motion_type, params, num_frames, rng)
            elastic_params = {
                "alpha": params.get("elastic_alpha", 30),
                "sigma": params.get("elastic_sigma", 5)
            }
            displacement_sequence = self._generate_elastic_displacement_sequence(base_grid_sequence, elastic_params, num_frames, rng)
            grid_sequence = base_grid_sequence + displacement_sequence
        else:
            grid_sequence = self._generate_grid_sequence(base_grid, motion_type, params, num_frames, rng)
        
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

    def _generate_grid_sequence(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        if motion_type.startswith("pan") and "stretch" in motion_type:
            return self._generate_pan_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("zoom") and "stretch" in motion_type:
            return self._generate_zoom_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif "rotation" in motion_type and "stretch" in motion_type:
            return self._generate_rotation_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("pan"):
            return self._generate_pan_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("zoom"):
            return self._generate_zoom_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type == "random_rotation":
            return self._generate_rotation_grid_random(base_grid, params, num_frames, rng)
        elif motion_type == "elastic_motion":
            return self._generate_elastic_grid(base_grid, params, num_frames, rng)
        elif motion_type.startswith("flip"): 
            return self._generate_flip_grid(base_grid, motion_type, num_frames, rng)
        elif motion_type == "stretch_global":
            return self._generate_stretch_global_grid(base_grid, params, num_frames, rng)
        elif motion_type == "stretch_local":
            return self._generate_stretch_local_grid(base_grid, params, num_frames, rng)
        else:
            return self._generate_rotation_grid(base_grid, motion_type, params, num_frames, rng)
    
    def _generate_elastic_displacement_sequence(self, base_grid_sequence: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Add elastic heat distortion to a shared base trajectory (paper §C.10).

        Equation: task.dedistortion

        Implemented formula:
            D_heat_t = alpha_0/max(H,W) * GaussianBlur(N_t,sigma) * tau
            G_dist_t = G_base_motion_t + D_heat_t
            training_pair = (sample(I,G_dist), sample(I,G_base_motion))

        where this helper returns only D_heat [F,H,W,2]. generate_motion_videos adds
        it to the first item in combined elastic-motion modes.

        Paper / implementation: N_t is a seeded uniform displacement field; later
        items retain the shared base grid.
        """

        T, H, W, _ = base_grid_sequence.shape
        alpha = params.get("alpha", 50) / max(H, W)  
        sigma = params.get("sigma", 5)  
        displacement_sequence = []
        random_state = np.random.RandomState(rng.randint(0, 2**32 - 1))
        
        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
            dx = torch.tensor(random_state.rand(H, W) * 2 - 1)
            dy = torch.tensor(random_state.rand(H, W) * 2 - 1)
            
            dx = torch.tensor(cv2.GaussianBlur(dx.numpy(), (0, 0), sigma))
            dy = torch.tensor(cv2.GaussianBlur(dy.numpy(), (0, 0), sigma))
            
            displacement = torch.stack([dx, dy], dim=-1) * alpha * progress
            displacement_sequence.append(displacement)
        
        return torch.stack(displacement_sequence)  # [T, H, W, 2]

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
    
