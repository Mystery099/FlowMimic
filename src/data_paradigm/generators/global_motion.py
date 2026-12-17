"""FlowMimic exploration-stage motion generator ``WarpFieldGenerator_global``.

This generator carries the additional photographic motion types of the paper's
appendix ("Additional Motion Types"): orbital, spiral, wave, breathing, Dutch
angle, macro, camera shake, composite and the stretch-local variant, each
implemented as its own warping function over the canonical base grid. The
additional types are not enabled by default; they can be activated on demand
by passing them through ``motion_types`` (their sampling defaults live in
``motion_params``).

Ported from the repository implementation: ``WarpFieldGenerator_global``, 
with the stretch-local variant taken from
``WarpFieldGenerator_id_deletion``'s local stretch grid (deformation centres confined
to ``[0.2, 0.8]^2``, linear radial attenuation).
"""

from typing import List, Optional, Dict, Tuple
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from ._base_generator import WarpFieldGeneratorBase

# C.11 · Additional Motion Types (orbital / spiral / wave / composite / camera shake / breathing / dutch angle / macro / stretch-local variant) · related: src/data_paradigm/datasets/id_replace.py (motion captions)
class WarpFieldGenerator_global(WarpFieldGeneratorBase):
    """Assign shared or independent motion types according to edit mode.

    ``noref_local_edit`` shares a motion across items; ``hasref_local_edit`` aligns
    the designated source and target motion types; ``global_edit`` samples a type
    per item. Multi-frame clips reuse a sequence seed, while single-frame inputs are
    cloned. Returns ``[C, T, H, W]`` clips and a list of per-item motion labels.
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
                "elastic_motion",
                # "stretch_global", "stretch_local",
                # "stretch_local_variant",
                # "orbital",  
                # "spiral",   
                # "wave",     
                # "composite", 
                # "camera_shake",    
                # "breathing",       
                # "dutch_angle",     
                # "macro_motion",    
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
                },
                "stretch_local_variant": {  
                    "min_strength": 0.1,
                    "max_strength": 0.3,
                    "min_radius": 0.1,
                    "max_radius": 0.3,
                    "min_points": 1,
                    "max_points": 3
                },
                "orbital": {  
                    "min_radius": 0.2,
                    "max_radius": 0.5,
                    "min_angle": 30,
                    "max_angle": 180,
                    "min_segments": 1,
                    "max_segments": 3
                },
                "spiral": {  
                    "min_radius": 0.2,
                    "max_radius": 0.5,
                    "min_rotations": 1,
                    "max_rotations": 3,
                    "min_scale": 0.5,
                    "max_scale": 1.5
                },
                "wave": {  
                    "min_amplitude": 0.05,
                    "max_amplitude": 0.2,
                    "min_frequency": 0.5,
                    "max_frequency": 2.0,
                    "min_speed": 0.5,
                    "max_speed": 2.0
                },
                "composite": {},  # parameters are generated at runtime
                "camera_shake": {  
                    "min_intensity": 0.01,
                    "max_intensity": 0.05,
                    "min_frequency": 5.0,
                    "max_frequency": 15.0
                },
                "breathing": {  
                    "min_intensity": 0.05,
                    "max_intensity": 0.15,
                    "min_speed": 0.5,
                    "max_speed": 2.0
                },
                "dutch_angle": {  
                    "min_angle": -15,
                    "max_angle": 15,
                    "min_speed": 0.5,
                    "max_speed": 2.0
                },
                "macro_motion": {  
                    "min_intensity": 0.01,
                    "max_intensity": 0.05,
                    "min_frequency": 0.5,
                    "max_frequency": 2.0,
                    "min_speed": 0.5,
                    "max_speed": 2.0
                },
            }
        else:
            self.motion_params = motion_params
        
        self._rng = random.Random(random_seed)
    
    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int], motion_type_key: str, ref_image_index: int = 0) -> Tuple[List[torch.Tensor], str]:
        motion_weights = []
        for motion in self.motion_types:
            if any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
                motion_weights.append(0.0)  
            else:
                motion_weights.append(1.0) 
        if motion_type_key == "noref_local_edit":
            motion_type = self._rng.choices(
                self.motion_types,
                weights=motion_weights,
                k=1
            )[0]
            params = self.motion_params.get(motion_type, {})
            motion_type_lst = [motion_type] * len(images)
        elif motion_type_key == "hasref_local_edit":
            motion_type = self._rng.choices(
                self.motion_types,
                weights=motion_weights,
                k=1
            )[0]
            motion_type_lst = [self._rng.choices(self.motion_types, weights=motion_weights, k=1)[0] for _ in range(len(images))]
            motion_type_lst[ref_image_index] = motion_type
            motion_type_lst[-1] = motion_type
        elif motion_type_key == "global_edit":
            motion_type_lst = [self._rng.choices(self.motion_types, weights=motion_weights, k=1)[0] for _ in range(len(images))]
        else:
            raise ValueError(
                "motion_type_key must be one of: noref_local_edit, hasref_local_edit, global_edit"
            )

        sequence_seed = self._rng.randint(0, 2**32 - 1)
        
        videos = []
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1:
                video = self._generate_single_video(img, motion_type_lst[idx], self.motion_params.get(motion_type_lst[idx], {}), num_frames_lst[idx], sequence_seed)
            else:
                video = img.clone()
            videos.append(video)
        
        return videos, motion_type_lst
    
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
        
        if motion_type.startswith("pan"):
            grid_sequence = self._generate_pan_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("zoom"):
            grid_sequence = self._generate_zoom_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type == "random_rotation":
            grid_sequence = self._generate_rotation_grid_random(base_grid, params, num_frames, rng)
        elif motion_type == "elastic_motion":
            grid_sequence = self._generate_elastic_grid(base_grid, params, num_frames, rng)
        elif motion_type == "stretch_local_variant":
            grid_sequence = self._generate_stretch_local_variant_grid(base_grid, params, num_frames, rng)
        elif motion_type.startswith("stretch"): 
            grid_sequence = self._generate_stretch_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type == "orbital": 
            grid_sequence = self._generate_orbital_grid(base_grid, params, num_frames, rng)
        elif motion_type == "spiral":  
            grid_sequence = self._generate_spiral_grid(base_grid, params, num_frames, rng)
        elif motion_type == "wave":    
            grid_sequence = self._generate_wave_grid(base_grid, params, num_frames, rng)
        elif motion_type == "composite":
            grid_sequence = self._generate_composite_grid(base_grid, params, num_frames, rng)
        elif motion_type == "camera_shake":  
            grid_sequence = self._generate_camera_shake_grid(base_grid, params, num_frames, rng)
        elif motion_type == "breathing":     
            grid_sequence = self._generate_breathing_grid(base_grid, params, num_frames, rng)
        elif motion_type == "dutch_angle":   
            grid_sequence = self._generate_dutch_angle_grid(base_grid, params, num_frames, rng)
        elif motion_type == "macro_motion":  
            grid_sequence = self._generate_macro_grid(base_grid, params, num_frames, rng)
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
    
    def _generate_camera_shake_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct shake sampling grids (paper §C.11).

        Equation: motion.shake

        Implemented formula:
            G_t = G_base + (A_x*sin(2*pi*f_x*tau), A_y*sin(2*pi*f_y*tau))

        where A_x/A_y and f_x/f_y are sampled independently; output is [F,H,W,2].

        Paper / implementation: Motion is deterministic within the call after those
        parameters are sampled.
        """

        min_intensity = params.get("min_intensity", 0.01)
        max_intensity = params.get("max_intensity", 0.05)
        min_frequency = params.get("min_frequency", 5.0)
        max_frequency = params.get("max_frequency", 15.0)
        
        H, W, _ = base_grid.shape
        
        intensity_x = rng.uniform(min_intensity, max_intensity)
        intensity_y = rng.uniform(min_intensity, max_intensity)
        frequency_x = rng.uniform(min_frequency, max_frequency)
        frequency_y = rng.uniform(min_frequency, max_frequency)
        
        time = torch.linspace(0, 1, num_frames, device=base_grid.device)
        
        offset_x = intensity_x * torch.sin(2 * math.pi * frequency_x * time)
        offset_y = intensity_y * torch.sin(2 * math.pi * frequency_y * time)
        
        offset_x = offset_x.view(-1, 1, 1, 1)
        offset_y = offset_y.view(-1, 1, 1, 1)
        
        grid_sequence = base_grid.unsqueeze(0).repeat(num_frames, 1, 1, 1)  # [T, H, W, 2]
        
        grid_sequence[..., 0] += offset_x.squeeze(-1)  
        grid_sequence[..., 1] += offset_y.squeeze(-1)  
        
        return grid_sequence  # [T, H, W, 2]
    
    def _generate_breathing_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct breathing sampling grids (paper §C.11).

        Equation: motion.breathing

        Implemented formula:
            G_t = G_base / (1+beta*sin(2*pi*nu*tau))

        where intensity=beta; speed=nu; time is linspace(0,1,F).

        Paper / implementation: The same scalar scale is applied to both coordinate
        axes.
        """

        min_intensity = params.get("min_intensity", 0.05)
        max_intensity = params.get("max_intensity", 0.15)
        min_speed = params.get("min_speed", 0.5)
        max_speed = params.get("max_speed", 2.0)
        
        H, W, _ = base_grid.shape
        
        intensity = rng.uniform(min_intensity, max_intensity)
        speed = rng.uniform(min_speed, max_speed)
        
        time = torch.linspace(0, 1, num_frames, device=base_grid.device)
        time_tensor = torch.tensor(time, device=base_grid.device)
        
        scale = 1.0 + intensity * torch.sin(2 * math.pi * speed * time_tensor)
        
        scale = scale.view(-1, 1, 1, 1)
        
        grid_sequence = base_grid.unsqueeze(0).repeat(num_frames, 1, 1, 1)
        
        grid_sequence = grid_sequence / scale
        
        return grid_sequence  # [T, H, W, 2]
    
    def _generate_dutch_angle_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct dutch sampling grids (paper §C.11).

        Equation: motion.dutch

        Implemented formula:
            G_t = R(alpha*sin(2*pi*nu*tau)*pi/180) @ G_base

        where angle=alpha is sampled in degrees; speed=nu; each frame uses a 2x2
        rotation matrix.

        Paper / implementation: Rotation acts on normalized sampling coordinates.
        """

        min_angle = params.get("min_angle", -15)
        max_angle = params.get("max_angle", 15)
        min_speed = params.get("min_speed", 0.5)
        max_speed = params.get("max_speed", 2.0)
        
        H, W, _ = base_grid.shape
        
        angle = rng.uniform(min_angle, max_angle)
        speed = rng.uniform(min_speed, max_speed)
        
        time = torch.linspace(0, 1, num_frames, device=base_grid.device)
        time_tensor = torch.tensor(time, device=base_grid.device)
        
        current_angle = angle * torch.sin(2 * math.pi * speed * time_tensor)
        
        angle_rad = torch.deg2rad(current_angle)
        
        cos_a = torch.cos(angle_rad)
        sin_a = torch.sin(angle_rad)
        rotation_matrix = torch.stack([
            torch.stack([cos_a, -sin_a], dim=1),
            torch.stack([sin_a, cos_a], dim=1)
        ], dim=1)  # [T, 2, 2]
        
        grid_sequence = base_grid.unsqueeze(0).repeat(num_frames, 1, 1, 1)
        
        grid_sequence = torch.einsum('tij, thwj -> thwi', rotation_matrix, grid_sequence)
        
        return grid_sequence  # [T, H, W, 2]

    def _generate_macro_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct macro sampling grids (paper §C.11).

        Equation: motion.macro

        Implemented formula:
            G_t = G_base + A*(sin(2*pi*f*nu*tau), cos(2*pi*f*nu*tau)-1)

        where intensity=A; frequency=f; speed=nu; time is linspace(0,1,F).

        Paper / implementation: The implementation subtracts 1 from the y cosine so
        the first frame is unshifted; the paper equation omits this subtraction.
        """

        min_intensity = params.get("min_intensity", 0.01)
        max_intensity = params.get("max_intensity", 0.05)
        min_frequency = params.get("min_frequency", 0.5)
        max_frequency = params.get("max_frequency", 2.0)
        min_speed = params.get("min_speed", 0.5)
        max_speed = params.get("max_speed", 2.0)
        
        H, W, _ = base_grid.shape
        
        intensity = rng.uniform(min_intensity, max_intensity)
        frequency = rng.uniform(min_frequency, max_frequency)
        speed = rng.uniform(min_speed, max_speed)
        
        time = torch.linspace(0, 1, num_frames, device=base_grid.device)
        time_tensor = torch.tensor(time, device=base_grid.device)
        
        offset_x = intensity * torch.sin(2 * math.pi * frequency * time_tensor * speed)
        offset_y = intensity * (torch.cos(2 * math.pi * frequency * time_tensor * speed) - 1.0)
        
        offset_x = offset_x.view(-1, 1, 1, 1)
        offset_y = offset_y.view(-1, 1, 1, 1)
        
        grid_sequence = base_grid.unsqueeze(0).repeat(num_frames, 1, 1, 1)
        
        grid_sequence[..., 0] += offset_x.squeeze(-1) 
        grid_sequence[..., 1] += offset_y.squeeze(-1) 
        
        return grid_sequence  # [T, H, W, 2]
    
    def _generate_elastic_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        alpha = params.get("alpha", 50) / max(H, W)  
        sigma = params.get("sigma", 5)
        grid_sequence = []
        
        random_state = np.random.RandomState(rng.randint(0, 2**32 - 1))
        
        for i in range(num_frames):
            progress = i / num_frames
            dx = torch.tensor(random_state.rand(H, W) * 2 - 1)
            dy = torch.tensor(random_state.rand(H, W) * 2 - 1)
            
            dx = torch.tensor(cv2.GaussianBlur(dx.numpy(), (0, 0), sigma))
            dy = torch.tensor(cv2.GaussianBlur(dy.numpy(), (0, 0), sigma))
            
            displacement = torch.stack([dx, dy], dim=-1) * alpha * progress
            
            grid = base_grid.clone() + displacement
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_stretch_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        if motion_type == "stretch_global":
            return self._generate_global_stretch_grid(base_grid, params, num_frames, rng)
        else:  # stretch_local
            return self._generate_local_stretch_grid(base_grid, params, num_frames, rng)
    
    def _generate_orbital_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct orbital sampling grids (paper §C.11).

        Equation: motion.orbital

        Implemented formula:
            G_t = G_base + r*(cos(theta_t)-1, sin(theta_t))

        where radius=r; each segment supplies angle and direction; the code
        accumulates signed progress*angle into current_angle on every frame.

        Paper / implementation: The coordinate formula matches the paper, but angle
        updates are cumulative within each segment rather than interpolation from a
        fixed segment start.
        """

        min_radius = params.get("min_radius", 0.2)
        max_radius = params.get("max_radius", 0.5)
        min_angle = params.get("min_angle", 30)
        max_angle = params.get("max_angle", 180)
        min_segments = params.get("min_segments", 1)
        max_segments = params.get("max_segments", 3)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        radius = rng.uniform(min_radius, max_radius)
        
        num_segments = rng.randint(min_segments, max_segments)
        
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)
        
        segment_angles = []
        segment_directions = []
        segment_frames = []
        
        for i in range(num_segments):
            angle = rng.uniform(min_angle, max_angle)
            direction = rng.choice(["clockwise", "anticlockwise"])
            
            segment_angles.append(angle)
            segment_directions.append(direction)
            segment_frames.append(frames_per_segment[i])
        
        current_angle = 0.0
        
        for seg_idx in range(num_segments):
            angle = segment_angles[seg_idx]
            direction = segment_directions[seg_idx]
            frames_in_segment = segment_frames[seg_idx]
            
            for frame_idx in range(frames_in_segment):
                progress = frame_idx / max(1, frames_in_segment - 1)
                
                if direction == "clockwise":
                    current_angle -= progress * angle
                else:
                    current_angle += progress * angle
                
                angle_rad = torch.deg2rad(torch.tensor(current_angle))
                
                offset_x = radius * (torch.cos(angle_rad) - 1)
                offset_y = radius * torch.sin(angle_rad)
                
                grid = base_grid.clone()
                grid[..., 0] += offset_x
                grid[..., 1] += offset_y
                
                grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_global_stretch_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_stretch_x = params.get("min_stretch_x", 0.8)
        max_stretch_x = params.get("max_stretch_x", 1.2)
        min_stretch_y = params.get("min_stretch_y", 0.8)
        max_stretch_y = params.get("max_stretch_y", 1.2)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 4)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_segments = rng.randint(min_segments, max_segments)
        
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)
        
        segment_stretch_x = []
        segment_stretch_y = []
        segment_frames = []
        
        for i in range(num_segments):
            stretch_x = rng.uniform(min_stretch_x, max_stretch_x)
            stretch_y = rng.uniform(min_stretch_y, max_stretch_y)
            segment_stretch_x.append(stretch_x)
            segment_stretch_y.append(stretch_y)
            segment_frames.append(frames_per_segment[i])
        
        current_grid = base_grid.clone()
        for seg_idx in range(num_segments):
            stretch_x = segment_stretch_x[seg_idx]
            stretch_y = segment_stretch_y[seg_idx]
            frames_in_segment = segment_frames[seg_idx]
            
            for frame_idx in range(frames_in_segment):
                progress = frame_idx / max(1, frames_in_segment - 1)
                grid = current_grid.clone()
                
                grid[..., 0] = grid[..., 0] * (1 + progress * (stretch_x - 1))
                grid[..., 1] = grid[..., 1] * (1 + progress * (stretch_y - 1))
                
                grid_sequence.append(grid)
            
            current_grid = grid_sequence[-1].clone()
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    

    def _generate_spiral_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct spiral sampling grids (paper §C.11).

        Equation: motion.spiral

        Implemented formula:
            G_t = G_base/s(t) + (r(t)*cos(theta_t)-r_start, r(t)*sin(theta_t))

        where s(t)=1+tau*(end_scale-1); radius interpolates sampled endpoints;
        theta_t=tau*rotations*2*pi.

        Paper / implementation: The paper also rotates G_base with R(theta_t). This
        implementation translates around the spiral and scales the grid, but does
        not rotate the grid itself.
        """

        min_radius = params.get("min_radius", 0.2)
        max_radius = params.get("max_radius", 0.5)
        min_rotations = params.get("min_rotations", 1)
        max_rotations = params.get("max_rotations", 3)
        min_scale = params.get("min_scale", 0.5)
        max_scale = params.get("max_scale", 1.5)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        start_radius = rng.uniform(min_radius, max_radius)
        end_radius = rng.uniform(min_radius, max_radius)
        rotations = rng.uniform(min_rotations, max_rotations)
        end_scale = rng.uniform(min_scale, max_scale)
        direction = rng.choice(["inward", "outward"])
        
        for i in range(num_frames):
            progress = i / (num_frames - 1)
            
            if direction == "inward":
                radius = start_radius - progress * (start_radius - end_radius)
            else:
                radius = start_radius + progress * (end_radius - start_radius)
            
            angle = progress * rotations * 360
            
            angle_rad = torch.deg2rad(torch.tensor(angle))
            
            offset_x = radius * torch.cos(angle_rad) - start_radius
            offset_y = radius * torch.sin(angle_rad)
            
            scale = 1 + progress * (end_scale - 1)
            
            grid = base_grid.clone()
            grid = grid / scale
            grid[..., 0] += offset_x
            grid[..., 1] += offset_y
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_wave_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct wave sampling grids (paper §C.11).

        Equation: motion.wave

        Implemented formula:
            G_t = G_base + (A_x*sin(2*pi*f_x*nu*tau), A_y*sin(2*pi*f_y*nu*tau))

        where amplitude_x/y=A_x/y; frequency_x/y=f_x/y; speed=nu; tau=t/(F-1).

        Paper / implementation: This implementation divides by F-1 and expects more
        than one requested frame.
        """

        min_amplitude = params.get("min_amplitude", 0.05)
        max_amplitude = params.get("max_amplitude", 0.2)
        min_frequency = params.get("min_frequency", 0.5)
        max_frequency = params.get("max_frequency", 2.0)
        min_speed = params.get("min_speed", 0.5)
        max_speed = params.get("max_speed", 2.0)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        amplitude_x = rng.uniform(min_amplitude, max_amplitude)
        amplitude_y = rng.uniform(min_amplitude, max_amplitude)
        frequency_x = rng.uniform(min_frequency, max_frequency)
        frequency_y = rng.uniform(min_frequency, max_frequency)
        speed = rng.uniform(min_speed, max_speed)
        
        for i in range(num_frames):
            time = i / (num_frames - 1) * speed
            
            time_tensor = torch.tensor(time, device=base_grid.device)
            
            offset_x = amplitude_x * torch.sin(2 * math.pi * frequency_x * time_tensor)
            offset_y = amplitude_y * torch.sin(2 * math.pi * frequency_y * time_tensor)
            
            grid = base_grid.clone()
            grid[..., 0] += offset_x.item()  
            grid[..., 1] += offset_y.item()  
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_composite_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        motion_types = rng.sample(["pan", "zoom", "rotation", "wave"], k=rng.randint(2, 4))
        
        motion_params = {}
        if "pan" in motion_types:
            motion_params["pan"] = {
                "distance": rng.uniform(0.2, 0.8),
                "direction": rng.choice(["left", "right", "up", "down"])
            }
        
        if "zoom" in motion_types:
            zoom_type = rng.choice(["in", "out"])
            if zoom_type == "in":
                target_scale = rng.uniform(0.85, 0.95)
            else:
                target_scale = rng.uniform(1.1, 1.5)
            motion_params["zoom"] = {
                "target_scale": target_scale,
                "type": zoom_type
            }
        
        if "rotation" in motion_types:
            motion_params["rotation"] = {
                "max_angle": rng.uniform(15, 45),
                "direction": rng.choice(["clockwise", "anticlockwise"])
            }
        
        if "wave" in motion_types:
            motion_params["wave"] = {
                "amplitude": rng.uniform(0.05, 0.15),
                "frequency": rng.uniform(0.5, 2.0),
                "speed": rng.uniform(0.5, 2.0)
            }
        
        for i in range(num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()
            
            if "pan" in motion_params:
                pan_params = motion_params["pan"]
                if pan_params["direction"] == "left":
                    grid[..., 0] -= progress * pan_params["distance"]
                elif pan_params["direction"] == "right":
                    grid[..., 0] += progress * pan_params["distance"]
                elif pan_params["direction"] == "up":
                    grid[..., 1] -= progress * pan_params["distance"]
                else:  # down
                    grid[..., 1] += progress * pan_params["distance"]
            
            if "zoom" in motion_params:
                zoom_params = motion_params["zoom"]
                scale = 1 + progress * (zoom_params["target_scale"] - 1)
                grid = grid / scale
            
            if "rotation" in motion_params:
                rot_params = motion_params["rotation"]
                if rot_params["direction"] == "clockwise":
                    angle = -progress * rot_params["max_angle"]
                else:
                    angle = progress * rot_params["max_angle"]
                
                angle_rad = torch.deg2rad(torch.tensor(angle))
                cos_a = torch.cos(angle_rad)
                sin_a = torch.sin(angle_rad)
                rotation_matrix = torch.tensor([
                    [cos_a, -sin_a],
                    [sin_a, cos_a]
                ])
                grid = torch.einsum('ij, hwj -> hwi', rotation_matrix, grid)
            
            if "wave" in motion_params:
                wave_params = motion_params["wave"]
                time = i / (num_frames - 1) * wave_params["speed"]
                time_tensor = torch.tensor(time, device=base_grid.device)
                offset_x = wave_params["amplitude"] * torch.sin(2 * math.pi * wave_params["frequency"] * time_tensor)
                offset_y = wave_params["amplitude"] * (torch.cos(2 * math.pi * wave_params["frequency"] * time_tensor) - 1.0)
                grid[..., 0] += offset_x
                grid[..., 1] += offset_y
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_local_stretch_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_strength = params.get("min_strength", 0.1)
        max_strength = params.get("max_strength", 0.3)
        min_radius = params.get("min_radius", 0.1)
        max_radius = params.get("max_radius", 0.3)
        min_points = params.get("min_points", 1)
        max_points = params.get("max_points", 3)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_points = rng.randint(min_points, max_points)
        
        stretch_points = []
        for _ in range(num_points):
            center_x = rng.uniform(-1, 1)
            center_y = rng.uniform(-1, 1)
            
            angle = rng.uniform(0, 2 * math.pi)
            direction = (math.cos(angle), math.sin(angle))
            
            strength = rng.uniform(min_strength, max_strength)
            
            radius = rng.uniform(min_radius, max_radius)
            
            stretch_points.append({
                "center": (center_x, center_y),
                "direction": direction,
                "strength": strength,
                "radius": radius
            })
        
        for i in range(num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()
            
            for point in stretch_points:
                center_x, center_y = point["center"]
                dir_x, dir_y = point["direction"]
                strength = point["strength"] * progress
                radius = point["radius"]
                
                dx = grid[..., 0] - center_x
                dy = grid[..., 1] - center_y
                distance = torch.sqrt(dx**2 + dy**2)
                
                influence = torch.exp(-(distance**2) / (2 * radius**2))
                
                displacement_x = dir_x * strength * influence
                displacement_y = dir_y * strength * influence
                
                grid[..., 0] += displacement_x
                grid[..., 1] += displacement_y
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_stretch_local_variant_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Construct stretch-sequential sampling grids (paper §C.11).

        Equation: motion.stretch-sequential

        Implemented formula:
            G_t^(j) = G_t^(j-1) + (G_t^(j-1)-c_j)*sigma_j*tau
                       * max(0,1-||G_t^(j-1)-c_j||/rho_j)

        where the updated grid is reused at each deformation center; G_t^(0)=G_base.

        Paper / implementation: Unlike a sum evaluated on the base grid, center
        order can affect the final field.
        """

        min_strength = params.get("min_strength", 0.1)
        max_strength = params.get("max_strength", 0.3)
        min_radius = params.get("min_radius", 0.1)
        max_radius = params.get("max_radius", 0.3)
        min_points = params.get("min_points", 1)
        max_points = params.get("max_points", 3)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_points = rng.randint(min_points, max_points)
        
        points = []
        for i in range(num_points):
            x = rng.uniform(0.2, 0.8)
            y = rng.uniform(0.2, 0.8)
            strength = rng.uniform(min_strength, max_strength)
            radius = rng.uniform(min_radius, max_radius)
            points.append((x, y, strength, radius))
        
        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
            grid = base_grid.clone()
            
            for point in points:
                x, y, strength, radius = point
                
                dx = grid[..., 0] - x
                dy = grid[..., 1] - y
                distance = torch.sqrt(dx**2 + dy**2)
                
                intensity = torch.clamp(1.0 - distance / radius, min=0.0)
                intensity = intensity * strength * progress
                
                grid[..., 0] += dx * intensity
                grid[..., 1] += dy * intensity
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_pan_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        if motion_type == "pan_random":
            return self._generate_random_pan_grid(base_grid, params, num_frames, rng)
        elif motion_type == "pan_random_reveal": 
            return self._generate_random_reveal_pan_grid(base_grid, params, num_frames, rng)
        elif motion_type.endswith("_reveal"): 
            return self._generate_reveal_pan_grid(base_grid, motion_type, params, num_frames, rng)
        
        distance = params.get("distance", 0.5)
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        for i in range(num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()
            
            if motion_type == "pan_left":
                grid[..., 0] -= progress * distance
            elif motion_type == "pan_right":
                grid[..., 0] += progress * distance
            elif motion_type == "pan_up":
                grid[..., 1] -= progress * distance
            elif motion_type == "pan_down":
                grid[..., 1] += progress * distance
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2] 
    
    def _generate_random_pan_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        max_distance = params.get("max_distance", 0.8)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 5)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_segments = rng.randint(min_segments, max_segments)
        
        segment_angles = []  
        segment_distances = [] 
        segment_frames = []  
        
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)
        
        for i in range(num_segments):
            angle = rng.uniform(0, 2 * math.pi)
            
            distance = rng.uniform(0.1, max_distance)
            
            segment_angles.append(angle)
            segment_distances.append(distance)
            segment_frames.append(frames_per_segment[i])
        
        current_grid = base_grid.clone()
        for seg_idx in range(num_segments):
            angle = segment_angles[seg_idx]
            distance = segment_distances[seg_idx]
            frames_in_segment = segment_frames[seg_idx]
            
            x_offset = math.cos(angle) * distance
            y_offset = math.sin(angle) * distance
            
            for frame_idx in range(frames_in_segment):
                progress = frame_idx / max(1, frames_in_segment - 1)
                grid = current_grid.clone()
                
                grid[..., 0] += progress * x_offset  
                grid[..., 1] += progress * y_offset  
                
                grid_sequence.append(grid)
            
            current_grid = grid_sequence[-1].clone()
        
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
                progress = i / (transition_frames - 1)
                reversed_sequence[-(i+1)] = base_grid + last_frame_offset * (1 - progress)
        
        return reversed_sequence  
      
    def _generate_zoom_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        if motion_type == "zoom_random":
            return self._generate_random_zoom_grid(base_grid, params, num_frames, rng)
        
        min_scale = params.get("min_scale", 0.5)
        max_scale = params.get("max_scale", 1.0)
        grid_sequence = []
        
        for i in range(num_frames):
            progress = i / (num_frames - 1)
            
            if motion_type == "zoom_in":
                scale = min_scale + progress * (max_scale - min_scale)
            else:  
                scale = max_scale - progress * (max_scale - min_scale)
            
            grid = base_grid.clone()
            grid = grid / scale
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_random_zoom_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_scale = params.get("min_scale", 0.4)
        max_scale = params.get("max_scale", 1.6)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 4)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_segments = rng.randint(min_segments, max_segments)
        
        segment_types = []
        segment_scales = []
        segment_frames = []
        
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)
        
        current_scale = 1.0 
        for i in range(num_segments):
            zoom_type = rng.choice(["in", "out"])
            
            if zoom_type == "in":
                target_scale = rng.uniform(1.01, max_scale)  
            else:
                target_scale = rng.uniform(min_scale, 0.99)  
            
            segment_types.append(zoom_type)
            segment_scales.append((current_scale, target_scale))
            segment_frames.append(frames_per_segment[i])
            
            current_scale = target_scale
        
        for seg_idx in range(num_segments):
            zoom_type = segment_types[seg_idx]
            start_scale, target_scale = segment_scales[seg_idx]
            frames_in_segment = segment_frames[seg_idx]
            
            for frame_idx in range(frames_in_segment):
                progress = frame_idx / max(1, frames_in_segment - 1)
                
                if zoom_type == "in":
                    scale = start_scale - progress * (start_scale - target_scale)
                else: 
                    scale = start_scale + progress * (target_scale - start_scale)
                
                grid = base_grid.clone()
                grid = grid / scale
                grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
    
    def _generate_rotation_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        max_angle = params.get("max_angle", 30)
        grid_sequence = []
        
        for i in range(num_frames):
            progress = i / (num_frames - 1)
            
            if motion_type == "anticlockwise_rotation":
                angle = progress * max_angle
            else:  
                angle = -progress * max_angle
            
            angle_rad = torch.deg2rad(torch.tensor(angle))
            
            cos_a = torch.cos(angle_rad)
            sin_a = torch.sin(angle_rad)
            rotation_matrix = torch.tensor([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])
            
            grid = torch.einsum('ij, hwj -> hwi', rotation_matrix, base_grid)
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]     
    
    def _generate_rotation_grid_random(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_angle = params.get("min_angle", -45)
        max_angle = params.get("max_angle", 45)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 4)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_segments = rng.randint(min_segments, max_segments)
        
        segment_angles = []
        segment_directions = [] 
        segment_frames = []
        
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)
        
        for i in range(num_segments):
            direction = rng.choice(["clockwise", "anticlockwise"])
            
            angle = rng.uniform(min_angle, max_angle)
            
            segment_angles.append(angle)
            segment_directions.append(direction)
            segment_frames.append(frames_per_segment[i])
        
        current_grid = base_grid.clone()
        for seg_idx in range(num_segments):
            angle = segment_angles[seg_idx]
            direction = segment_directions[seg_idx]
            frames_in_segment = segment_frames[seg_idx]
            
            for frame_idx in range(frames_in_segment):
                progress = frame_idx / max(1, frames_in_segment - 1)
                grid = current_grid.clone()
                
                current_angle = progress * angle
                if direction == "clockwise":
                    current_angle = -current_angle
                
                angle_rad = torch.deg2rad(torch.tensor(current_angle))
                
                cos_a = torch.cos(angle_rad)
                sin_a = torch.sin(angle_rad)
                rotation_matrix = torch.tensor([
                    [cos_a, -sin_a],
                    [sin_a, cos_a]
                ])
                
                grid = torch.einsum('ij, hwj -> hwi', rotation_matrix, grid)
                grid_sequence.append(grid)
            
            current_grid = grid_sequence[-1].clone()
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]
