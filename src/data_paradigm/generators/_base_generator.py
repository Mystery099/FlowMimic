"""Common base class for FlowMimic motion / flow-field generators.

``WarpFieldGenerator_ref_sin``, ``WarpFieldGenerator_id_insert``, ``WarpFieldGenerator_id_replace``
and ``WarpFieldGenerator_id_replace_cloth`` share the same motion family and the same
per-family sampling-grid builders; they differ only in their default motion
parameters and in a few paradigm-specific methods.  This base class holds the
shared ``__init__`` (which reads the subclass ``_DEFAULT_MOTION_TYPES`` /
``_DEFAULT_MOTION_PARAMS``) together with every fully shared method, so the
public names, signatures and numerical behaviour stay unchanged.
"""

from copy import deepcopy
from typing import Dict, List, Optional, Tuple
import math
import random

import numpy as np
import torch
import cv2

class WarpFieldGeneratorBase:
    """Share motion sampling and normalized-grid builders across paradigms.

    Subclasses supply default motion parameters and ``_generate_single_video``. The
    shared entry point consumes ``[C, 1, H, W]`` images and per-item frame counts,
    returning ``[C, T, H, W]`` clips plus one motion label. Multi-frame items reuse
    a sequence seed; single-frame items use a separate zoom/crop augmentation and
    need not stay pixel-aligned.
    """

    _DEFAULT_MOTION_TYPES: Optional[List[str]] = None
    _DEFAULT_MOTION_PARAMS: Optional[Dict[str, Dict]] = None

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
            self.motion_types = list(self._DEFAULT_MOTION_TYPES or ())
        else:
            self.motion_types = list(motion_types)

        if motion_params is None:
            self.motion_params = deepcopy(self._DEFAULT_MOTION_PARAMS or {})
        else:
            self.motion_params = deepcopy(motion_params)

        if not self.motion_types:
            raise ValueError("motion_types must contain at least one motion")
        missing_params = [motion for motion in self.motion_types if motion not in self.motion_params]
        if missing_params:
            raise ValueError(f"Missing motion parameters for: {', '.join(missing_params)}")

        # Keep generator-local randomness. Seeding Python's module-level RNG made
        # dataloader workers interfere with one another and made reproducibility
        # depend on construction order.
        self._rng = random.Random(random_seed)

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:
        """Construct motion clips with a shared trajectory seed (paper §3.2).

        Equation: warp.pair

        Implemented formula:
            G_t = W(G_base, motion_type, t, params, sequence_seed)
            V_source[t] = sample(I_source, G_t); V_target[t] = sample(I_target, G_t)

        where images contain [C, 1, H, W] tensors; num_frames_lst specifies each
        clip length. Multi-frame calls reuse motion_type, params, and sequence_seed.

        Paper / implementation: Matching grids require matching geometry and frame
        counts. Single-frame auxiliary images take a separate zoom/crop branch, so
        the shared-grid claim does not apply to them.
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
                single_frame_motion_types = [
                    # "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                    # "zoom_in",
                    # "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                    # "flip_horizontal",
                    "zoom_out"  # zoom_out's falling scale keeps the final frame at min_scale, the reference-augmentation target
                ]
                single_motion_type = self._rng.choice(single_frame_motion_types)
                # single_params = self.motion_params.get(single_motion_type, {})
                if single_motion_type == "zoom_out":
                    rand_num = self._rng.random()
                    if rand_num < 0.45:
                        single_params = {"min_scale": 1.3, "max_scale": 1.9}
                    elif rand_num < 0.9:
                        single_params = {"min_scale": 0.8, "max_scale": 0.95}
                    else:
                        single_params = {"min_scale": 1.0, "max_scale": 1.0}
                
                if single_motion_type.startswith("flip"):
                    temp_video = self._generate_single_video(img, single_motion_type, single_params, 2, sequence_seed)
                else:
                    temp_video = self._generate_single_video(img, single_motion_type, single_params, 25, sequence_seed)
                video = temp_video[:, -1:, :, :]  
                video = self._random_crop(video).clone()
                # video = img.clone()
            videos.append(video)
        
        return videos, motion_type

    def _random_crop(self, video: torch.Tensor) -> torch.Tensor:
        """Crop a few percent off each side (aligned to 16 px) for single-frame pairs."""
        C, T, H, W = video.shape
        
        crop_percent_h = self._rng.uniform(0.05, 0.10)
        crop_percent_w = self._rng.uniform(0.05, 0.10)
        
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
        
        start_h = self._rng.randint(0, max_start_h)
        start_w = self._rng.randint(0, max_start_w)
        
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

    def _generate_pan_stretch_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Compose pan and stretch transformations (paper §3.2).

        Equation: warp.compose-pan

        Implemented formula:
            G_t = Stretch(G_base,t) + tau*d

        where the stretch field is constructed first, then the named outer
        transformation is applied to each grid. progress is frame progress in [0,1].

        Paper / implementation: Transformation order matters; this is a
        specialization of W_2(W_1(G_base)). Zoom follows the visual naming
        documented in warp.zoom.
        """
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        pan_direction = motion_type.split("_")[1]
        stretch_type = "global" if "global" in motion_type else "local"
        
        pan_distance = params.get("pan_distance", 0.3)
        
        if pan_direction == "down":
            pan_offset = torch.tensor([0.0, pan_distance])
        elif pan_direction == "up":
            pan_offset = torch.tensor([0.0, -pan_distance])
        elif pan_direction == "left":
            pan_offset = torch.tensor([-pan_distance, 0.0])
        else:  # right
            pan_offset = torch.tensor([pan_distance, 0.0])
        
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
            
            grid[..., 0] += progress * pan_offset[0]
            grid[..., 1] += progress * pan_offset[1]
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_zoom_stretch_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Compose zoom and stretch transformations (paper §3.2).

        Equation: warp.compose-zoom

        Implemented formula:
            G_t = Stretch(G_base,t) / s(t)

        where the stretch field is constructed first, then the named outer
        transformation is applied to each grid. progress is frame progress in [0,1].

        Paper / implementation: Transformation order matters; this is a
        specialization of W_2(W_1(G_base)). Zoom follows the visual naming
        documented in warp.zoom.
        """
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        zoom_type = "zoom_" + motion_type.split("_")[1]
        stretch_type = "global" if "global" in motion_type else "local"
        
        min_scale = params.get("min_scale", 1.0)
        max_scale = params.get("max_scale", 1.5)
        
        if zoom_type == "zoom_in":
            start_scale = min_scale
            end_scale = max_scale
        elif zoom_type == "zoom_out":
            start_scale = max_scale
            end_scale = min_scale
        else:  # zoom_random
            zoom_type = rng.choice(["in", "out"])
            if zoom_type == "in":
                start_scale = min_scale
                end_scale = max_scale
            else:
                start_scale = max_scale
                end_scale = min_scale
        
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
            
            if zoom_type == "in":
                scale = start_scale - progress * (start_scale - end_scale)
            else:  # zoom_out
                scale = start_scale + progress * (end_scale - start_scale)
            
            grid = grid / scale
            
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_rotation_stretch_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Compose rotation and stretch transformations (paper §3.2).

        Equation: warp.compose-rotation

        Implemented formula:
            G_t = R(theta(t)) @ Stretch(G_base,t)

        where the stretch field is constructed first, then the named outer
        transformation is applied to each grid. progress is frame progress in [0,1].

        Paper / implementation: Transformation order matters; this is a
        specialization of W_2(W_1(G_base)). Zoom follows the visual naming
        documented in warp.zoom.
        """
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        rotation_type = "_".join(motion_type.split("_")[:2])
        stretch_type = "global" if "global" in motion_type else "local"
        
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

    def _generate_stretch_global_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Interpolate anisotropic scales within each motion segment (paper §3.2).

        Equation: warp.stretch-global

        Implemented formula:
            tau_j = j/(f_i-1) if f_i>1 else 0
            s(t) = s_previous + tau_j*(s_target-s_previous)
            G_t = (s_x(t)*G_base[...,0], s_y(t)*G_base[...,1])

        where segment_frames supplies f_i; current_stretch_x/y and
        target_stretch_x/y are the endpoint scales.

        Paper / implementation: This base implementation interpolates absolute
        endpoint scales rather than accumulating segment multipliers.
        """
        min_stretch_x = params.get("min_stretch_x", 0.8)
        max_stretch_x = params.get("max_stretch_x", 1.2)
        min_stretch_y = params.get("min_stretch_y", 0.8)
        max_stretch_y = params.get("max_stretch_y", 1.2)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 4)
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        num_segments = rng.randint(min_segments, max_segments)
        segment_frames = self._distribute_frames(num_frames, num_segments, rng)
        
        segment_stretch_x = []
        segment_stretch_y = []
        for i in range(num_segments):
            stretch_x = rng.uniform(min_stretch_x, max_stretch_x)
            stretch_y = rng.uniform(min_stretch_y, max_stretch_y)
            segment_stretch_x.append(stretch_x)
            segment_stretch_y.append(stretch_y)
        
        current_stretch_x = 1.0
        current_stretch_y = 1.0
        for seg_idx in range(num_segments):
            frames_in_segment = segment_frames[seg_idx]
            target_stretch_x = segment_stretch_x[seg_idx]
            target_stretch_y = segment_stretch_y[seg_idx]
            
            for frame_idx in range(frames_in_segment):
                if frames_in_segment > 1:
                    progress = frame_idx / (frames_in_segment - 1) 
                else:
                    progress = 0  
                grid = base_grid.clone()
                
                stretch_x = current_stretch_x + progress * (target_stretch_x - current_stretch_x)
                stretch_y = current_stretch_y + progress * (target_stretch_y - current_stretch_y)
                
                grid[..., 0] = grid[..., 0] * stretch_x
                grid[..., 1] = grid[..., 1] * stretch_y
                
                grid_sequence.append(grid)
            
            current_stretch_x = target_stretch_x
            current_stretch_y = target_stretch_y
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_stretch_local_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Apply radial local displacement centers sequentially (paper §3.2).

        Equation: warp.stretch-local

        Implemented formula:
            G_t^(0) = G_base
            a_j = max(0, 1-||G_t^(j-1)-c_j||/rho_j) * sigma_j * tau
            G_t^(j) = G_t^(j-1) + (G_t^(j-1)-c_j)*a_j

        where points stores (x,y,strength,radius) = (c_j,sigma_j,rho_j); grid is
        updated in place for each center.

        Paper formula:
            Main text: G_t = G_base + sum_j (G_base-c_j)*gamma_j(||G_base-c_j||)*sigma_j*tau.

        Paper / implementation: The main-text formula sums displacements evaluated
        on the original grid. This helper instead evaluates each center on the
        already displaced grid, matching the sequential variant in Appendix C.11.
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
            x = rng.uniform(-0.8, 0.8)
            y = rng.uniform(-0.8, 0.8)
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

    def _generate_flip_grid(self, base_grid: torch.Tensor, motion_type: str, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Horizontal/vertical flip held after the first frame."""
        grid_sequence = []
        
        if motion_type == "flip_horizontal":
            flip_x = True
            flip_y = False
        elif motion_type == "flip_vertical":
            flip_x = False
            flip_y = True
        else:  # flip_both
            flip_x = True
            flip_y = True
        
        flip_grid = base_grid.clone()
        if flip_x:
            flip_grid[..., 0] = -flip_grid[..., 0]
        if flip_y:
            flip_grid[..., 1] = -flip_grid[..., 1]
        
        for i in range(num_frames):
            if i == 0:
                grid_sequence.append(base_grid.clone())
            else:
                grid_sequence.append(flip_grid.clone())
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_elastic_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Add smoothed random displacement with a temporal ramp (paper §3.2).

        Equation: warp.elastic

        Implemented formula:
            D_t = (alpha_0/max(H,W)) * GaussianBlur(N_t, sigma)
            G_t = G_base + tau * D_t

        where N_t has independent x/y uniform samples in [-1,1]; alpha_0 is
        params["alpha"]; tau=progress.

        Paper / implementation: The seeded NumPy RNG draws a fresh field for each
        frame; source and target reproduce it when given identical seeds and
        geometry.
        """
        H, W, _ = base_grid.shape
        alpha = params.get("alpha", 50) / max(H, W)  
        sigma = params.get("sigma", 5)
        grid_sequence = []
        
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
            
            grid = base_grid.clone() + displacement
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_pan_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Translate the sampling grid (paper §3.2).

        Equation: warp.pan

        Implemented formula:
            tau = t / (F-1)
            G_t = G_base + tau * d
            d = (+/-distance, 0) or (0, +/-distance)

        where progress = tau; num_frames = F; distance is measured in normalized
        grid coordinates. F=1 uses tau=0.

        Paper / implementation: These signs describe sampling coordinates; apparent
        image motion follows inverse sampling. Random and reveal variants dispatch
        to separate builders.
        """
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
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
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
        """Random pan: a chain of straight segments with random angles and lengths."""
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
                if frames_in_segment > 1:
                    progress = frame_idx / (frames_in_segment - 1) 
                else:
                    progress = 0  
                grid = current_grid.clone()
                
                grid[..., 0] += progress * x_offset  
                grid[..., 1] += progress * y_offset  
                
                grid_sequence.append(grid)
            
            current_grid = grid_sequence[-1].clone()
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_reveal_pan_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """End a reveal motion at the base grid (paper §3.2).

        Equation: warp.reveal

        Implemented formula:
            G_t = G_base + (1-tau) * d
            G_(F-1) = G_base

        where d is the signed pan displacement and tau=t/(F-1). The sequence starts
        displaced and approaches the unshifted grid.

        Paper / implementation: Endpoint identities in the paper are motion-family
        conventions, not a universal guarantee for every configured augmentation.
        """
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

    def _generate_random_reveal_pan_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Random reveal pan: the random pan trajectory simply reversed in time."""
        original_sequence = self._generate_random_pan_grid(
            base_grid=base_grid,
            params=params,
            num_frames=num_frames,
            rng=rng
        )
        
        reversed_sequence = original_sequence.flip(dims=[0])  
        
        return reversed_sequence

    def _generate_zoom_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Scale the inverse-sampling grid (paper §3.2).

        Equation: warp.zoom

        Implemented formula:
            G_t = G_base / s(t)
            Code zoom_in:  s(t) = s_min + tau*(s_max-s_min)
            Code zoom_out: s(t) = s_max - tau*(s_max-s_min)

        where min_scale/max_scale = s_min/s_max; progress = tau; output is
        [F,H,W,2].

        Paper / implementation: The zoom direction follows the visual naming —
        zoom_in pushes in from the original image, zoom_out pulls back to it.
        """
        if motion_type == "zoom_random":
            return self._generate_random_zoom_grid(base_grid, params, num_frames, rng)
        
        min_scale = params.get("min_scale", 0.5)
        max_scale = params.get("max_scale", 1.0)
        grid_sequence = []
        
        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
            
            if motion_type == "zoom_in":
                scale = min_scale + progress * (max_scale - min_scale)
            else:  # zoom_out
                scale = max_scale - progress * (max_scale - min_scale)
            
            grid = base_grid.clone()
            grid = grid / scale
            grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_random_zoom_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Random zoom: a chain of random in/out zoom segments."""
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
                if frames_in_segment > 1:
                    progress = frame_idx / (frames_in_segment - 1) 
                else:
                    progress = 0  
                
                if zoom_type == "in":
                    scale = start_scale - progress * (start_scale - target_scale)
                else: 
                    scale = start_scale + progress * (target_scale - start_scale)
                
                grid = base_grid.clone()
                grid = grid / scale
                grid_sequence.append(grid)
        
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_rotation_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        """Rotate sampling coordinates about the origin (paper §3.2).

        Equation: warp.rotation

        Implemented formula:
            theta(t) = +/-tau * max_angle * pi/180
            R(theta) = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]
            G_t[h,w] = R(theta(t)) @ G_base[h,w]

        where max_angle is in degrees; anticlockwise uses the positive sign. Each
        coordinate pair is an (x,y) column vector.

        Paper / implementation: The code returns [F,H,W,2] and uses tau=0 for a
        single frame.
        """
        max_angle = params.get("max_angle", 30)
        grid_sequence = []
        
        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
            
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
        """Random rotation: a chain of random clockwise/anticlockwise segments."""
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
                if frames_in_segment > 1:
                    progress = frame_idx / (frames_in_segment - 1) 
                else:
                    progress = 0  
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

    def _distribute_frames(self, total_frames: int, num_segments: int, rng: random.Random) -> List[int]:
        """Split ``total_frames`` over ``num_segments`` as evenly as possible (shuffled)."""
        base_frames = total_frames // num_segments
        remainder = total_frames % num_segments
        
        frames_per_segment = [base_frames] * num_segments
        for i in range(remainder):
            frames_per_segment[i] += 1
        
        rng.shuffle(frames_per_segment)
        return frames_per_segment
