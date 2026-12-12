"""FlowMimic motion generator ``WarpFieldGenerator_recamera`` for the Recamera-like task.

Online camera-motion generator for the paper's appendix "Recamera-like Task": 
given a reference image it samples a lightweight camera-motion trajectory 
(light pan / rotation / zoom and their pairwise composites), 
then samples a shared editing trajectory over the reveal-free motion types, 
builds a per-frame sampling grid and inverse-samples
each image with ``grid_sample`` to synthesise the paired videos.
"""

from typing import List, Optional, Dict, Tuple
import math
import random

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from ._base_generator import WarpFieldGeneratorBase

# C.10 · Additional Editing Tasks — Recamera-like Task (light motion families + shared editing trajectory) · related: src/data_paradigm/datasets/recamera.py
class WarpFieldGenerator_recamera(WarpFieldGeneratorBase):
    """Construct source, motion-reference, and recamera target clips.

    Expects three ``[C, 1, H, W]`` images and three frame counts. Applies light
    motion to the first image, then a shared stronger trajectory to the second image
    and a duplicate of the first. Returns three ``[C, T, H, W]`` clips and three
    motion labels, despite the historical scalar-label return annotation.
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
                "composite_pan_zoom",
                # "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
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
                "zoom_in": {"min_scale": 0.8, "max_scale": 1.5},
                "zoom_out": {"min_scale": 0.8, "max_scale": 1.5},
                "zoom_random": {"min_scale": 0.9, "max_scale": 1.5, "min_segments": 2, "max_segments": 4},
                "composite_pan_zoom": {
                    "pan_direction": "random",  # "left", "right", "up", "down", "random"
                    "pan_distance": 0.5,
                    "zoom_type": "random",  # "in", "out", "random"
                    "min_scale": 0.9,
                    "max_scale": 1.5
                },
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

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:

        """Transfer a reference camera trajectory to the source content (paper §C.10).

        Equation: task.recamera

        Implemented formula:
            G_source = W(G_base,M_light,t,alpha_light,S1)
            G_ref = G_target = W(G_base,M,t,alpha,S2)
            (V_source,V_ref,V_target)=(sample(I1,G_source),sample(I2,G_ref),sample(I1,G_target))

        where images has three entries; the third is replaced with a clone of the
        first when needed. S1 and S2 are independently sampled.

        Paper / implementation: Returns three clips and a per-item list of motion
        labels. Matching reference/target trajectories do not imply matching image
        content.
        """

        img1 = images[0]
        img2 = images[1]
        img3 = images[2]

        if not torch.equal(img1, img3):
            img3 = img1.clone()

        _, _, H1, W1 = img1.shape
        _, _, H2, W2 = img2.shape

        if H2 != H1 or W2 != W1:
            img2 = F.interpolate(img2, size=(H1, W1), mode='bilinear', align_corners=True)

        y_coords = torch.linspace(-1, 1, H1)
        x_coords = torch.linspace(-1, 1, W1)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1)

        light_motion_seed = random.randint(0, 2**32 - 1)

        shared_motion_seed = random.randint(0, 2**32 - 1)

        light_motion_type = random.choice([
            "light_pan_random",
            "light_rotation_random",
            "light_zoom_random",
            "light_rotation_pan",
            "light_rotation_zoom",
            "light_pan_zoom"
        ])

        light_params = {
            "light_pan_random": {"max_distance": 0.1, "min_segments": 1, "max_segments": 2},
            "light_rotation_random": {"min_angle": -5, "max_angle": 5, "min_segments": 3, "max_segments": 5},
            "light_zoom_random": {"min_scale": 0.98, "max_scale": 1.03, "min_segments": 1, "max_segments": 2},
            "light_rotation_pan": {
                "rotation": {"min_angle": -5, "max_angle": 5},
                "pan": {"max_distance": 0.1}
            },
            "light_rotation_zoom": {
                "rotation": {"min_angle": -5, "max_angle": 5},
                "zoom": {"min_scale": 0.98, "max_scale": 1.03}
            },
            "light_pan_zoom": {
                "pan": {"max_distance": 0.1},
                "zoom": {"min_scale": 0.98, "max_scale": 1.03}
            }
        }

        video1 = self._generate_single_video(
            img1,
            light_motion_type,
            light_params[light_motion_type],
            num_frames_lst[0],
            light_motion_seed
        )

        motion_weights = []
        for motion in self.motion_types:
            if any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
                motion_weights.append(0.0)
            else:
                motion_weights.append(1.0)
        motion_type = random.choices(
            self.motion_types,
            weights=motion_weights,
            k=1
        )[0]
        params = self.motion_params.get(motion_type, {})

        video2 = self._generate_single_video(
            img2,
            motion_type,
            params,
            num_frames_lst[1],
            shared_motion_seed
        )

        video3 = self._generate_single_video(
            img3,
            motion_type,
            params,
            num_frames_lst[2],
            shared_motion_seed
        )

        videos = [video1, video2, video3]
        motion_type = [light_motion_type, motion_type, motion_type]

        return videos, motion_type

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
        base_grid = torch.stack((grid_x, grid_y), dim=-1)

        zoom_factor = 2.5
        base_grid = base_grid / zoom_factor

        if motion_type.startswith("pan"):
            grid_sequence = self._generate_pan_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type.startswith("zoom"):
            grid_sequence = self._generate_zoom_grid(base_grid, motion_type, params, num_frames, rng)
        elif motion_type == "composite_pan_zoom":
            grid_sequence = self._generate_composite_pan_zoom_grid(base_grid, params, num_frames, rng)
        elif motion_type == "random_rotation":
            grid_sequence = self._generate_rotation_grid_random(base_grid, params, num_frames, rng)
        elif motion_type == "elastic_motion":
            grid_sequence = self._generate_elastic_grid(base_grid, params, num_frames, rng)
        elif motion_type.startswith("flip"):
            grid_sequence = self._generate_flip_grid(base_grid, motion_type, num_frames, rng)
        elif motion_type == "light_pan_random":
            grid_sequence = self._generate_light_pan_random(base_grid, params, num_frames, rng)
        elif motion_type == "light_rotation_random":
            grid_sequence = self._generate_light_rotation_random(base_grid, params, num_frames, rng)
        elif motion_type == "light_zoom_random":
            grid_sequence = self._generate_light_zoom_random(base_grid, params, num_frames, rng)
        elif motion_type == "light_rotation_pan":
            grid_sequence = self._generate_light_rotation_pan_grid(base_grid, params, num_frames, rng)
        elif motion_type == "light_rotation_zoom":
            grid_sequence = self._generate_light_rotation_zoom_grid(base_grid, params, num_frames, rng)
        elif motion_type == "light_pan_zoom":
            grid_sequence = self._generate_light_pan_zoom_grid(base_grid, params, num_frames, rng)
        else:
            grid_sequence = self._generate_rotation_grid(base_grid, motion_type, params, num_frames, rng)

        grid_sequence = grid_sequence.detach()

        input_image = image.squeeze(1)
        input_image = input_image.unsqueeze(0)

        frames = []
        if motion_type.endswith("_reveal"):
            padding_mode = 'border'
        else:
            padding_mode = 'reflection'
        for i in range(num_frames):
            grid = grid_sequence[i].unsqueeze(0)
            grid = grid.detach()
            if grid.dtype != input_image.dtype:
                grid = grid.to(input_image.dtype)

            frame = F.grid_sample(
                input_image,
                grid,
                mode='bilinear',
                padding_mode=padding_mode,
                align_corners=True
            )
            del grid

            frames.append(frame.squeeze(0))
        video = torch.stack(frames, dim=1)
        if convert_back:
            video = video.to(dtype)

        del grid_sequence, input_image, base_grid, frames, grid_y, grid_x
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return video


    def _generate_light_rotation_pan_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        grid_sequence = []

        rotation_params = params.get("rotation", {})
        min_angle = rotation_params.get("min_angle", -5)
        max_angle = rotation_params.get("max_angle", 5)

        pan_params = params.get("pan", {})
        max_distance = pan_params.get("max_distance", 0.1)

        rotation_direction = rng.choice(["clockwise", "anticlockwise"])

        rotation_angle = rng.uniform(min_angle, max_angle)

        pan_angle = rng.uniform(0, 2 * math.pi)

        pan_distance = rng.uniform(0.01, max_distance)
        pan_offset_x = math.cos(pan_angle) * pan_distance
        pan_offset_y = math.sin(pan_angle) * pan_distance

        grid_sequence.append(base_grid.clone())

        for i in range(1, num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()

            current_angle = progress * rotation_angle
            if rotation_direction == "clockwise":
                current_angle = -current_angle

            angle_rad = torch.deg2rad(torch.tensor(current_angle))

            cos_a = torch.cos(angle_rad)
            sin_a = torch.sin(angle_rad)
            rotation_matrix = torch.tensor([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])

            grid = torch.einsum('ij, hwj -> hwi', rotation_matrix, grid)

            grid[..., 0] += progress * pan_offset_x
            grid[..., 1] += progress * pan_offset_y

            grid_sequence.append(grid)

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_light_rotation_zoom_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        grid_sequence = []

        rotation_params = params.get("rotation", {})
        min_angle = rotation_params.get("min_angle", -5)
        max_angle = rotation_params.get("max_angle", 5)

        zoom_params = params.get("zoom", {})
        min_scale = zoom_params.get("min_scale", 0.98)
        max_scale = zoom_params.get("max_scale", 1.02)

        rotation_direction = rng.choice(["clockwise", "anticlockwise"])

        rotation_angle = rng.uniform(min_angle, max_angle)

        zoom_type = rng.choice(["in", "out"])

        if zoom_type == "in":
            start_scale = 1.0
            end_scale = max_scale
        else:  # zoom_out
            start_scale = 1.0
            end_scale = min_scale

        grid_sequence.append(base_grid.clone())

        for i in range(1, num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()

            current_angle = progress * rotation_angle
            if rotation_direction == "clockwise":
                current_angle = -current_angle

            angle_rad = torch.deg2rad(torch.tensor(current_angle))

            cos_a = torch.cos(angle_rad)
            sin_a = torch.sin(angle_rad)
            rotation_matrix = torch.tensor([
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ])

            grid = torch.einsum('ij, hwj -> hwi', rotation_matrix, grid)

            if zoom_type == "in":
                scale = start_scale - progress * (start_scale - end_scale)
            else:  # zoom_out
                scale = start_scale + progress * (end_scale - start_scale)

            grid = grid / scale

            grid_sequence.append(grid)

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_light_pan_zoom_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        grid_sequence = []

        pan_params = params.get("pan", {})
        max_distance = pan_params.get("max_distance", 0.1)

        zoom_params = params.get("zoom", {})
        min_scale = zoom_params.get("min_scale", 0.98)
        max_scale = zoom_params.get("max_scale", 1.02)

        pan_angle = rng.uniform(0, 2 * math.pi)

        pan_distance = rng.uniform(0.01, max_distance)
        pan_offset_x = math.cos(pan_angle) * pan_distance
        pan_offset_y = math.sin(pan_angle) * pan_distance

        zoom_type = rng.choice(["in", "out"])

        if zoom_type == "in":
            start_scale = 1.0
            end_scale = max_scale
        else:  # zoom_out
            start_scale = 1.0
            end_scale = min_scale
        grid_sequence.append(base_grid.clone())

        for i in range(1, num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()

            if zoom_type == "in":
                scale = start_scale - progress * (start_scale - end_scale)
            else:  # zoom_out
                scale = start_scale + progress * (end_scale - start_scale)

            grid = grid / scale

            grid[..., 0] += progress * pan_offset_x
            grid[..., 1] += progress * pan_offset_y

            grid_sequence.append(grid)

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_composite_pan_zoom_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        grid_sequence = []

        pan_direction = params.get("pan_direction", "random")
        if pan_direction == "random":
            pan_direction = rng.choice(["left", "right", "up", "down", "random"])

        pan_distance = params.get("pan_distance", 0.5)

        zoom_type = params.get("zoom_type", "random")
        if zoom_type == "random":
            zoom_type = rng.choice(["in", "out", "random"])

        min_scale = params.get("min_scale", 1.0)
        max_scale = params.get("max_scale", 1.5)

        if zoom_type == "random":
            zoom_type = rng.choice(["in", "out"])

        if zoom_type == "in":
            start_scale = 1.0
            end_scale = max_scale
        else:
            start_scale = 1.0
            end_scale = min_scale

        if pan_direction == "random":
            angle = rng.uniform(0, 2 * math.pi)
            pan_offset = torch.tensor([
                math.cos(angle) * pan_distance,
                math.sin(angle) * pan_distance
            ])
        elif pan_direction == "left":
            pan_offset = torch.tensor([-pan_distance, 0.0])
        elif pan_direction == "right":
            pan_offset = torch.tensor([pan_distance, 0.0])
        elif pan_direction == "up":
            pan_offset = torch.tensor([0.0, -pan_distance])
        else:
            pan_offset = torch.tensor([0.0, pan_distance])

        grid_sequence.append(base_grid.clone())

        for i in range(1, num_frames):
            progress = i / (num_frames - 1)
            grid = base_grid.clone()

            if zoom_type == "in":
                scale = start_scale - progress * (start_scale - end_scale)
            else:  # zoom_out
                scale = start_scale + progress * (end_scale - start_scale)

            grid = grid / scale

            grid[..., 0] += progress * pan_offset[0]
            grid[..., 1] += progress * pan_offset[1]

            grid_sequence.append(grid)

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_light_pan_random(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        max_distance = params.get("max_distance", 0.05)
        min_segments = params.get("min_segments", 1)
        max_segments = params.get("max_segments", 2)

        H, W, _ = base_grid.shape
        grid_sequence = []

        num_segments = rng.randint(min_segments, max_segments)

        segment_angles = []
        segment_distances = []
        segment_frames = []

        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)

        for i in range(num_segments):
            angle = rng.uniform(0, 2 * math.pi)
            distance = rng.uniform(0.01, max_distance)  # small distance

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
                progress = frame_idx / frames_in_segment
                grid = current_grid.clone()

                grid[..., 0] += progress * x_offset
                grid[..., 1] += progress * y_offset

                grid_sequence.append(grid)

            current_grid = grid_sequence[-1].clone()

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_light_rotation_random(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_angle = params.get("min_angle", -1)
        max_angle = params.get("max_angle", 1)
        min_segments = params.get("min_segments", 1)
        max_segments = params.get("max_segments", 2)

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
                progress = frame_idx / frames_in_segment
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

    def _generate_light_zoom_random(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_scale = params.get("min_scale", 0.98)
        max_scale = params.get("max_scale", 1.02)
        min_segments = params.get("min_segments", 1)
        max_segments = params.get("max_segments", 2)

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
                target_scale = rng.uniform(min_scale, 0.99)
            else:
                target_scale = rng.uniform(1.01, max_scale)

            segment_types.append(zoom_type)
            segment_scales.append((current_scale, target_scale))
            segment_frames.append(frames_per_segment[i])

            current_scale = target_scale

        for seg_idx in range(num_segments):
            zoom_type = segment_types[seg_idx]
            start_scale, target_scale = segment_scales[seg_idx]
            frames_in_segment = segment_frames[seg_idx]

            for frame_idx in range(frames_in_segment):
                progress = frame_idx / frames_in_segment

                if zoom_type == "in":
                    scale = start_scale - progress * (start_scale - target_scale)
                else:
                    scale = start_scale + progress * (target_scale - start_scale)

                grid = base_grid.clone()
                grid = grid / scale
                grid_sequence.append(grid)

        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _generate_elastic_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        H, W, _ = base_grid.shape
        alpha = params.get("alpha", 50) / max(H, W)
        sigma = params.get("sigma", 5)
        grid_sequence = []

        random_state = np.random.RandomState(rng.randint(0, 2**32 - 1))

        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0
            dx = torch.tensor(random_state.rand(H, W) * 2 - 1)
            dy = torch.tensor(random_state.rand(H, W) * 2 - 1)

            dx = torch.tensor(cv2.GaussianBlur(dx.numpy(), (0, 0), sigma))
            dy = torch.tensor(cv2.GaussianBlur(dy.numpy(), (0, 0), sigma))

            displacement = torch.stack([dx, dy], dim=-1) * alpha * progress

            grid = base_grid.clone() + displacement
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
            progress = i / (num_frames - 1) if num_frames > 1 else 0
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

        return torch.stack(grid_sequence)

    def _generate_zoom_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        if motion_type == "zoom_random":
            return self._generate_random_zoom_grid(base_grid, params, num_frames, rng)

        min_scale = params.get("min_scale", 1.0)
        max_scale = params.get("max_scale", 1.5)

        if motion_type == "zoom_in":
            start_scale = 1.0
            end_scale = max_scale
        else:  # zoom_out
            start_scale = 1.0
            end_scale = min_scale
        grid_sequence = []

        if num_frames == 1:
            return base_grid.unsqueeze(0)

        grid_sequence.append(base_grid.clone())

        for i in range(1, num_frames):
            progress = i / (num_frames - 1)

            if motion_type == "zoom_in":
                scale = start_scale - progress * (start_scale - end_scale)
            else:
                scale = start_scale + progress * (end_scale - start_scale)

            grid = base_grid.clone()
            grid = grid / scale
            grid_sequence.append(grid)

        return torch.stack(grid_sequence)

    def _generate_random_zoom_grid(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        min_scale = params.get("min_scale", 0.4)
        max_scale = params.get("max_scale", 1.6)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 4)

        H, W, _ = base_grid.shape
        grid_sequence = []

        if num_frames == 1:
            return base_grid.unsqueeze(0)

        num_segments = rng.randint(min_segments, max_segments)

        segment_types = []
        segment_scales = []
        segment_frames = []

        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)

        current_scale = 1.0
        for i in range(num_segments):
            zoom_type = rng.choice(["in", "out"])

            if zoom_type == "in":
                target_scale = rng.uniform(1.1, max_scale)
            else:
                target_scale = rng.uniform(min_scale, 0.95)

            segment_types.append(zoom_type)
            segment_scales.append((current_scale, target_scale))
            segment_frames.append(frames_per_segment[i])

            current_scale = target_scale

        grid_sequence.append(base_grid.clone())
        for seg_idx in range(num_segments):
            zoom_type = segment_types[seg_idx]
            start_scale, target_scale = segment_scales[seg_idx]
            frames_in_segment = segment_frames[seg_idx]

            for frame_idx in range(frames_in_segment):
                progress = (frame_idx + 1) / frames_in_segment

                if zoom_type == "in":
                    scale = start_scale - progress * (start_scale - target_scale)
                else:
                    scale = start_scale + progress * (target_scale - start_scale)

                grid = base_grid.clone()
                grid = grid / scale
                grid_sequence.append(grid)

        return torch.stack(grid_sequence)

    def _generate_rotation_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        max_angle = params.get("max_angle", 30)
        grid_sequence = []

        for i in range(num_frames):
            progress = i / (num_frames - 1) if num_frames > 1 else 0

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

        return torch.stack(grid_sequence)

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
