"""Light image-to-video warping used by the stylized T2I-to-T2V path."""

import math
import random
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F


class WarpFieldGenerator_lim:
    """Create still or lightly warped clips for the stylized generation path.

    Consumes ``[C, 1, H, W]`` images and currently requires every requested frame
    count to exceed one. The default ``still`` mode repeats each image; configured
    pan/zoom modes use a shared sequence seed. Returns clips and one motion label.
    Motion parameters are initialized inside ``generate_motion_videos``; the
    constructor argument does not override them.
    """

    def __init__(
        self,
        motion_types: Optional[List[str]] = None,
        motion_params: Optional[Dict[str, Dict]] = None,
        random_seed: Optional[int] = None,
        force_float32_on_cpu: bool = True,
    ):
        self.force_float32_on_cpu = force_float32_on_cpu
        self.motion_types = ["still"] if motion_types is None else motion_types
        self._rng = random.Random(random_seed)

    def generate_motion_videos(
        self, images: List[torch.Tensor], num_frames_lst: List[int]
    ) -> Tuple[List[torch.Tensor], str]:
        self.motion_params = {
            "still": {},
            "pan_left": {"distance": 0.15},
            "pan_right": {"distance": 0.15},
            "pan_up": {"distance": 0.15},
            "pan_down": {"distance": 0.15},
            "pan_random": {"max_distance": 0.15, "min_segments": 2, "max_segments": 6},
            "zoom_in": {"min_scale": 1.0, "max_scale": 1.3},
            "zoom_out": {"min_scale": 1.0, "max_scale": 1.3},
            "zoom_random": {
                "min_scale": 1.0,
                "max_scale": 1.3,
                "min_segments": 2,
                "max_segments": 6,
            },
        }
        if len(images) != len(num_frames_lst):
            raise ValueError("images and num_frames_lst must have the same length")
        if any(frames < 1 for frames in num_frames_lst):
            raise ValueError("num_frames_lst values must be positive")
        motion_weights = [1.0 for _ in self.motion_types]
        motion_type = self._rng.choices(self.motion_types, weights=motion_weights, k=1)[0]
        params = self.motion_params.get(motion_type, {})
        sequence_seed = self._rng.randint(0, 2**32 - 1)

        videos = []
        for index, image in enumerate(images):
            if num_frames_lst[index] > 1:
                if motion_type == "still":
                    video = self._generate_still_video(image, num_frames_lst[index])
                else:
                    video = self._generate_single_video(
                        image,
                        motion_type,
                        params,
                        num_frames_lst[index],
                        sequence_seed,
                    )
            else:
                video = image.clone()
            videos.append(video)
        return videos, motion_type

    def _generate_still_video(self, image: torch.Tensor, num_frames: int) -> torch.Tensor:
        return image.expand(-1, num_frames, -1, -1).clone()

    def _generate_single_video(
        self,
        image: torch.Tensor,
        motion_type: str,
        params,
        num_frames: int,
        seed: int,
    ) -> torch.Tensor:
        dtype = image.dtype
        if self.force_float32_on_cpu and dtype == torch.bfloat16:
            image = image.float()
            convert_back = True
        else:
            convert_back = False
        _, _, height, width = image.shape
        rng = random.Random(seed)

        y_coords = torch.linspace(-1, 1, height)
        x_coords = torch.linspace(-1, 1, width)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing="ij")
        base_grid = torch.stack((grid_x, grid_y), dim=-1)
        if num_frames > 1 and motion_type.startswith("pan"):
            base_grid = base_grid / 3.0

        if motion_type.startswith("pan"):
            grid_sequence = self._generate_pan_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        elif motion_type.startswith("zoom"):
            grid_sequence = self._generate_zoom_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        grid_sequence = grid_sequence.detach()

        input_image = image.squeeze(1).unsqueeze(0)
        frames = []
        padding_mode = "border" if motion_type.endswith("_reveal") else "reflection"
        for index in range(num_frames):
            grid = grid_sequence[index].unsqueeze(0).detach()
            if grid.dtype != input_image.dtype:
                grid = grid.to(input_image.dtype)
            frame = F.grid_sample(
                input_image,
                grid,
                mode="bilinear",
                padding_mode=padding_mode,
                align_corners=True,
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

    def _generate_pan_grid(
        self,
        base_grid: torch.Tensor,
        motion_type: str,
        params: Dict,
        num_frames: int,
        rng: random.Random,
    ) -> torch.Tensor:
        if motion_type == "pan_random":
            return self._generate_random_pan_grid(base_grid, params, num_frames, rng)
        distance = params.get("distance", 0.5)
        grid_sequence = []
        for index in range(num_frames):
            progress = index / (num_frames - 1) if num_frames > 1 else 0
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
        return torch.stack(grid_sequence)

    def _generate_random_pan_grid(
        self,
        base_grid: torch.Tensor,
        params: Dict,
        num_frames: int,
        rng: random.Random,
    ) -> torch.Tensor:
        max_distance = params.get("max_distance", 0.8)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 5)
        grid_sequence = []
        num_segments = rng.randint(min_segments, max_segments)
        segment_angles = []
        segment_distances = []
        segment_frames = []
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)

        for _ in range(num_segments):
            segment_angles.append(rng.uniform(0, 2 * math.pi))
            segment_distances.append(rng.uniform(0.1, max_distance))
            segment_frames.append(frames_per_segment[_])

        current_grid = base_grid.clone()
        for segment_index in range(num_segments):
            angle = segment_angles[segment_index]
            distance = segment_distances[segment_index]
            frames_in_segment = segment_frames[segment_index]
            x_offset = math.cos(angle) * distance
            y_offset = math.sin(angle) * distance
            for frame_index in range(frames_in_segment):
                progress = frame_index / (frames_in_segment - 1) if frames_in_segment > 1 else 0
                grid = current_grid.clone()
                grid[..., 0] += progress * x_offset
                grid[..., 1] += progress * y_offset
                grid_sequence.append(grid)
            current_grid = grid_sequence[-1].clone()
        return torch.stack(grid_sequence)

    def _generate_zoom_grid(
        self,
        base_grid: torch.Tensor,
        motion_type: str,
        params: Dict,
        num_frames: int,
        rng: random.Random,
    ) -> torch.Tensor:
        if motion_type == "zoom_random":
            return self._generate_random_zoom_grid(base_grid, params, num_frames, rng)
        min_scale = params.get("min_scale", 0.5)
        max_scale = params.get("max_scale", 1.0)
        grid_sequence = []
        for index in range(num_frames):
            progress = index / (num_frames - 1) if num_frames > 1 else 0
            if motion_type == "zoom_in":
                scale = min_scale + progress * (max_scale - min_scale)
            else:
                scale = max_scale - progress * (max_scale - min_scale)
            grid_sequence.append(base_grid.clone() / scale)
        return torch.stack(grid_sequence)

    def _generate_random_zoom_grid(
        self,
        base_grid: torch.Tensor,
        params: Dict,
        num_frames: int,
        rng: random.Random,
    ) -> torch.Tensor:
        min_scale = params.get("min_scale", 0.4)
        max_scale = params.get("max_scale", 1.6)
        min_segments = params.get("min_segments", 2)
        max_segments = params.get("max_segments", 4)
        grid_sequence = []
        num_segments = rng.randint(min_segments, max_segments)
        segment_types = []
        segment_scales = []
        segment_frames = []
        frames_per_segment = self._distribute_frames(num_frames, num_segments, rng)

        current_scale = 1.0
        for _ in range(num_segments):
            zoom_type = rng.choice(["in", "out"])
            if zoom_type == "in":
                target_scale = rng.uniform(1.01, max_scale)
            else:
                target_scale = rng.uniform(min_scale, 0.99)
            segment_types.append(zoom_type)
            segment_scales.append((current_scale, target_scale))
            segment_frames.append(frames_per_segment[_])
            current_scale = target_scale

        for segment_index in range(num_segments):
            zoom_type = segment_types[segment_index]
            start_scale, target_scale = segment_scales[segment_index]
            frames_in_segment = segment_frames[segment_index]
            for frame_index in range(frames_in_segment):
                progress = frame_index / (frames_in_segment - 1) if frames_in_segment > 1 else 0
                if zoom_type == "in":
                    scale = start_scale - progress * (start_scale - target_scale)
                else:
                    scale = start_scale + progress * (target_scale - start_scale)
                grid_sequence.append(base_grid.clone() / scale)
        return torch.stack(grid_sequence)

    def _distribute_frames(
        self, total_frames: int, num_segments: int, rng: random.Random
    ) -> List[int]:
        base_frames = total_frames // num_segments
        remainder = total_frames % num_segments
        frames_per_segment = [base_frames] * num_segments
        for index in range(remainder):
            frames_per_segment[index] += 1
        rng.shuffle(frames_per_segment)
        return frames_per_segment
