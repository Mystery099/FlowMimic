"""Gaussian-influence stretch grid builders shared by a few reference generators.

``WarpFieldGenerator_id_insert_local``, ``WarpFieldGenerator_stylization`` and
``WarpFieldGenerator_id_replace_head`` use an accumulating global-stretch grid
(``(1 + progress * (stretch - 1))`` with ``frame_idx / max(1, frames_in_segment -
1)``) and a gaussian-influence local stretch (centres sampled in ``[-1, 1]^2``),
which differ from the base class's endpoint-interpolated global stretch and
clamped linear local stretch.
"""

from typing import Dict
import math
import random

import torch


class _GaussianStretchMixin:
    """Accumulating global stretch and gaussian local stretch grids."""

    def _generate_stretch_grid(self, base_grid: torch.Tensor, motion_type: str, params: Dict, num_frames: int, rng: random.Random) -> torch.Tensor:
        if motion_type == "stretch_global":
            return self._generate_global_stretch_grid(base_grid, params, num_frames, rng)
        else:  # stretch_local
            return self._generate_local_stretch_grid(base_grid, params, num_frames, rng)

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
