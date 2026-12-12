"""First-frame-propagation motion generator."""

import random
from typing import Dict

import torch
import torch.nn.functional as F

from .ref_sin import WarpFieldGenerator_ref_sin


class WarpFieldGenerator_first_frame_propagation(WarpFieldGenerator_ref_sin):
    """Warp editing pairs for edited-first-frame propagation.

    Extends ``WarpFieldGenerator_ref_sin`` with a larger initial zoom margin for
    multi-frame clips. Returns warped clips through the inherited interface; the
    dataset, not this generator, copies the target clip's first frame into the
    edited-reference slot.
    """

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

        if self.pre_zoom:
            base_grid = base_grid / 1.9

        if motion_type.startswith("pan") and "stretch" in motion_type:
            grid_sequence = self._generate_pan_stretch_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        elif motion_type.startswith("zoom") and "stretch" in motion_type:
            grid_sequence = self._generate_zoom_stretch_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        elif "rotation" in motion_type and "stretch" in motion_type:
            grid_sequence = self._generate_rotation_stretch_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        elif motion_type.startswith("pan"):
            grid_sequence = self._generate_pan_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        elif motion_type.startswith("zoom"):
            grid_sequence = self._generate_zoom_grid(
                base_grid, motion_type, params, num_frames, rng
            )
        elif motion_type == "random_rotation":
            grid_sequence = self._generate_rotation_grid_random(
                base_grid, params, num_frames, rng
            )
        elif motion_type == "elastic_motion":
            grid_sequence = self._generate_elastic_grid(base_grid, params, num_frames, rng)
        elif motion_type.startswith("flip"):
            grid_sequence = self._generate_flip_grid(
                base_grid, motion_type, num_frames, rng
            )
        elif motion_type == "stretch_global":
            grid_sequence = self._generate_stretch_global_grid(
                base_grid, params, num_frames, rng
            )
        elif motion_type == "stretch_local":
            grid_sequence = self._generate_stretch_local_grid(
                base_grid, params, num_frames, rng
            )
        else:
            grid_sequence = self._generate_rotation_grid(
                base_grid, motion_type, params, num_frames, rng
            )

        grid_sequence = grid_sequence.detach()
        input_image = image.squeeze(1).unsqueeze(0)
        frames = []
        padding_mode = "border" if motion_type.endswith("_reveal") else "reflection"
        for index in range(num_frames):
            grid = grid_sequence[index].unsqueeze(0).detach()
            grid = grid.to(device=input_image.device, dtype=input_image.dtype)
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

    def _generate_rotation_stretch_grid(
        self,
        base_grid: torch.Tensor,
        motion_type: str,
        params: Dict,
        num_frames: int,
        rng: random.Random,
    ) -> torch.Tensor:
        grid_sequence = []
        rotation_type = "_".join(motion_type.split("_")[:2])
        stretch_type = "global" if "global" in motion_type else "local"
        min_angle = params.get("min_angle", -45)
        max_angle = params.get("max_angle", 45)

        if stretch_type == "global":
            stretch_grid = self._generate_stretch_global_grid(
                base_grid, params, num_frames, rng
            )
        else:
            stretch_grid = self._generate_stretch_local_grid(
                base_grid, params, num_frames, rng
            )

        for index in range(num_frames):
            progress = index / (num_frames - 1) if num_frames > 1 else 0
            grid = stretch_grid[index].clone()
            if rotation_type == "clockwise_rotation":
                angle = -progress * max_angle
            elif rotation_type == "anticlockwise_rotation":
                angle = progress * max_angle
            else:
                angle = rng.uniform(min_angle, max_angle) * progress
            angle_rad = torch.deg2rad(torch.tensor(angle))
            cos_a = torch.cos(angle_rad)
            sin_a = torch.sin(angle_rad)
            rotation_matrix = torch.tensor([[cos_a, -sin_a], [sin_a, cos_a]])
            grid = torch.einsum("ij, hwj -> hwi", rotation_matrix, grid)
            grid_sequence.append(grid)
        return torch.stack(grid_sequence)
