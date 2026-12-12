"""FlowMimic ref_sin data paradigm: online video-pair construction from image pairs.

``WarpFieldGenerator_ref_sin`` builds training video pairs online from static image
pairs: it samples a motion type (pan / pan-reveal / zoom / rotation / global &
local stretch / elastic, optionally composed with a stretch), constructs a
per-frame sampling grid by sampling the trajectory in normalised [-1, 1]
coordinates, and progressively inverse-samples the image with
``torch.nn.functional.grid_sample`` to produce the video.
"""

from typing import Tuple
import random

import torch
import torch.nn.functional as F
from ._base_generator import WarpFieldGeneratorBase
from .motion_catalog import STANDARD_MOTION_PARAMS

# 3.2 · Pixel-pair Temporal Warped Flow Field (standard motion families: pan / zoom / rotation / stretch / elastic / composite) · related: src/data_paradigm/datasets/ref_sin.py
class WarpFieldGenerator_ref_sin(WarpFieldGeneratorBase):
    """Warp single-reference image pairs with a shared motion trajectory.

    Implements the standard pan, zoom, rotation, stretch, elastic, and composite
    grid families. Uses ``grid_sample`` to turn ``[C, 1, H, W]`` images into ``[C,
    T, H, W]`` clips. The inherited sampler shares motion and seed across
    multi-frame items; single-frame references instead receive zoom/crop
    augmentation.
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

    # Paper: 3.2.motion-strength
    """Default per-motion strength parameters (distance/scale/rotation) that set the
    magnitude of each synthesized camera motion.
    """
    _DEFAULT_MOTION_PARAMS = STANDARD_MOTION_PARAMS

    def generate_video_pair(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        motion_type: str = "pan_left",
        seed: int = 42,
        num_frames: int = 49,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply one explicit trajectory to a source-target image pair.

        Inputs are floating [3, 1, H, W] tensors in [-1, 1], with matching shape,
        device and dtype. Outputs are [3, F, H, W] in source-target order.
        This export entry point uses the same motion-grid builders and sampler
        as training, without random motion selection or single-frame cropping.

        Each image receives the same Python seed and a restored CPU torch RNG
        state, so stochastic fields such as elastic motion stay aligned too.
        The caller's CPU torch RNG state is restored on exit. Reproducibility
        refers to the same software/device environment, not across all backends.
        """
        if source.ndim != 4 or source.shape[:2] != (3, 1):
            raise ValueError("source must have shape [3, 1, H, W]")
        if source.shape != target.shape:
            raise ValueError("source and target must have the same shape")
        if min(source.shape[-2:]) < 2:
            raise ValueError("image height and width must be at least 2")
        if source.device != target.device or source.dtype != target.dtype:
            raise ValueError("source and target must share device and dtype")
        if not source.is_floating_point():
            raise ValueError("image tensors must be floating point in [-1, 1]")
        if num_frames < 1:
            raise ValueError("num_frames must be positive")
        if not 0 <= seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        if motion_type not in self.motion_params:
            raise ValueError(f"Unknown motion type: {motion_type}")

        videos = []
        for image in (source, target):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                videos.append(self._generate_single_video(
                    image, motion_type, self.motion_params[motion_type],
                    num_frames, seed,
                ))
        return videos[0], videos[1]

    def _generate_single_video(self, image: torch.Tensor, motion_type: str, params, num_frames: int, seed: int) -> torch.Tensor:
        """Render a video by bilinear inverse sampling (paper §3.2).

        Equation: warp.sample

        Implemented formula:
            V[:, t] = grid_sample(I, G_t, mode="bilinear", align_corners=True)

        where I is input_image [1,C,H,W]; G_t is grid_sequence[t] [H,W,2] with (x,y)
        coordinates; V is [C,F,H,W].

        Paper / implementation: Ordinary modes use reflection padding; only names
        ending in _reveal use border padding. This is narrower than the paper
        paragraph that describes border padding for pan motions generally.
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
            zoom_factor = 1.3  # zoom-in factor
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
            # Match both device and dtype, including CPU/CUDA pairs with equal dtype.
            grid = grid.to(device=input_image.device, dtype=input_image.dtype)
            
            # Paper: 3.2.warp-sampling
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
