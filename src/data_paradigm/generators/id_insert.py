"""FlowMimic motion / flow-field generator ``WarpFieldGenerator_id_insert``.

Online training-video-pair generator: given an image pair it samples a motion
type (pan / pan-reveal / zoom / rotation / global & local stretch / elastic,
composed where applicable), builds a per-frame sampling grid and
inverse-samples the image with ``grid_sample`` to synthesise the paired video.
"""

from typing import List, Optional, Dict, Tuple
import random

import numpy as np
import torch
import torch.nn.functional as F
import cv2
from ._base_generator import WarpFieldGeneratorBase

# 3.2 · Pixel-pair Temporal Warped Flow Field (insertion paradigm) · related: src/data_paradigm/datasets/id_insert.py
class WarpFieldGenerator_id_insert(WarpFieldGeneratorBase):
    """Provide the motion configuration used by insertion datasets.

    Specializes the shared motion families and image-to-grid rendering for insertion
    pairs. Accepts ``[C, 1, H, W]`` images and per-item frame counts; returns warped
    clips and the sampled motion label. Auxiliary references requesting one frame
    follow the inherited augmentation branch.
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
                "clockwise_rotation_stretch_local", "anticlockwise_rotation_stretch_local", "random_rotation_stretch_local",
                # "diff_stretch_local",
                # "diff_elastic_motion",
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
                },
                "diff_stretch_local": {  
                    "min_strength": 0.1,
                    "max_strength": 0.3,
                    "min_radius": 0.1,
                    "max_radius": 0.3,
                    "min_points": 1,
                    "max_points": 3
                },
                "diff_elastic_motion": {
                    "alpha": 50,
                    "sigma": 5
                }
            }

    def generate_motion_videos(self, images: List[torch.Tensor], num_frames_lst: List[int]) -> Tuple[List[torch.Tensor], str]:

        is_special_case = (
            len(images) == 3 and 
            num_frames_lst[0] > 1 and 
            num_frames_lst[2] > 1
        )

        motion_weights = []
        for motion in self.motion_types:
            if motion in ["diff_stretch_local", "diff_elastic_motion"]:
                motion_weights.append(15.0 if is_special_case else 0.0)
            elif any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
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
        if motion_type == "diff_stretch_local" and is_special_case:
            return self._generate_diff_stretch_local(images, num_frames_lst, params, sequence_seed)
        elif motion_type == "diff_elastic_motion" and is_special_case:
            return self._generate_diff_elastic_motion(images, num_frames_lst, params, sequence_seed)
        
        videos = []
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1:
                video = self._generate_single_video(img, motion_type, params, num_frames_lst[idx], sequence_seed)
            else:
                single_frame_motion_types = [
                    "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                    # "zoom_out", "zoom_in", "zoom_random",
                    "zoom_out",  # zoom_out's falling scale keeps the final frame at min_scale, the reference-augmentation target
                    "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                    "flip_horizontal",
                ]
                single_motion_type = random.choice(single_frame_motion_types)
                if single_motion_type == "zoom_out":
                    rand_num = random.random()
                    if rand_num < 0.45:
                        single_params = {"min_scale": 1.3, "max_scale": 1.9}
                    elif rand_num < 0.9:
                        single_params = {"min_scale": 0.8, "max_scale": 0.95}
                    else:
                        single_params = {"min_scale": 1.0, "max_scale": 1.0}
                else:
                    single_params = self.motion_params.get(single_motion_type, {})
                
                if single_motion_type.startswith("flip"):
                    temp_video = self._generate_single_video(img, single_motion_type, single_params, 2, sequence_seed)
                else:
                    temp_video = self._generate_single_video(img, single_motion_type, single_params, 25, sequence_seed)
                video = temp_video[:, -1:, :, :]  
                video = self._random_crop(video).clone()
            videos.append(video)
        
        return videos, motion_type

    # Paper: C.11.region-selective-stretch-local (appendix para "Region-selective Stretch-local Motion")
    # Code name: diff_stretch_local. The source video applies the stretch-local
    # displacement only at centres C_out (only_outside=True), the target video
    # applies them at C_in ∪ C_out (only_outside=False); T denotes the successive
    # application of the per-centre displacement fields D_j of
    # _generate_stretch_local_grid_diff.
    def _generate_diff_stretch_local(self, images: List[torch.Tensor], num_frames_lst: List[int], params: Dict, seed: int) -> Tuple[List[torch.Tensor], str]:
        """Build source/target videos with region-selective stretch-local motion.

        Equation: motion.region-stretch

        Implemented formula:
            G_t^src = T(G_base, C_out, t)
            G_t^tar = T(G_base, C_in ∪ C_out, t)

        where C_in and C_out are the inside (inserted-character region) and outside
        centre sets, and T applies each per-centre stretch-local displacement field
        D_j successively.
        """
        img1 = images[0]
        img3 = images[2]
        
        def to_numpy(img_tensor):
            img_float = img_tensor.squeeze(1).permute(1, 2, 0).float().cpu()
            return img_float.numpy()
        
        img1_clone = (img1.float().clip(-1, 1) * 0.5 + 0.5) * 255
        img3_clone = (img3.float().clip(-1, 1) * 0.5 + 0.5) * 255
        img1_np = to_numpy(img1_clone)  # [H, W, C]
        img3_np = to_numpy(img3_clone)  # [H, W, C]
        
        diff_mask = self._find_object_difference(img1_np, img3_np)
        
        if diff_mask is None:
            return self._generate_default_videos(images, num_frames_lst, seed)
        
        y_indices, x_indices = np.where(diff_mask > 0)
        center_y = int(np.mean(y_indices))
        center_x = int(np.mean(x_indices))
        
        H, W = diff_mask.shape
        radius = max(10, int(min(H, W) * 0.2))
        
        norm_center_x = center_x / W * 2 - 1
        norm_center_y = center_y / H * 2 - 1
        norm_radius = radius / min(H, W)
        
        video1 = self._generate_stretch_local_video(
            img1, 
            num_frames_lst[0], 
            diff_mask, 
            {**self.motion_params.get("stretch_local", {})}, 
            seed,
            only_outside=True  
        )
        
        video3 = self._generate_stretch_local_video(
            img3, 
            num_frames_lst[2], 
            diff_mask, 
            {**self.motion_params.get("stretch_local", {})}, 
            seed,
            only_outside=False  
        )
        
        video2 = self._generate_single_frame_video(images[1], seed)
        
        return [video1, video2, video3], "diff_stretch_local"

    # Paper: C.11.region-selective-elastic (appendix, the elastic variant of the
    # region-selective motion; code name: diff_elastic_motion). The source video is
    # static; the target video applies masked random elastic displacements within
    # the shrunk difference region.
    def _generate_diff_elastic_motion(self, images: List[torch.Tensor], num_frames_lst: List[int], params: Dict, seed: int) -> Tuple[List[torch.Tensor], str]:
        """Build static source and masked elastic target videos.

        Equation: motion.region-elastic

        Implemented formula:
            displacement = GaussianBlur(rand(-1, 1), sigma) * alpha/max(H, W) * progress * mask
            G_t = G_base + displacement

        where mask is the shrunk difference region (shrink_ratio 0.6), and alpha
        and sigma come from the elastic_motion parameters.
        """
        img1 = images[0]
        img3 = images[2]
        
        def to_numpy(img_tensor):
            img_float = img_tensor.squeeze(1).permute(1, 2, 0).float().cpu()
            return img_float.numpy()
        
        img1_clone = (img1.float().clip(-1, 1) * 0.5 + 0.5) * 255
        img3_clone = (img3.float().clip(-1, 1) * 0.5 + 0.5) * 255
        img1_np = to_numpy(img1_clone)
        img3_np = to_numpy(img3_clone)
        
        diff_mask = self._find_object_difference(img1_np, img3_np)
        if diff_mask is None:
            return self._generate_default_videos(images, num_frames_lst, seed)
        diff_mask = self._shrink_mask(diff_mask, shrink_ratio=0.6)
        
        video1 = img1.repeat(1, num_frames_lst[0], 1, 1)
        video3 = self._generate_elastic_motion_video(
            img3, 
            num_frames_lst[2], 
            diff_mask, 
            {**self.motion_params.get("elastic_motion", {}), **params}, 
            seed,
            only_outside=False 
        )
        video2 = self._generate_single_frame_video(images[1], seed)
        
        return [video1, video2, video3], "diff_elastic_motion"

    def _generate_elastic_motion_video(self, image: torch.Tensor, num_frames: int, diff_mask: np.ndarray, params: Dict, seed: int, only_outside: bool = False) -> torch.Tensor:
        dtype = image.dtype
        device = image.device
        
        if dtype != torch.float32:
            image = image.float()
            convert_back = True
        else:
            convert_back = False
        
        C, _, H, W = image.shape

        if diff_mask.shape[0] != H or diff_mask.shape[1] != W:
            diff_mask = cv2.resize(diff_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            _, diff_mask = cv2.threshold(diff_mask, 128, 255, cv2.THRESH_BINARY)

        rng = random.Random(seed)
        
        y_coords = torch.linspace(-1, 1, H, device=device, dtype=torch.float32)
        x_coords = torch.linspace(-1, 1, W, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1)  # [H, W, 2]
        
        mask_tensor = torch.from_numpy(diff_mask).to(device=device, dtype=torch.float32) / 255.0  # [H, W]
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        
        grid_sequence = self._generate_elastic_motion_grid_diff(
            base_grid=base_grid,
            params=params,
            num_frames=num_frames,
            rng=rng,
            mask=mask_tensor,
            only_outside=only_outside
        )
        
        grid_sequence = grid_sequence.detach().to(device=device, dtype=torch.float32)
        
        input_image = image.squeeze(1).unsqueeze(0)  # [1, C, H, W]
        
        frames = []
        for i in range(num_frames):
            grid = grid_sequence[i].unsqueeze(0)  # [1, H, W, 2]
            
            transformed_frame = F.grid_sample(
                input_image,  # [1, C, H, W]
                grid,  # [1, H, W, 2]
                mode='bilinear',
                padding_mode='reflection',
                align_corners=True
            )  # [1, C, H, W]
            
            frames.append(transformed_frame.squeeze(0))  # [C, H, W]
        
        video = torch.stack(frames, dim=1)  # [C, T, H, W]
        
        if convert_back:
            video = video.to(dtype)
        
        return video

    def _generate_elastic_motion_grid_diff(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random, mask: Optional[torch.Tensor] = None, only_outside: bool = False) -> torch.Tensor:
        H, W, _ = base_grid.shape
        device = base_grid.device
        grid_sequence = []
        
        alpha = params.get("alpha", 50) / max(H, W)  
        sigma = params.get("sigma", 5)              

        if mask is not None:
            mask_weight = mask.squeeze().clone()  # [H, W]
        else:
            mask_weight = None
        random_state = np.random.RandomState(rng.randint(0, 2**32 - 1))
        
        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
            grid = base_grid.clone()
    
            dx_np = random_state.rand(H, W).astype(np.float32) * 2 - 1
            dy_np = random_state.rand(H, W).astype(np.float32) * 2 - 1
            dx_blur = cv2.GaussianBlur(dx_np, (0, 0), sigma)
            dy_blur = cv2.GaussianBlur(dy_np, (0, 0), sigma)
            dx = torch.from_numpy(dx_blur).to(device=device, dtype=torch.float32)
            dy = torch.from_numpy(dy_blur).to(device=device, dtype=torch.float32)
            displacement = torch.stack([dx, dy], dim=-1) * alpha * progress
            if mask_weight is not None:
                displacement = displacement * mask_weight.unsqueeze(-1)

            grid = grid + displacement
            grid_sequence.append(grid)
        return torch.stack(grid_sequence)  # [T, H, W, 2]

    def _shrink_mask(self, mask: np.ndarray, shrink_ratio: float = 0.8) -> np.ndarray:
        if shrink_ratio >= 1.0:
            return mask
        
        mask_area = np.sum(mask > 0)
        if mask_area == 0:
            return mask
        target_area = int(mask_area * shrink_ratio)
        
        current_mask = mask.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        max_iterations = 100  
        for i in range(max_iterations):
            eroded = cv2.erode(current_mask, kernel, iterations=1)
            current_area = np.sum(eroded > 0)
            if current_area <= target_area or current_area == 0:
                break
            current_mask = eroded
        
        return current_mask

    def _find_object_difference(self, img1: np.ndarray, img3: np.ndarray, threshold: float = 0.1) -> Optional[np.ndarray]:
        if img1.shape != img3.shape:
            img3 = cv2.resize(img3, (img1.shape[1], img1.shape[0]))
        
        gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
        gray3 = cv2.cvtColor(img3, cv2.COLOR_RGB2GRAY)
        
        if gray1.shape != gray3.shape:
            gray3 = cv2.resize(gray3, (gray1.shape[1], gray1.shape[0]))
        
        diff = cv2.absdiff(gray1, gray3)
        diff_uint8 = diff.astype(np.uint8)
        
        _, thresh = cv2.threshold(diff_uint8, int(255 * threshold), 255, cv2.THRESH_BINARY)
        
        kernel = np.ones((5, 5), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
        
        max_contour = max(contours, key=cv2.contourArea)
        
        mask = np.zeros_like(thresh)
        cv2.drawContours(mask, [max_contour], -1, 255, -1)
        
        return mask

    def _generate_stretch_local_video(self, image: torch.Tensor, num_frames: int, diff_mask: np.ndarray, params: Dict, seed: int, only_outside: bool = False) -> torch.Tensor:
        dtype = image.dtype
        device = image.device
        
        if dtype == torch.bfloat16:
            image = image.float()
            convert_back = True
        else:
            convert_back = False
        
        C, _, H, W = image.shape

        if diff_mask.shape[0] != H or diff_mask.shape[1] != W:
            diff_mask = cv2.resize(diff_mask, (W, H), interpolation=cv2.INTER_NEAREST)
            _, diff_mask = cv2.threshold(diff_mask, 128, 255, cv2.THRESH_BINARY)

        rng = random.Random(seed)
        
        y_coords = torch.linspace(-1, 1, H, device=device)
        x_coords = torch.linspace(-1, 1, W, device=device)
        grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        base_grid = torch.stack((grid_x, grid_y), dim=-1)  # [H, W, 2]
        
        mask_tensor = torch.from_numpy(diff_mask).to(device).float() / 255.0  # [H, W]
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
        
        grid_sequence = self._generate_stretch_local_grid_diff(
            base_grid=base_grid,
            params=params,
            num_frames=num_frames,
            rng=rng,
            mask=mask_tensor,
            only_outside=only_outside
        )
        
        grid_sequence = grid_sequence.detach().to(device)
        
        input_image = image.squeeze(1)  # [C, H, W]
        input_image = input_image.unsqueeze(0)  # [1, C, H, W]
        
        frames = []
        for i in range(num_frames):
            grid = grid_sequence[i].unsqueeze(0)  # [1, H, W, 2]
            
            transformed_frame = F.grid_sample(
                input_image,  # [1, C, H, W]
                grid,  # [1, H, W, 2]
                mode='bilinear',
                padding_mode='reflection',
                align_corners=True
            )  # [1, C, H, W]
            
            frames.append(transformed_frame.squeeze(0))  # [C, H, W]
        
        video = torch.stack(frames, dim=1)  # [C, T, H, W]
        
        if convert_back:
            video = video.to(dtype)
        
        return video

    def _generate_stretch_local_grid_diff(self, base_grid: torch.Tensor, params: Dict, num_frames: int, rng: random.Random, mask: Optional[torch.Tensor] = None, only_outside: bool = False) -> torch.Tensor:
        min_strength = 0.8
        max_strength = 0.8
        min_radius = 0.3
        max_radius = 0.3
        min_points = 9
        max_points = 9
        min_outside_points = 1
        max_outside_points = 3
        min_distance = 0.19  
        
        H, W, _ = base_grid.shape
        grid_sequence = []
        
        if rng.random() < 0.8:
            num_outside_points = rng.randint(min_outside_points, max_outside_points)
        else:
            num_outside_points = 0
        num_points = rng.randint(min_points, max_points)
        
        if not only_outside:
            inside_points = []
            if mask is not None:
                mask_np = mask.squeeze().cpu().numpy()
                y_indices, x_indices = np.where(mask_np > 0)
                
                if len(y_indices) > 0:
                    step = max(1, len(y_indices) // num_points)
                    selected_indices = np.arange(0, len(y_indices), step)
                    
                    if len(selected_indices) < num_points:
                        additional_needed = num_points - len(selected_indices)
                        additional_indices = rng.sample(range(len(y_indices)), additional_needed)
                        selected_indices = np.concatenate([selected_indices, additional_indices])
                    
                    selected_indices = selected_indices[:num_points]
                    
                    for idx in selected_indices:
                        y = y_indices[idx] / H * 2 - 1 
                        x = x_indices[idx] / W * 2 - 1 
                        inside_points.append((x, y))
                else:
                    for i in range(num_points):
                        x = rng.uniform(-0.8, 0.8)
                        y = rng.uniform(-0.8, 0.8)
                        inside_points.append((x, y))
            else:
                for i in range(num_points):
                    x = rng.uniform(-0.8, 0.8)
                    y = rng.uniform(-0.8, 0.8)
                    inside_points.append((x, y))
        
        outside_points = []
        if num_outside_points > 0:
            if mask is not None:
                mask_np = mask.squeeze().cpu().numpy()
                y_indices, x_indices = np.where(mask_np == 0)
                
                if len(y_indices) > 0:
                    from scipy.ndimage import distance_transform_edt
                    
                    dist_transform = distance_transform_edt(mask_np == 0)
                    
                    min_pixel_distance = int(min(H, W) * min_distance)
                    
                    valid_indices = np.where(dist_transform > min_pixel_distance)
                    y_valid = valid_indices[0]
                    x_valid = valid_indices[1]
                    
                    if len(y_valid) > 0:
                        step = max(1, len(y_valid) // num_outside_points)
                        selected_indices = np.arange(0, len(y_valid), step)
                        
                        if len(selected_indices) < num_outside_points:
                            additional_needed = num_outside_points - len(selected_indices)
                            additional_indices = rng.sample(range(len(y_valid)), additional_needed)
                            selected_indices = np.concatenate([selected_indices, additional_indices])
                        
                        selected_indices = selected_indices[:num_outside_points]
                        
                        for idx in selected_indices:
                            y = y_valid[idx] / H * 2 - 1 
                            x = x_valid[idx] / W * 2 - 1 
                            outside_points.append((x, y))
                    else:
                        for i in range(num_outside_points):
                            x = rng.uniform(-0.8, 0.8)
                            y = rng.uniform(-0.8, 0.8)
                            outside_points.append((x, y))
                else:
                    for i in range(num_outside_points):
                        x = rng.uniform(-0.8, 0.8)
                        y = rng.uniform(-0.8, 0.8)
                        outside_points.append((x, y))
            else:
                for i in range(num_outside_points):
                    x = rng.uniform(-0.8, 0.8)
                    y = rng.uniform(-0.8, 0.8)
                    outside_points.append((x, y))
        
        if only_outside:
            all_points = outside_points
        else:
            all_points = inside_points + outside_points
        
        point_params = []
        for point in all_points:
            x, y = point
            strength = rng.uniform(min_strength, max_strength)
            radius = rng.uniform(min_radius, max_radius)
            point_params.append((x, y, strength, radius))
        
        for i in range(num_frames):
            if num_frames > 1:
                progress = i / (num_frames - 1) 
            else:
                progress = 0  
            grid = base_grid.clone()
            
            for point in point_params:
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

    def _generate_single_frame_video(self, image: torch.Tensor, sequence_seed: int) -> torch.Tensor:
        single_frame_motion_types = [
                    "pan_left", "pan_right", "pan_up", "pan_down", "pan_random",
                    # "zoom_out", "zoom_in", "zoom_random",
                    "zoom_out",  # zoom_out's falling scale keeps the final frame at min_scale, the reference-augmentation target
                    "anticlockwise_rotation", "clockwise_rotation", "random_rotation",
                    "flip_horizontal",
                ]
        single_motion_type = random.choice(single_frame_motion_types)
        if single_motion_type == "zoom_out":
             if single_motion_type == "zoom_out":
                rand_num = random.random()
                if rand_num < 0.45:
                    single_params = {"min_scale": 1.3, "max_scale": 1.9}
                elif rand_num < 0.9:
                    single_params = {"min_scale": 0.8, "max_scale": 0.95}
                else:
                    single_params = {"min_scale": 1.0, "max_scale": 1.0}
        else:
            single_params = self.motion_params.get(single_motion_type, {})
        
        if single_motion_type.startswith("flip"):
            temp_video = self._generate_single_video(image, single_motion_type, single_params, 2, sequence_seed)
        else:
            temp_video = self._generate_single_video(image, single_motion_type, single_params, 25, sequence_seed)
        video = temp_video[:, -1:, :, :]  
        video = self._random_crop(video).clone()

        return video

    def _generate_default_videos(self, images: List[torch.Tensor], num_frames_lst: List[int], seed: int) -> Tuple[List[torch.Tensor], str]:
        motion_weights = []
        for motion in self.motion_types:
            if motion in ["diff_stretch_local", "diff_elastic_motion"]:
                motion_weights.append(1.0)
            elif any(motion.startswith(prefix) for prefix in ["pan_left_reveal", "pan_right_reveal", "pan_up_reveal", "pan_down_reveal", "pan_random_reveal"]):
                motion_weights.append(0.0)  
            else:
                motion_weights.append(1.0) 
        
        motion_type = random.choices(
            self.motion_types, 
            weights=motion_weights,
            k=1
        )[0]
        params = self.motion_params.get(motion_type, {})
        
        videos = []
        for idx, img in enumerate(images):
            if num_frames_lst[idx] > 1:
                video = self._generate_single_video(img, motion_type, params, num_frames_lst[idx], seed)
            else:
                video = img
            videos.append(video)
        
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
        base_grid = torch.stack((grid_x, grid_y), dim=-1)  # [H, W, 2]
        
        if self.pre_zoom:
            zoom_factor = 1.5  # zoom-in factor
            base_grid = base_grid / zoom_factor
        else:
            zoom_factor = rng.uniform(0.8, 1.3)
            base_grid = base_grid / zoom_factor
        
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
