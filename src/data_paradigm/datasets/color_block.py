"""Color Block Abstraction data paradigm."""

from typing import Any, Callable, List, Literal, Optional
import random

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger
from ..generators.id_replace import WarpFieldGenerator_id_replace
from ._motion_captions import motion_caption_for


class EditImageShotsDatasetNf_id_replace_color(ParquetDataset):
    """Synthesize video edits using colored rectangular regions.

    Uses the cached image as an auxiliary reference and ``add_color_1`` to construct
    color-block supervision. Warps the selected source-target pair after forming the
    task-specific reference order.

    Returns a sample dict with ``frames`` in ``[C, T, H, W]`` layout and per-item
    ``online_caption``; the target is the last item. Reference selection and task
    flags follow this variant's eligibility checks.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        name: str = None,
        shuffle: bool = True,
        infinite: bool = True,
        partition: Literal["file", "group", "item"] = "item",
        padding: bool = False,
        columns: List[str] = None,
        supp_paths: Optional[List[str]] = None,
        supp_columns: Optional[List[Optional[List[str]]]] = None,
        state_dict: dict = {},
        shard_sizes: dict = {},
        image_transform: Callable[[torch.Tensor], Any] = nn.Identity(),
        **kwargs,
    ):
        super().__init__(
            name=name,
            shuffle=shuffle,
            infinite=infinite,
            padding=padding,
            columns=columns,
            supp_paths=supp_paths,
            supp_columns=supp_columns,
            seed=seed,
            state_dict=state_dict,
            shard_sizes=shard_sizes,
            partition=partition,
        )
        self.logger = get_logger(self.__class__.__name__)
        self.image_transform = image_transform
        formatter_cls = EDIT_FORMATTER_TYPES[kwargs["formatter"]]
        self.formatter = formatter_cls(image_transform, **kwargs)
        self.n_camera_frame_local_edit = kwargs.get(
            "n_camera_frame_local_edit", [13, 25, 37, 49, 61]
        )
        self.n_camera_frame_global_edit_unknown = kwargs.get(
            "n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61]
        )
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_id_replace(random_seed=seed)
        self.image_tensor_cache = None
        self.shot_caption_cache = None

    def __iter__(self):
        seed = self.seed
        for data_dict in super().__iter__():
            sample_dataset_state = data_dict["dataset_state"]
            if self.seed is not None:
                seed = (
                    int(
                        self.seed
                        + self.total_sample * sample_dataset_state.epoch
                        + self.num_rows_cu[self.shards.index(sample_dataset_state.shard)]
                        + sample_dataset_state.shard_offset
                    )
                    % 2**32
                )
            try:
                rng = np.random.default_rng(seed)
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"]
                results["dataset_state"] = sample_dataset_state
                results["fps"] = 0.0
                yield results
            except Exception:
                continue

    # Paper: A.color-block
    """Synthetic color-block abstraction: paint a random colored block onto the frame pair
    to formalize the editing region.
    """
    def add_color_1(self, rng, video_frame1, video_frame2):
        C1, F1, H1, W1 = video_frame1.shape
        C2, F2, H2, W2 = video_frame2.shape
        is_white = False
        img1 = video_frame1.squeeze(1)
        img2 = video_frame2.squeeze(1)

        mask1 = torch.zeros(C1, H1, W1, device=img1.device)
        color1 = (torch.rand(C1, 1, 1, device=img1.device).clip(-1, 1) * 0.5 + 0.5) * 255
        block1_ratio = random.uniform(0.15, 0.5)
        width1 = max(10, int(W1 * block1_ratio))
        height1 = max(10, int(H1 * block1_ratio))
        aspect_ratio1 = width1 / height1 if height1 > 0 else 1
        max_left1 = W1 - width1
        max_top1 = H1 - height1

        if max_left1 > 0 and max_top1 > 0:
            on_border = random.random() < 0.1
            if on_border:
                border_position = random.choice(["top", "bottom", "left", "right"])
                if border_position == "top":
                    top1 = 0
                    left1 = random.randint(0, max_left1)
                elif border_position == "bottom":
                    top1 = H1 - height1
                    left1 = random.randint(0, max_left1)
                elif border_position == "left":
                    left1 = 0
                    top1 = random.randint(0, max_top1)
                else:
                    left1 = W1 - width1
                    top1 = random.randint(0, max_top1)
            else:
                left1 = rng.integers(0, max_left1)
                top1 = rng.integers(0, max_top1)
            right1 = left1 + width1
            bottom1 = top1 + height1
            mask1[:, top1:bottom1, left1:right1] = 1
            ref_img1 = img1 * (1.0 - mask1) + color1 * mask1
        else:
            ref_img1 = img1.clone()
            left1, top1, width1, height1 = 0, 0, W1, H1
        ref_img1 = ref_img1.unsqueeze(1)

        if rng.random() < 0.5:
            white_bg = torch.ones_like(img2) * 255
            img2_processed = white_bg
            is_white = True
        else:
            img2_processed = img2.clone()
        mask2 = torch.zeros(C2, H2, W2, device=img2.device)
        color2 = (torch.rand(C2, 1, 1, device=img2.device).clip(-1, 1) * 0.5 + 0.5) * 255
        while torch.allclose(color1, color2, atol=50):
            color2 = (torch.rand(C2, 1, 1, device=img2.device).clip(-1, 1) * 0.5 + 0.5) * 255

        max_attempts = 10
        attempts_data = []
        for attempt in range(max_attempts):
            block2_ratio = random.uniform(0.5, 0.6)
            width2 = max(10, int(W2 * block2_ratio))
            height2 = max(10, int(H2 * block2_ratio))
            aspect_ratio2 = width2 / height2 if height2 > 0 else 1
            if aspect_ratio1 > 0 and aspect_ratio2 > 0:
                ratio_diff = abs(aspect_ratio1 - aspect_ratio2) / min(
                    aspect_ratio1, aspect_ratio2
                )
            else:
                ratio_diff = 0
            attempt_data = {
                "attempt": attempt,
                "width2": width2,
                "height2": height2,
                "aspect_ratio2": aspect_ratio2,
                "ratio_diff": ratio_diff,
                "block2_ratio": block2_ratio,
            }
            attempts_data.append(attempt_data)
        if attempts_data:
            attempts_data.sort(key=lambda item: item["ratio_diff"], reverse=True)
            best_attempt = attempts_data[0]
            width2 = best_attempt["width2"]
            height2 = best_attempt["height2"]
            aspect_ratio2 = best_attempt["aspect_ratio2"]
        else:
            width2 = max(10, int(W2 * 0.55))
            height2 = max(10, int(H2 * 0.55))
        width2 = min(width2, W2)
        height2 = min(height2, H2)
        max_left2 = W2 - width2
        max_top2 = H2 - height2

        if max_left2 > 0 and max_top2 > 0:
            margin_x = max(5, W2 // 10)
            margin_y = max(5, H2 // 10)
            if max_left2 < 2 * margin_x:
                margin_x = max(0, max_left2 // 2)
            if max_top2 < 2 * margin_y:
                margin_y = max(0, max_top2 // 2)
            min_left2 = margin_x
            max_left2_adj = max_left2 - margin_x
            min_top2 = margin_y
            max_top2_adj = max_top2 - margin_y
            if min_left2 <= max_left2_adj and min_top2 <= max_top2_adj:
                left2 = rng.integers(min_left2, max_left2_adj + 1)
                top2 = rng.integers(min_top2, max_top2_adj + 1)
            else:
                left2 = rng.integers(0, max_left2 + 1)
                top2 = rng.integers(0, max_top2 + 1)
            right2 = left2 + width2
            bottom2 = top2 + height2
            mask2[:, top2:bottom2, left2:right2] = 1
            ref_img2 = img2_processed * (1.0 - mask2) + color2 * mask2
        else:
            if width2 > W2 or height2 > H2:
                scale_w = W2 / width2
                scale_h = H2 / height2
                scale = min(scale_w, scale_h)
                width2 = max(10, int(width2 * scale))
                height2 = max(10, int(height2 * scale))
                max_left2 = W2 - width2
                max_top2 = H2 - height2
            margin_x = max(5, W2 // 10)
            margin_y = max(5, H2 // 10)
            if max_left2 < 2 * margin_x:
                margin_x = max(0, max_left2 // 2)
            if max_top2 < 2 * margin_y:
                margin_y = max(0, max_top2 // 2)
            min_left2 = margin_x
            max_left2_adj = max_left2 - margin_x
            min_top2 = margin_y
            max_top2_adj = max_top2 - margin_y
            if min_left2 <= max_left2_adj and min_top2 <= max_top2_adj:
                left2 = rng.integers(min_left2, max_left2_adj + 1)
                top2 = rng.integers(min_top2, max_top2_adj + 1)
            else:
                left2 = rng.integers(0, max_left2 + 1)
                top2 = rng.integers(0, max_top2 + 1)
            right2 = left2 + width2
            bottom2 = top2 + height2
            mask2[:, top2:bottom2, left2:right2] = 1
            ref_img2 = img2_processed * (1.0 - mask2) + color2 * mask2
        ref_img2 = ref_img2.unsqueeze(1)

        if "left2" in locals() and "top2" in locals():
            block2_content = ref_img2.squeeze(1)[:, top2:bottom2, left2:right2]
        else:
            block2_content = ref_img2.squeeze(1)
        scale_w = width1 / block2_content.shape[2] if block2_content.shape[2] > 0 else 1
        scale_h = height1 / block2_content.shape[1] if block2_content.shape[1] > 0 else 1
        scale = min(scale_w, scale_h)
        new_width = int(block2_content.shape[2] * scale)
        new_height = int(block2_content.shape[1] * scale)
        new_width = max(1, new_width)
        new_height = max(1, new_height)
        if block2_content.shape[1] != new_height or block2_content.shape[2] != new_width:
            block2_resized = torch.nn.functional.interpolate(
                block2_content.unsqueeze(0),
                size=(new_height, new_width),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        else:
            block2_resized = block2_content

        ref_img3 = img1.clone()
        center_x = left1 + (width1 - new_width) // 2
        center_y = top1 + (height1 - new_height) // 2
        center_x = max(0, min(center_x, W1 - new_width))
        center_y = max(0, min(center_y, H1 - new_height))
        if (
            center_y + new_height <= H1
            and center_x + new_width <= W1
            and new_height > 0
            and new_width > 0
        ):
            ref_img3[:, center_y : center_y + new_height, center_x : center_x + new_width] = (
                block2_resized
            )
        ref_img3 = ref_img3.unsqueeze(1)
        return ref_img1, ref_img2, ref_img3, is_white

    def prepare_training_sample(self, data_dict, rng):
        results = {}
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0

        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set(
            [value.shape for value in images_tensor[:-1]]
        ):
            if random.random() < 0.5:
                images_tensor = images_tensor[:1] + images_tensor[:1] + images_tensor[:1]
                shot_caption = shot_caption[:1] + shot_caption[:1] + shot_caption[:1]
            else:
                images_tensor = images_tensor[1:2] + images_tensor[1:2] + images_tensor[1:2]
                shot_caption = shot_caption[1:2] + shot_caption[1:2] + shot_caption[1:2]
            no_black_tensor = images_tensor[0].clone()
            no_black_tensor_ori_one = no_black_tensor.clip(-1, 1) * 0.5 + 0.5
            no_black_tensor_ori_one = no_black_tensor_ori_one * 255
            if self.image_tensor_cache is not None:
                no_black_tensor_ori_two = self.image_tensor_cache.clip(-1, 1) * 0.5 + 0.5
                no_black_tensor_ori_two = no_black_tensor_ori_two * 255
                shot_caption[1] = self.shot_caption_cache
            else:
                self.image_tensor_cache = images_tensor[0].clone()
                self.shot_caption_cache = shot_caption[0]
                no_black_tensor_ori_two = torch.ones_like(no_black_tensor_ori_one) * 255
                shot_caption[1] = ""
            (
                color_one_tensor_ori,
                color_two_tensor_ori,
                color_three_tensor_ori,
                is_white,
            ) = self.add_color_1(rng, no_black_tensor_ori_one, no_black_tensor_ori_two)
            color_one_tensor = color_one_tensor_ori.float() / 127.5 - 1.0
            images_tensor[0] = color_one_tensor.clone()
            color_two_tensor = color_two_tensor_ori.float() / 127.5 - 1.0
            images_tensor[1] = color_two_tensor.clone()
            color_three_tensor = color_three_tensor_ori.float() / 127.5 - 1.0
            images_tensor[2] = color_three_tensor.clone()

            ref_image_index = [
                index
                for index, value in enumerate(images_tensor[:-1])
                if value.shape == images_tensor[-1].shape
            ]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [1] * len(images_tensor)
            results["ref_image_index"] = 0
            num_frames_lst[0] = motion_num_frames
            num_frames_lst[-1] = motion_num_frames
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [
                int(frames * num_motion_frames_factor) // 4 * 4 + 1 for frames in num_frames_lst
            ]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(
                images_tensor, num_frames_lst=num_frames_lst
            )
            if motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                if is_white:
                    shot_caption[1] = ""
                for index in range(len(shot_caption)):
                    if random.random() < 0.9:
                        shot_caption[index] = shot_caption[index] + " " + rng.choice(
                            ["画面里有一个颜色块。", "There is a colorful block region in the image."]
                        )
                if random.random() < 0.9:
                    output_caption = output_caption + " " + rng.choice(
                        ["画面里有一个颜色块。", "There is a colorful block region in the image."]
                    )
                edit_caption_lst = [
                    "把图2的颜色块放到图1的场景中，替换图1的颜色块。",
                    "用图2的颜色块替换图1的颜色块。",
                    "Place the colorful block region from image 2 into image 1, replace the colorful block region from image 1.",
                    "Replace the colorful block region from image 1 with the colorful block region from image 2.",
                ]
                edit_caption = rng.choice(edit_caption_lst)
                results["motion"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
            else:
                motion_videos, motion_type = images_tensor, None
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type if motion_type is not None else None
        results["frames"] = motion_videos

        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(torch.bfloat16)
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True
        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
        results["fake_txt_emb"] = True
        text_embs = [
            torch.empty(max(int(length), 1), 3584).type(torch.bfloat16)
            for length in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for index, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type, extended=False)
                if motion_cap is not None and motion_videos[index].shape[1] > 1:
                    shot_caption[index] = caption + " " + rng.choice(motion_cap)
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results
