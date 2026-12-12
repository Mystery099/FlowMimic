"""Image-expanding (``expand_image``) data-paradigm dataset class of FlowMimic.

The FlowMimic "Expand" task (paper: 3.6.expanding) on the image side: the
reference is a randomly cropped view of the source image and the target is the
full source image, so the model learns to outpaint the missing surroundings
while keeping the visible content unchanged.
"""

from typing import Any, Callable, List, Literal, Optional
import random

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger


class EditImageShotsDataset_expand_image(ParquetDataset):
    """Build image-expanding samples from static editing pairs.

    The formatter returns ``[img1, img1_txt, (edit_caption + output_txt),
    output_img]``; images may have different shapes and are stored as
    ``[c, t, h, w]`` tensors with ``t = 1``. The target is replaced by a clone of
    the source, and the source is randomly cropped (random / fixed-width /
    fixed-height, 16-aligned), yielding a ``(cropped source, full source)`` pair
    that trains region outpainting: the model must expand the cropped reference
    back to the full frame while keeping the visible content unchanged.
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
                        + 5
                    )
                    % 2**32
                )

            try:
                rng = np.random.default_rng(seed)
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"] if "root_derived_from_uid" in data_dict else "0"
                results["dataset_state"] = sample_dataset_state
                results["fps"] = 0.0
                yield results
            except Exception as e:
                # self.logger.error(
                #     f"Error in prepare_training_sample: {e}\n{traceback.format_exc()}"
                #     f" from {sample_dataset_state.shard}"
                # )
                continue

    def random_crop_image(self, image: torch.Tensor, min_ratio: float = 0.5, max_ratio: float = 0.95) -> torch.Tensor:
        """Randomly crop a 16-aligned view of ``[c, 1, h, w]`` image.

        Three crop modes are sampled: ``random`` (both dimensions cropped with a
        ratio in ``[min_ratio, max_ratio]``), ``fixed_width`` (central 1/5--1/3
        width band), and ``fixed_height`` (central 1/5--1/3 height band). Crops
        that cannot be 16-aligned fall back to the original image.
        """
        c, _, h, w = image.shape
        if h < 2 or w < 2:
            return image.clone()
        crop_mode = random.choice(['random', 'fixed_width', 'fixed_height'])
        if crop_mode == 'random':
            min_ratio = max(0.1, min(1.0, min_ratio))
            max_ratio = max(min_ratio, min(1.0, max_ratio))
            crop_h_ratio = random.uniform(min_ratio, max_ratio)
            crop_h = int(h * crop_h_ratio)
            crop_w_ratio = random.uniform(min_ratio, max_ratio)
            crop_w = int(w * crop_w_ratio)
            crop_h = max(16, crop_h)
            crop_w = max(16, crop_w)
            crop_h = (crop_h // 16) * 16
            crop_w = (crop_w // 16) * 16
            max_top = h - crop_h
            max_left = w - crop_w
            if max_top < 0 or max_left < 0:
                return image.clone()
            top = random.randint(0, max_top)
            left = random.randint(0, max_left)
            top = (top // 16) * 16
            left = (left // 16) * 16
            bottom = top + crop_h
            right = left + crop_w
            cropped_image = image[:, :, top:bottom, left:right]
        elif crop_mode == 'fixed_width':
            crop_w_ratio = random.uniform(1 / 5, 1 / 3)
            crop_w = int(w * crop_w_ratio)
            crop_w = max(16, crop_w)
            crop_w = (crop_w // 16) * 16
            left = (w - crop_w) // 2
            right = left + crop_w
            top = 0
            bottom = h
            cropped_image = image[:, :, top:bottom, left:right]
        elif crop_mode == 'fixed_height':
            crop_h_ratio = random.uniform(1 / 5, 1 / 3)
            crop_h = int(h * crop_h_ratio)
            crop_h = max(16, crop_h)
            crop_h = (crop_h // 16) * 16
            top = (h - crop_h) // 2
            bottom = top + crop_h
            left = 0
            right = w
            cropped_image = image[:, :, top:bottom, left:right]
        _, _, h_out, w_out = cropped_image.shape

        if h_out % 16 != 0 or w_out % 16 != 0:
            return image.clone()
        return cropped_image

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape; store images as [c, t, h, w] with t = 1.
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # fake latent placeholder
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough placeholder estimate
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["task_id"] = 1
        results["ref_image_index"] = 0
        images_tensor[-1] = images_tensor[0].clone()
        cropped_images_tensor = self.random_crop_image(images_tensor[0])
        if cropped_images_tensor.shape != images_tensor[0].shape:
            results["is_insert"] = True
            images_tensor[0] = cropped_images_tensor
        images_tensor = images_tensor[:1] + images_tensor[-1:]
        shot_caption[-1] = shot_caption[0]
        shot_caption = shot_caption[:1] + shot_caption[-1:]
        edit_caption_lst = [
            "对图1进行扩图，扩图后画面的宽度和高度随机。",
            "对图1进行扩图，图1的内容保持不变。",
            "Expand the image 1, keep the content of image 1 unchanged.",
            "Outpaint the image 1, keep the content of image 1 unchanged."
        ]
        edit_caption = rng.choice(edit_caption_lst)
        if random.random() < 0.1:
            shot_caption[0] = ""
        if random.random() < 0.9:
            shot_caption[-1] = edit_caption + " " + shot_caption[-1]
        else:
            shot_caption[-1] = edit_caption
        results["frames"] = images_tensor
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        return results
