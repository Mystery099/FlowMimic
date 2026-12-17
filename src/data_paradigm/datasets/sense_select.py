"""Sense select dataset (paper §3.4).

The caption-based selection dataset, restored from the repository
implementation. Cached image/caption pairs are presented as references, one
selected image is repeated as the target, and the editing instruction
identifies the selected image by its content rather than a numbered position.

- original class: EditImageShotsDataset_sense_select (data pipeline
  edit_image_shots_dataset.py L20171)
"""

from typing import Any, Callable, List, Literal, Optional
import random

import cv2
import numpy as np
import torch
import torch.nn as nn
from einops import rearrange

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger


class EditImageShotsDataset_sense_select(ParquetDataset):
    """Construct caption-based selection examples from cached images.

    Collects recent image/caption pairs, presents cached images as references,
    and repeats one selected image as the target. The target instruction
    identifies its content rather than a numbered position.

    Returns a sample dict with reference images followed by the target in
    ``frames`` (each ``[C, 1, H, W]``), plus per-item ``online_caption``.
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
        self.image_sense_select_cache_lst = []
        self.image_sense_select_cache_lst_max_num = 3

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
                results["uttid"] = data_dict["root_derived_from_uid"]
                results["dataset_state"] = sample_dataset_state
                results["fps"] = 0.0
                yield results
            except Exception as e:
                # self.logger.error(
                #     f"Error in prepare_training_sample: {e}\n{traceback.format_exc()}"
                #     f" from {sample_dataset_state.shard}"
                # )
                continue

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are also unified into the c,t,h,w form; here it is still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]

        is_image_sense_select = False
        if len(self.image_sense_select_cache_lst) > 1:
            is_image_sense_select = True

        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        image_sense_select_cache_sample = {
            "image_tensor": images_tensor[0].clone(),
            "image_caption": shot_caption[0],
        }

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["num_items"] = img_count
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        results["task_id"] = 1

        results["ref_image_index"] = 0

        # Paper: 3.4.select-distractors
        if is_image_sense_select:
            image_sense_select_sample_idx = random.randint(0, len(self.image_sense_select_cache_lst) - 1)
            image_sense_select_sample = self.image_sense_select_cache_lst[image_sense_select_sample_idx]
            images_tensor = [s["image_tensor"] for s in self.image_sense_select_cache_lst] + [image_sense_select_sample["image_tensor"]]
            shot_caption = [""] * len(self.image_sense_select_cache_lst) + [image_sense_select_sample["image_caption"]]
            results["num_items"] = len(images_tensor)
            output_caption = image_sense_select_sample["image_caption"]
            edit_caption_lst = [
                f"重建内容最符合'{output_caption}'的图片。",
                f"重建内容最接近'{output_caption}'的图片。",
                f"Reconstruct the image that best matches the description: '{output_caption}'.",
                f"Reconstruct the image that is closest to: '{output_caption}'.",
            ]
            edit_caption = random.choice(edit_caption_lst)
            results["is_insert"] = True
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption

        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        results["frames"] = images_tensor

        if len(self.image_sense_select_cache_lst) >= self.image_sense_select_cache_lst_max_num:
            del self.image_sense_select_cache_lst[0]
        # Paper: 3.4.select-cache
        self.image_sense_select_cache_lst.append(image_sense_select_cache_sample)
        return results
