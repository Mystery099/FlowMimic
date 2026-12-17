"""Reference-position selection data paradigm (paper §3.5).

Index-based reference-image selection, restored from the repository
implementation. Cached reference images are presented together and the
editing instruction refers to the selected reference by its position
(``Reconstruct image 2.`` and its Chinese variants), with the other
reference captions emptied.

- original class: EditImageShotsDataset_position_select (data pipeline
  edit_image_shots_dataset.py L20340)
"""

from typing import Any, Callable, List, Literal, Optional

import random

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger


# Dataset that builds reference position select training samples.
class EditImageShotsDataset_reference_position_select(ParquetDataset):
    """Construct index-based reference-image selection examples.

    Collects recent image/caption pairs in a separate image cache, presents
    cached images as references, and repeats one selected image as the target.
    The editing instruction refers to the selected reference by its position
    (``Reconstruct image 2.`` and its Chinese variants), with the other
    reference captions emptied.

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
        self.image_position_select_cache_lst = []
        self.image_position_select_cache_lst_max_num = 5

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
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]

        is_image_position_select = len(self.image_position_select_cache_lst) > 1

        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(torch.bfloat16)
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)

        image_position_select_cache_sample = {
            "image_tensor": images_tensor[0].clone(),
            "image_caption": shot_caption[0],
        }

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
        results["fake_txt_emb"] = True
        text_embs = [
            torch.empty(max(int(length), 1), 3584).type(torch.bfloat16)
            for length in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["num_items"] = img_count
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        results["task_id"] = 1
        results["ref_image_index"] = 0

        if is_image_position_select:
            image_position_select_sample_idx = random.randint(
                0, len(self.image_position_select_cache_lst) - 1
            )
            image_position_select_sample = self.image_position_select_cache_lst[
                image_position_select_sample_idx
            ]
            images_tensor = [
                sample["image_tensor"] for sample in self.image_position_select_cache_lst
            ] + [image_position_select_sample["image_tensor"]]
            shot_caption = [
                sample["image_caption"] for sample in self.image_position_select_cache_lst
            ] + [image_position_select_sample["image_caption"]]
            results["num_items"] = len(images_tensor)
            output_caption = image_position_select_sample["image_caption"]
            # Paper: 3.5.position-instruction
            edit_caption_lst = [
                f"重建图{image_position_select_sample_idx + 1}的内容。",
                f"重建图 {image_position_select_sample_idx + 1}的内容。",
                f"重建第{image_position_select_sample_idx + 1}张图的内容。",
                f"Reconstruct image{image_position_select_sample_idx + 1}.",
                f"Reconstruct image {image_position_select_sample_idx + 1}.",
            ]
            edit_caption = random.choice(edit_caption_lst)
            results["is_insert"] = True
            for index in range(len(self.image_position_select_cache_lst)):
                if random.random() > 0.9:
                    shot_caption[index] = ""
            shot_caption[-1] = edit_caption

        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        results["frames"] = images_tensor
        if len(self.image_position_select_cache_lst) > self.image_position_select_cache_lst_max_num:
            del self.image_position_select_cache_lst[0]
        self.image_position_select_cache_lst.append(image_position_select_cache_sample)
        results["all"] = True
        return results
