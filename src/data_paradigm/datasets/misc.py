"""Remaining FlowMimic data-paradigm dataset classes.

These are the remaining FlowMimic data-paradigm dataset classes: multi-reference
(``ref_mul``), text/word editing, camera-movement descriptions, single-reference
style-and-reverse, and first-frame propagation -- plus their ``Nf_*`` camera-motion
counterparts. They show how a motion generator is configured and invoked and how
samples and captions are assembled.
"""

from typing import Any, Callable, List, Literal, Optional
import random
import json

import numpy as np
import torch
from einops import rearrange
from torch import nn
import traceback

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger

from ..generators.ref_sin import WarpFieldGenerator_ref_sin
from ..generators.id_replace import WarpFieldGenerator_id_replace
from ._motion_captions import motion_caption_for


class EditImageShotsDataset_ref_mul(ParquetDataset):
    """Build image-editing samples for multi-reference editing.

    Selects and, where needed, swaps the editable source reference while updating
    reference indices in captions; auxiliary references condition the edit.

    Returns a sample dict with reference images followed by the target in ``frames``
    (each ``[C, 1, H, W]``), plus per-item ``online_caption``.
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
                if "interleave_meta_list" in data_dict:
                    json_list = json.loads(data_dict["interleave_meta_list"][0])
                    if "custom_tags" in json_list:
                        if "light" in json_list["custom_tags"][0] or "background" in json_list["custom_tags"][0]:
                        # if "background" in json_list["custom_tags"][0]:
                            continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # results["frames"] is a list
        # results["items"] = items
        results["frames"] = images_tensor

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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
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
        # is_replace = "replace" in edit_caption.lower() or "replace" in edit_caption.lower()

        if n_ref > 1 and n_ref <= 5 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            if "yuansutihuan" not in custom_tags[0]:
                results["ref_image_index"] = 0
                if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                    results["is_insert"] = True
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
                    # for i in range(len(shot_caption) - 1):
                    #     if random.random() < 0.1:
                    #         shot_caption[i] = ""
                    # if random.random() < 0.1:
                    #     edit_caption = ""
                    # if random.random() < 0.1:
                    #     output_caption = ""
                    # shot_caption[-1] = edit_caption + " " + output_caption if edit_caption != "" and output_caption != "" else edit_caption + output_caption
            else:
                images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
                shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
                results["ref_image_index"] = 0
                if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                    results["is_insert"] = True
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
                    # for i in range(len(shot_caption) - 1):
                    #     if random.random() < 0.1:
                    #         shot_caption[i] = ""
                    # if random.random() < 0.1:
                    #     edit_caption = ""
                    # if random.random() < 0.1:
                    #     output_caption = ""
                    # shot_caption[-1] = edit_caption + " " + output_caption if edit_caption != "" and output_caption != "" else edit_caption + output_caption
                shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDataset_word(ParquetDataset):
    """Build image-editing samples for text and typography edits.

    Uses the formatter-provided text-edit pair; the image eligibility check excludes
    font examples that request background changes.

    Returns a sample dict with reference images followed by the target in ``frames``
    (each ``[C, 1, H, W]``), plus per-item ``online_caption``.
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
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    keywords = [
                        "weizhi", "light", "beijin", "caizhi", "clothes", "yuansuzengshan", "hair"
                    ]
                    any_keywords = ["paiban", "huamian"]
                    if (
                        any(keyword in json_list["custom_tags"][0] for keyword in keywords) or
                        any(any(keyword in _ for _ in json_list["custom_tags"]) for keyword in any_keywords)
                    ):
                        continue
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


    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # results["frames"] is a list
        # results["items"] = items
        results["frames"] = images_tensor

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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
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
        # is_replace = "replace" in edit_caption.lower() or "replace" in edit_caption.lower()

        results["ref_image_index"] = 0
        if n_ref == 1 and images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape and not ("font" in custom_tags[0] and "背景" in edit_caption) and not ("font" in custom_tags[0] and "background" in edit_caption):
            results["is_insert"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDataset_movement(ParquetDataset):
    """Build image-editing samples for object-position edits.

    Preserves the semantic movement instruction in the image-edit pair. This task
    instruction is separate from the synthetic camera motion added by the video
    variant.

    Returns a sample dict with reference images followed by the target in ``frames``
    (each ``[C, 1, H, W]``), plus per-item ``online_caption``.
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
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    keywords = [
                        "expression", "direction",
                    ]
                    if (
                        all(keyword not in json_list["custom_tags"][0] for keyword in keywords)
                    ):
                        continue
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"]
                results["dataset_state"] = sample_dataset_state
                results["fps"] = 0.0
                yield results
            except Exception as e:
                self.logger.error(
                    f"Error in prepare_training_sample: {e}\n{traceback.format_exc()}"
                    f" from {sample_dataset_state.shard}"
                )
                continue


    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # results["frames"] is a list
        # results["items"] = items
        results["frames"] = images_tensor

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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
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
        # is_replace = "replace" in edit_caption.lower() or "replace" in edit_caption.lower()

        results["ref_image_index"] = 0
        if n_ref == 1 and images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
            results["is_insert"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDataset_sin_ref_style_and_reverse(ParquetDataset):
    """Build image-editing samples for reverse style transfer.

    For eligible style-tagged pairs, swaps the stylized output and original source
    and replaces the instruction with a return-to-photography request.

    Returns a sample dict with reference images followed by the target in ``frames``
    (each ``[C, 1, H, W]``), plus per-item ``online_caption``.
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


    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # results["frames"] is a list
        # results["items"] = items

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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        results["task_id"] = 1
        # is_replace = "replace" in edit_caption.lower() or "replace" in edit_caption.lower()

        results["ref_image_index"] = 0
        if n_ref >= 1 and "style" in custom_tags[0] and shot_caption[0] != "" and "风格" not in shot_caption[0] and "styl" not in shot_caption[0] and images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape and "paint" not in shot_caption[0] and "画" not in shot_caption[0]:
            if "图1" in shot_caption[0].lower() or "image1" in shot_caption[0].lower() or "image 1" in shot_caption[0].lower():
                shot_caption[0] = ""
            images_tensor = [images_tensor[-1], images_tensor[0]]
            shot_caption = [output_caption, shot_caption[0]]
            edit_caption_lst = [
                "把图1改为实拍风格。",
                "把图1转换为真实摄影风格。",
                "将图1变为实拍风格。",
                "Turn the style of image 1 to real photography style.",
                "Change the style of image 1 to real photography style.",
                "Transform the style of image 1 to real photography style." 
            ]
            edit_caption = rng.choice(edit_caption_lst)
            results["is_insert"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + shot_caption[-1]
            else:
                shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        results["num_items"] = len(shot_caption)
        results["frames"] = images_tensor
        return results


class EditImageShotsDatasetNf_first_frame_propagation(ParquetDataset):
    """Construct the legacy first-frame propagation video samples.

    Uses ``WarpFieldGenerator_ref_sin`` and builds source-video, edited-frame, target-video
    conditioning. This legacy variant is distinct from the task-specific variants in
    ``datasets.ffp`` that use ``WarpFieldGenerator_first_frame_propagation``.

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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49, 61])
        self.n_camera_frame_global_edit_unknown = kwargs.get("n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61])
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_ref_sin(
            random_seed=seed 
        )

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
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    if "custom_tags" in json_list:
                        if "weizhi" in json_list["custom_tags"][0]:
                            continue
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


    def add_black(self, rng, video_frame):
        C, F, H, W = video_frame.shape
        mask = torch.zeros(C, F, H, W)
        
        mask_type = rng.choice([
            "left", "right", "top", "bottom", "random_rectangle",
        ])
        
        if mask_type == "left":
            split_point = rng.integers(W // 4, W * 3 // 4)
            mask[:, :, :, split_point:] = 1
        
        elif mask_type == "right":
            split_point = rng.integers(W // 4, W * 3 // 4)
            mask[:, :, :, :split_point] = 1
        
        elif mask_type == "top":
            split_point = rng.integers(H // 4, H * 3 // 4)
            mask[:, :, split_point:, :] = 1
        
        elif mask_type == "bottom":
            split_point = rng.integers(H // 4, H * 3 // 4)
            mask[:, :, :split_point, :] = 1
        
        elif mask_type == "random_rectangle":
            width_len = rng.integers(W // 3, W * 3 // 4)
            height_len = rng.integers(H // 3, H * 3 // 4)
            start_x = rng.integers(0, min(W - width_len, W // 3))
            start_y = rng.integers(0, min(H - height_len, H // 3))
            mask[:, :, start_y:start_y+height_len, start_x:start_x+width_len] = 1
        
        ref_video_frame = (video_frame * mask).clone()   
    
        return ref_video_frame

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        # Paper: 3.6.ffp
        """First-frame propagation: duplicate the edited first frame as the leading reference
        so its edit is propagated to the remaining frames.
        """
        if n_ref == 1:
            images_tensor = images_tensor[:1] + images_tensor[-1:] + images_tensor[-1:]
            if "图1:" in shot_caption[0].lower() or "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
                shot_caption[0] = ""
            edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成以图2为首帧并对视频1进行完整编辑得到的视频。", 
                            # "Referring to the editing result of the first frame of video 1 in image 2, propagate the editing result of the first frame to the other frames of video 1.",
                            "Referring to the editing result of the first frame of video 1 in image 2, generate a video with image 2 as the first frame and video 1 fully edited.",
                            # "Edit  video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
            edit_caption_s = rng.choice(edit_caption_lst)
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
            shot_caption = shot_caption[:1] + (shot_caption[-1:] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + shot_caption[-1]]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [motion_num_frames, 1, motion_num_frames]
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
            # Paper: 3.6.ffp-reference
            motion_videos[1] = motion_videos[-1][:, :1].clone()
            if len(set([v.shape[-2:] for v in motion_videos])) == 1:
                results["motion"] = True
            else:
                motion_videos, motion_type = images_tensor, None
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type
        results["frames"] = motion_videos     

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)

        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for idx, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)
        
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["custom_tags"] = custom_tags[0]
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_word(ParquetDataset):
    """Synthesize video-editing samples for text and typography edits.

    Uses the formatter-provided text-edit pair; the image eligibility check excludes
    font examples that request background changes. Warps eligible image pairs and
    appends the sampled motion description to their captions.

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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49, 61])
        self.n_camera_frame_global_edit_unknown = kwargs.get("n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61])
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_id_replace(
            random_seed=seed 
        )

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
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    keywords = [
                        "weizhi", "light", "beijin", "caizhi", "clothes", "yuansuzengshan", "hair"
                    ]
                    any_keywords = ["paiban", "huamian"]
                    if (
                        any(keyword in json_list["custom_tags"][0] for keyword in keywords) or
                        any(any(keyword in _ for _ in json_list["custom_tags"]) for keyword in any_keywords)
                    ):
                        continue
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


    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
        motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
        num_frames_lst = [1] * len(images_tensor)
        results["ref_image_index"] = 0
        num_frames_lst[0] = motion_num_frames
        num_frames_lst[-1] = motion_num_frames
        num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
        num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
        motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)

        if n_ref == 1 and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape and not ("font" in custom_tags[0] and "背景" in edit_caption) and not ("font" in custom_tags[0] and "background" in edit_caption):
            results["motion"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type if motion_type is not None else None
        results["frames"] = motion_videos     
        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for idx, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)
        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_movement(ParquetDataset):
    """Synthesize video-editing samples for object-position edits.

    Preserves the semantic movement instruction in the image-edit pair. This task
    instruction is separate from the synthetic camera motion added by the video
    variant. Warps eligible image pairs and appends the sampled motion description
    to their captions.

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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49, 61])
        self.n_camera_frame_global_edit_unknown = kwargs.get("n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61])
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_ref_sin(
            random_seed=seed 
        )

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
                if "interleave_meta_list" in data_dict:
                    json_total_list = data_dict["interleave_meta_list"]
                    first_node = json.loads(json_total_list[0])
                    if self.is_non_training_root_node(first_node, len(json_total_list)):
                        json_total_list = json_total_list[1:]
                    json_list = json.loads(json_total_list[0])
                    keywords = [
                        "expression"
                    ]
                    if (
                        all(keyword not in json_list["custom_tags"][0] for keyword in keywords)
                    ):
                        continue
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


    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
        motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
        num_frames_lst = [1] * len(images_tensor)
        results["ref_image_index"] = 0
        num_frames_lst[0] = motion_num_frames
        num_frames_lst[-1] = motion_num_frames
        num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
        num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
        motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)

        if n_ref == 1 and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
            results["motion"] = True
            if random.random() < 0.1:
                shot_caption[0] = ""
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + output_caption
            else:
                shot_caption[-1] = edit_caption
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type if motion_type is not None else None
        results["frames"] = motion_videos     
        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for idx, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)
        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_sin_ref_style_and_reverse(ParquetDataset):
    """Synthesize video-editing samples for reverse style transfer.

    For eligible style-tagged pairs, swaps the stylized output and original source
    and replaces the instruction with a return-to-photography request. Warps
    eligible image pairs and appends the sampled motion description to their
    captions.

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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49, 61])
        self.n_camera_frame_global_edit_unknown = kwargs.get("n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61])
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_id_replace(
            random_seed=seed 
        )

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
            except Exception as e:
                # self.logger.error(
                #     f"Error in prepare_training_sample: {e}\n{traceback.format_exc()}"
                #     f" from {sample_dataset_state.shard}"
                # )
                continue


    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization
        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]

        if n_ref >= 1 and "style" in custom_tags[0] and shot_caption[0] != "" and "风格" not in shot_caption[0] and "styl" not in shot_caption[0] and "paint" not in shot_caption[0] and "画" not in shot_caption[0]:
            if "图1" in shot_caption[0].lower() or "image1" in shot_caption[0].lower() or "image 1" in shot_caption[0].lower():
                shot_caption[0] = ""
            images_tensor = [images_tensor[-1], images_tensor[0]]
            shot_caption = [output_caption, shot_caption[0]]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [1] * len(images_tensor)
            results["ref_image_index"] = 0
            num_frames_lst[0] = motion_num_frames
            num_frames_lst[-1] = motion_num_frames
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
            if motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                results["motion"] = True
                edit_caption_lst = [
                    "把图1改为实拍风格。",
                    "把图1转换为真实摄影风格。",
                    "将图1变为实拍风格。",
                    "Turn the style of image 1 to real photography style.",
                    "Change the style of image 1 to real photography style.",
                    "Transform the style of image 1 to real photography style." 
                ]
                edit_caption = rng.choice(edit_caption_lst)
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + shot_caption[-1]
                else:
                    shot_caption[-1] = edit_caption
            else:
                motion_videos, motion_type = images_tensor, None
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type if motion_type is not None else None
        results["frames"] = motion_videos     

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for idx, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)
        
        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_ref_mul(ParquetDataset):
    """Synthesize video-editing samples for multi-reference editing.

    Selects and, where needed, swaps the editable source reference while updating
    reference indices in captions; auxiliary references condition the edit. Warps
    the selected source-target pair while retaining auxiliary references.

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
        self.n_camera_frame_local_edit = kwargs.get("n_camera_frame_local_edit", [13, 25, 37, 49, 61])
        self.n_camera_frame_global_edit_unknown = kwargs.get("n_camera_frame_global_edit_unknown", [13, 25, 37, 49, 61])
        self.MAX_FRAMES = 130
        self.motion_generator = WarpFieldGenerator_id_replace(
            random_seed=seed 
        )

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
                if "interleave_meta_list" in data_dict:
                    json_list = json.loads(data_dict["interleave_meta_list"][0])
                    if "custom_tags" in json_list:
                        if "light" in json_list["custom_tags"][0] or "background" in json_list["custom_tags"][0]:
                        # if "background" in json_list["custom_tags"][0]:
                            continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # each image may have a different shape
        # images are normally unified into c,t,h,w form; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        # is_replace = "replace" in edit_caption.lower() or "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 5 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            if "yuansutihuan" not in custom_tags[0]:
                ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [1] * len(images_tensor)
                results["ref_image_index"] = 0
                num_frames_lst[0] = motion_num_frames
                num_frames_lst[-1] = motion_num_frames
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                if motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                    results["motion"] = True
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
                    # for i in range(len(shot_caption) - 1):
                    #     if random.random() < 0.1:
                    #         shot_caption[i] = ""
                    # if random.random() < 0.1:
                    #     edit_caption = ""
                    # if random.random() < 0.1:
                    #     output_caption = ""
                    # shot_caption[-1] = edit_caption + " " + output_caption if edit_caption != "" and output_caption != "" else edit_caption + output_caption
                else:
                    motion_videos, motion_type = images_tensor, None
            else:
                images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
                shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
                ref_image_index = [i for i,v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [1] * len(images_tensor)
                results["ref_image_index"] = 0
                num_frames_lst[0] = motion_num_frames
                num_frames_lst[-1] = motion_num_frames
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                if motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                    results["motion"] = True
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
                    # for i in range(len(shot_caption) - 1):
                    #     if random.random() < 0.1:
                    #         shot_caption[i] = ""
                    # if random.random() < 0.1:
                    #     edit_caption = ""
                    # if random.random() < 0.1:
                    #     output_caption = ""
                    # shot_caption[-1] = edit_caption + " " + output_caption if edit_caption != "" and output_caption != "" else edit_caption + output_caption
                else:
                    motion_videos, motion_type = images_tensor, None
                shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
        else:
            motion_videos, motion_type = images_tensor, None
        results["motion_type"] = motion_type if motion_type is not None else None
        results["frames"] = motion_videos     

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # arbitrary placeholder
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)

        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            for idx, caption in enumerate(shot_caption):
                motion_cap = motion_caption_for(motion_type)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)
        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        results["custom_tags"] = custom_tags[0]
        return results
