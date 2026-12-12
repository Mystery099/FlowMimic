"""ID Insertion (``id_insert``) data-paradigm dataset classes of FlowMimic.

These are the FlowMimic "ID Insertion" (id_insert) data-paradigm dataset
classes. The ``Nf_*`` variants are the video editing counterparts, which
generate the sample with the pixel-pair temporal warped flow field. They show
how a motion generator (``WarpFieldGenerator_id_insert`` / ``WarpFieldGenerator_id_replace``)
is configured and invoked inside the data pipeline, and how the resulting
shots and captions are assembled into a training sample.
"""

from typing import Any, Callable, List, Literal, Optional
import math
import random
import json

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger

from ..generators.base import WarpFieldGenerator
from ..generators.id_insert import WarpFieldGenerator_id_insert
from ..generators.id_insert_small import WarpFieldGenerator_id_insert_small
from ..generators.id_replace import WarpFieldGenerator_id_replace
from ..generators.ref_sin import WarpFieldGenerator_ref_sin
from ._motion_captions import motion_caption_for

class EditImageShotsDataset_id_insert(ParquetDataset):
    """Build image-editing samples for subject insertion.

    Reorders eligible two-reference insertion examples to identify the source and
    auxiliary subject reference. Eligible auxiliary references receive a
    single-frame zoom/crop perturbation.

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
        self.motion_generator = WarpFieldGenerator_id_insert(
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
                        + 5
                    )
                    % 2**32
                )

            try:
                rng = np.random.default_rng(seed)
                if "interleave_meta_list" in data_dict:
                    json_list = json.loads(data_dict["interleave_meta_list"][0])
                    if "custom_tags" in json_list:
                        if "background" not in json_list["custom_tags"][0]:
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

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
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

        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            if custom_tags[0] == "background_multi":
                images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
                shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
                results["ref_image_index"] = 0
                motion_video, _ = self.motion_generator.generate_motion_videos([images_tensor[1]], num_frames_lst=[1])
                images_tensor[1] = motion_video[0]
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
            else:
                results["ref_image_index"] = 0
                motion_video, _ = self.motion_generator.generate_motion_videos([images_tensor[1]], num_frames_lst=[1])
                images_tensor[1] = motion_video[0]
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

        results["online_caption"] = shot_caption
        return results


class EditImageShotsDataset_id_insert_accessory(ParquetDataset):
    """Build image-editing samples for accessory insertion.

    Resizes oversized images before assembling the source, accessory reference, and
    target. Eligible auxiliary references receive a single-frame zoom/crop
    perturbation.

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
        self.motion_generator = WarpFieldGenerator_id_insert(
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
    
    def resize_large_images(self, images_tensor: List[torch.Tensor], max_pixels: int = 1000 * 1000) -> List[torch.Tensor]:
        resized_images = []

        for i, img_tensor in enumerate(images_tensor):
            c, _, h, w = img_tensor.shape
            if h * w <= max_pixels:
                resized_images.append(img_tensor)
                continue

            img_0_255 = (((img_tensor.clip(-1, 1) * 0.5 + 0.5) * 255))
            scale_factor = math.sqrt(max_pixels / (h * w))
            new_h = int(h * scale_factor)
            new_w = int(w * scale_factor)
            new_h = (new_h // 16) * 16
            new_w = (new_w // 16) * 16
            new_h = max(new_h, 16)
            new_w = max(new_w, 16)
            img_resized = torch.nn.functional.interpolate(img_0_255, size=(new_h, new_w), mode='bilinear', align_corners=False)
            img_normalized = img_resized / 127.5 - 1.0
            img_normalized = torch.clamp(img_normalized, -1.0, 1.0)
            resized_images.append(img_normalized)
        return resized_images

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        images_tensor = self.resize_large_images(images_tensor)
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
        # shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        # shot_caption.append(items[-2])
        shot_caption = items[3:]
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

        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            motion_video, _ = self.motion_generator.generate_motion_videos([images_tensor[1]], num_frames_lst=[1])
            images_tensor[1] = motion_video[0]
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

        results["online_caption"] = shot_caption
        return results


class EditImageShotsDataset_id_insert_small_subject(ParquetDataset):
    """Build image-editing samples for small-subject insertion.

    Handles the task-specific reference ordering needed to insert a small subject
    into the source image. Eligible auxiliary references receive a single-frame
    zoom/crop perturbation.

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

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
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

        shot_caption = [caption.replace('\n', '') for caption in shot_caption].copy()
        edit_caption = edit_caption.replace('\n', '')
        output_caption = output_caption.replace('\n', '')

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

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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


class EditImageShotsDataset_expand_image(ParquetDataset):
    """Construct image outpainting samples from a full image.

    Clones the source as the full target, crops the input reference, and replaces
    the edit text with an expansion instruction.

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
    
    def random_crop_image(self, image: torch.Tensor, min_ratio: float = 0.5, max_ratio: float = 0.95) -> torch.Tensor:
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
            crop_w_ratio = random.uniform(1/5, 1/3)
            crop_w = int(w * crop_w_ratio)
            crop_w = max(16, crop_w)
            crop_w = (crop_w // 16) * 16
            left = (w - crop_w) // 2
            right = left + crop_w
            top = 0
            bottom = h
            cropped_image = image[:, :, top:bottom, left:right]
        elif crop_mode == 'fixed_height':
            crop_h_ratio = random.uniform(1/5, 1/3)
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

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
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

class EditImageShotsDatasetNf_id_insert(ParquetDataset):
    """Synthesize video-editing samples for subject insertion.

    Reorders eligible two-reference insertion examples to identify the source and
    auxiliary subject reference. Uses ``WarpFieldGenerator_id_insert`` for the selected
    source-target pair while retaining auxiliary image conditioning.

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
        self.motion_generator = WarpFieldGenerator_id_insert(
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
                        if "background" not in json_list["custom_tags"][0]:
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

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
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
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            if custom_tags[0] == "background_multi":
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
        return results

class EditImageShotsDatasetNf_id_insert_accessory(ParquetDataset):
    """Synthesize video-editing samples for accessory insertion.

    Resizes oversized images before assembling the source, accessory reference, and
    target. Uses ``WarpFieldGenerator_id_insert`` for the selected source-target pair while
    retaining auxiliary image conditioning.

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
        self.motion_generator = WarpFieldGenerator_id_insert(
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

    def resize_large_images(self, images_tensor: List[torch.Tensor], max_pixels: int = 1000 * 1000) -> List[torch.Tensor]:
        resized_images = []

        for i, img_tensor in enumerate(images_tensor):
            c, _, h, w = img_tensor.shape
            if h * w <= max_pixels:
                resized_images.append(img_tensor)
                continue

            img_0_255 = (((img_tensor.clip(-1, 1) * 0.5 + 0.5) * 255))
            scale_factor = math.sqrt(max_pixels / (h * w))
            new_h = int(h * scale_factor)
            new_w = int(w * scale_factor)
            new_h = (new_h // 16) * 16
            new_w = (new_w // 16) * 16
            new_h = max(new_h, 16)
            new_w = max(new_w, 16)
            final_pixels = new_h * new_w
            img_resized = torch.nn.functional.interpolate(img_0_255, size=(new_h, new_w), mode='bilinear', align_corners=False)
            img_normalized = img_resized / 127.5 - 1.0
            img_normalized = torch.clamp(img_normalized, -1.0, 1.0)
            resized_images.append(img_normalized)
        return resized_images

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        images_tensor = self.resize_large_images(images_tensor)
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        # shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        # shot_caption.append(items[-2])
        shot_caption = items[3:]
        results["text"] = ";".join(shot_caption)  # just for visualization

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        return results


class EditImageShotsDatasetNf_id_insert_small_subject(ParquetDataset):
    """Synthesize video-editing samples for small-subject insertion.

    Handles the task-specific reference ordering needed to insert a small subject
    into the source image. Uses ``WarpFieldGenerator_id_replace`` for the selected
    source-target pair while retaining auxiliary image conditioning.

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

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # The shape of each image may differ
        # Images are also unified into the form c,t,h,w; here they are still c,h,w
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot have a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization
        shot_caption = [caption.replace('\n', '') for caption in shot_caption].copy()
        edit_caption = edit_caption.replace('\n', '')
        output_caption = output_caption.replace('\n', '')

        # results["frames"] is a list
        # results["items"] = items
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        # is_replace = "replace" in edit_caption.lower() or "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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


class EditImageShotsDataset_id_add(ParquetDataset):
    """Build image-editing samples for the id_add (subject add) task."""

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
                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     if "custom_tags" in json_list:
                #         if "yuansuzengshan" not in json_list["custom_tags"][0]:
                #             continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        results["frames"] = images_tensor

        # fake latent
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)
        results["num_items"] = img_count
        results["task_id"] = 1

        is_add = False
        background_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "place", "add", "change", "replace"
        ]
        if any(kw in edit_caption.lower() for kw in background_keywords):
            is_add = True

        no_keywords = [
            "拿掉", "删除", "删掉", "移除", "移去", "删去", "去掉", "去除", "除去", "除掉", "消除", "消去", "delete", "remove",
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_add = False
        if is_add and shot_caption[0] != "" and n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDatasetNf_id_add(ParquetDataset):
    """Build video-editing samples for the id_add (subject add) task."""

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
                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     if "custom_tags" in json_list:
                #         if "yuansuzengshan" not in json_list["custom_tags"][0]:
                #             continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        is_add = False
        background_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "place", "add", "change", "replace"
        ]
        if any(kw in edit_caption.lower() for kw in background_keywords):
            is_add = True

        no_keywords = [
            "拿掉", "删除", "删掉", "移除", "移去", "删去", "去掉", "去除", "除去", "除掉", "消除", "消去", "delete", "remove",
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_add = False
        if is_add and shot_caption[0] != "" and n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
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
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + output_caption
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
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
            movement_captions = motion_caption_for(motion_type)
            if movement_captions is not None:
                for idx, caption in enumerate(shot_caption):
                    if motion_videos[idx].shape[1] > 1:
                        shot_caption[idx] = caption + " " + rng.choice(movement_captions)

        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDataset_id_insert_small(ParquetDataset):
    """Build image-editing samples for small-subject insertion."""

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
        self.motion_generator = WarpFieldGenerator_id_insert_small(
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
                        + 5
                    )
                    % 2**32
                )

            try:
                rng = np.random.default_rng(seed)
                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     if "custom_tags" in json_list:
                #         if "yuansuzengshan" not in json_list["custom_tags"][0]:
                #             continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        is_add = False
        background_keywords = [
            "添加", "加上", "增加", "place", "add"
        ]
        if any(kw in edit_caption.lower() for kw in background_keywords):
            is_add = True
        no_keywords = [
            "拿掉", "删除", "删掉", "移除", "移去", "删去", "去掉", "去除", "除去", "除掉", "消除", "消去", "delete", "remove", "修改", "改变", "改为", "变为", "换", "change", "replace"
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_add = False
        if is_add and shot_caption[0] != "" and n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
            num_frames_lst = [1] * len(images_tensor)
            results["ref_image_index"] = 0
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
            if len(motion_videos) == 3 and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + output_caption
                else:
                    shot_caption[-1] = edit_caption
            else:
                motion_videos, motion_type = images_tensor, None
        else:
            motion_videos, motion_type = images_tensor, None
        results["frames"] = motion_videos

        # fake latent
        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(
            torch.bfloat16
        )  # [c,T,latent_h,latent_w]
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)

        if len(motion_videos) == 3:
            edit_caption_lst = [
                "把图2的物品放到图1的场景中。",
                "将图2的物品放到图1的场景中。",
                "让图2的物品出现在图1的场景中。",
                "Place the subject from image 2 in the scene from image 1.",
                "Have the subject from image 2 in the scene from image 1.",
                "Combine the subject from image 2 in the scene from image 1.",
            ]
            if rng.random() < 0.9:
                shot_caption = [shot_caption[0]] + [""] + [rng.choice(edit_caption_lst) + " " + shot_caption[-1]]
            else:
                shot_caption = [shot_caption[0]] + [""] + [shot_caption[-1]]

        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_id_insert_small(ParquetDataset):
    """Build video-editing samples for small-subject insertion."""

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
        self.motion_generator = WarpFieldGenerator_id_insert_small(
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
                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     if "custom_tags" in json_list:
                #         if "yuansuzengshan" not in json_list["custom_tags"][0]:
                #             continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        is_add = False
        background_keywords = [
            "添加", "加上", "增加", "place", "add"
        ]
        if any(kw in edit_caption.lower() for kw in background_keywords):
            is_add = True
        no_keywords = [
            "拿掉", "删除", "删掉", "移除", "移去", "删去", "去掉", "去除", "除去", "除掉", "消除", "消去", "delete", "remove", "修改", "改变", "改为", "变为", "换", "change", "replace"
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_add = False
        if is_add and shot_caption[0] != "" and n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [1] * len(images_tensor)
            results["ref_image_index"] = 0
            num_frames_lst[0] = motion_num_frames
            num_frames_lst[-1] = motion_num_frames
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
            if len(motion_videos) == 3 and motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                results["motion"] = True
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + output_caption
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)

        if len(motion_videos) == 3:
            if rng.random() < 0.9:
                edit_caption_lst = [
                    "把图2的物品放到图1的场景中。",
                    "将图2的物品放到图1的场景中。",
                    "让图2的物品出现在图1的场景中。",
                    "Place the subject from image 2 in the scene from image 1.",
                    "Have the subject from image 2 in the scene from image 1.",
                    "Combine the subject from image 2 in the scene from image 1.",
                ]
                shot_caption = [shot_caption[0]] + [""] + [rng.choice(edit_caption_lst) + " " + shot_caption[-1]]
            else:
                shot_caption = [shot_caption[0]] + [""] + [shot_caption[-1]]
        results["online_caption_ori"] = shot_caption.copy()
        if motion_type is not None:
            movement_captions = motion_caption_for(motion_type)
            if movement_captions is not None:
                for idx, caption in enumerate(shot_caption):
                    if motion_videos[idx].shape[1] > 1:
                        shot_caption[idx] = caption + " " + rng.choice(movement_captions)

        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_id_insert_local(ParquetDataset):
    """Build video-editing samples for local subject insertion."""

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
        self.motion_generator = WarpFieldGenerator(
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["online_caption_ori"] = shot_caption.copy()
        results["text"] = ";".join(shot_caption)  # just for visualization

        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        if task_id == 1 and n_ref == 1:
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [motion_num_frames for _ in images_tensor]
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
            if len(set([v.shape for v in motion_videos])) == 1:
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
        results["fake_txt_emb"] = True
        # fake text_emb just for workload balance
        text_embs = [
            torch.empty(max(int(l), 1), 3584).type(torch.bfloat16) for l in estimate_token_len
        ]
        results["text_emb"] = torch.cat(text_embs, dim=0)
        results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]
        results["clip_n_frames"] = [1] * len(shot_caption)

        if motion_type is not None:
            movement_captions = motion_caption_for(motion_type)
            if movement_captions is not None:
                for idx, caption in enumerate(shot_caption):
                    if motion_videos[idx].shape[1] > 1:
                        shot_caption[idx] = caption + " " + rng.choice(movement_captions)

        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = img_count
        results["task_id"] = task_id
        return results


class EditImageShotsDatasetNf_id_insert_mul(ParquetDataset):
    """Build video-editing samples for multi-reference background insertion."""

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
        self.motion_generator = WarpFieldGenerator_id_insert(
            random_seed=seed
        )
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
                # if "interleave_meta_list" in data_dict:
                #     json_list = json.loads(data_dict["interleave_meta_list"][0])
                #     if "custom_tags" in json_list:
                #         if "background" not in json_list["custom_tags"][0]:
                #             continue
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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization
        images_tensor_ori = images_tensor.copy()
        shot_caption_ori = shot_caption.copy()

        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        if n_ref > 1 and n_ref < 3 and len(set([v.shape for v in images_tensor])) == 1:
            if custom_tags[0] == "background_multi":
                images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
                shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
                if self.image_tensor_cache is not None and self.shot_caption_cache is not None:
                    image_tensor_cache_resize = F.interpolate(
                        self.image_tensor_cache.unsqueeze(0),
                        size=(1, images_tensor[1].shape[2], self.image_tensor_cache.shape[3] * images_tensor[1].shape[2] // self.image_tensor_cache.shape[2]),
                        mode='trilinear',
                        align_corners=False
                    ).squeeze(0)
                    if random.random() < 0.5:
                        for i in range(len(images_tensor)):
                            if i != 1:
                                images_tensor[i] = torch.cat([image_tensor_cache_resize, images_tensor[i]], dim=3)
                                images_tensor[i] = F.interpolate(
                                    images_tensor[i].unsqueeze(0),
                                    size=(1, round(images_tensor[i].shape[2] / 16) * 16, round(images_tensor[i].shape[3] / 16) * 16),
                                    mode='trilinear',
                                    align_corners=False
                                ).squeeze(0)
                                shot_caption[i] = "画面左侧：" + " " + self.shot_caption_cache + " " + "画面右侧：" + " " + shot_caption[i]
                        output_caption = "画面左侧：" + " " + self.shot_caption_cache + " " + "画面右侧：" + " " + output_caption
                    else:
                        for i in range(len(images_tensor)):
                            if i != 1:
                                images_tensor[i] = torch.cat([images_tensor[i], image_tensor_cache_resize], dim=3)
                                images_tensor[i] = F.interpolate(
                                    images_tensor[i].unsqueeze(0),
                                    size=(1, round(images_tensor[i].shape[2] / 16) * 16, round(images_tensor[i].shape[3] / 16) * 16),
                                    mode='trilinear',
                                    align_corners=False
                                ).squeeze(0)
                                shot_caption[i] = "画面左侧：" + " " + shot_caption[i] + " " + "画面右侧：" + " " + self.shot_caption_cache
                        output_caption = "画面左侧：" + " " + output_caption + " " + "画面右侧：" + " " + self.shot_caption_cache
                self.image_tensor_cache = images_tensor_ori[0].clone()
                self.shot_caption_cache = shot_caption_ori[0]
                ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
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
                else:
                    motion_videos, motion_type = images_tensor, None
                shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
            else:
                if self.image_tensor_cache is not None and self.shot_caption_cache is not None:
                    image_tensor_cache_resize = F.interpolate(
                        self.image_tensor_cache.unsqueeze(0),
                        size=(1, images_tensor[1].shape[2], self.image_tensor_cache.shape[3] * images_tensor[1].shape[2] // self.image_tensor_cache.shape[2]),
                        mode='trilinear',
                        align_corners=False
                    ).squeeze(0)
                    if random.random() < 0.5:
                        for i in range(len(images_tensor)):
                            if i != 1:
                                images_tensor[i] = torch.cat([image_tensor_cache_resize, images_tensor[i]], dim=3)
                                images_tensor[i] = F.interpolate(
                                    images_tensor[i].unsqueeze(0),
                                    size=(1, round(images_tensor[i].shape[2] / 16) * 16, round(images_tensor[i].shape[3] / 16) * 16),
                                    mode='trilinear',
                                    align_corners=False
                                ).squeeze(0)
                                shot_caption[i] = "画面左侧：" + " " + self.shot_caption_cache + " " + "画面右侧：" + " " + shot_caption[i]
                        output_caption = "画面左侧：" + " " + self.shot_caption_cache + " " + "画面右侧：" + " " + output_caption
                    else:
                        for i in range(len(images_tensor)):
                            if i != 1:
                                images_tensor[i] = torch.cat([images_tensor[i], image_tensor_cache_resize], dim=3)
                                images_tensor[i] = F.interpolate(
                                    images_tensor[i].unsqueeze(0),
                                    size=(1, round(images_tensor[i].shape[2] / 16) * 16, round(images_tensor[i].shape[3] / 16) * 16),
                                    mode='trilinear',
                                    align_corners=False
                                ).squeeze(0)
                                shot_caption[i] = "画面左侧：" + " " + shot_caption[i] + " " + "画面右侧：" + " " + self.shot_caption_cache
                        output_caption = "画面左侧：" + " " + output_caption + " " + "画面右侧：" + " " + self.shot_caption_cache
                self.image_tensor_cache = images_tensor_ori[1].clone()
                self.shot_caption_cache = shot_caption_ori[1]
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]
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
            movement_captions = motion_caption_for(motion_type)
            if movement_captions is not None:
                for idx, caption in enumerate(shot_caption):
                    if motion_videos[idx].shape[1] > 1:
                        shot_caption[idx] = caption + " " + rng.choice(movement_captions)

        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results
