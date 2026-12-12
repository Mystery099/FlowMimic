"""Dataset classes of the FlowMimic ref_sin data paradigm (IO plumbing trimmed).

These classes show how ``WarpFieldGenerator_ref_sin`` is configured and invoked inside
the data pipeline: image items are parsed, a motion video is generated online,
and the resulting video pair plus captions is assembled into a training sample.
"""

from typing import Any, Callable, List, Literal, Optional
import random
import json

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger

from ..generators.ref_sin import WarpFieldGenerator_ref_sin
from ..generators.id_replace import WarpFieldGenerator_id_replace
from ._motion_captions import motion_caption_for

class EditImageShotsDataset_ref_sin(ParquetDataset):
    """Build single-reference image-editing samples.

    Consumes the formatter's source-target pair and edit captions. Applies
    task-specific caption dropout and marks eligible same-shape pairs with the
    selected source reference.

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
                        "weizhi", "beijin", "background" # "light"
                    ]
                    if (
                        any(any(keyword in _ for _ in json_list["custom_tags"]) for keyword in keywords)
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

        # Returns: 
        # [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Per-image shapes may differ; each image is kept as [c, 1, h, w].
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough estimate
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
        # is_replace = "replace" in edit_caption.lower()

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


class EditImageShotsDatasetNf_ref_sin(ParquetDataset):
    """Warp single-reference editing pairs into video samples.

    Consumes the formatter's source-target pair and edit captions. Uses
    ``WarpFieldGenerator_ref_sin`` to synthesize corresponding motion clips and retains
    original captions in ``online_caption_ori`` for mimicry supervision.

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
                        "weizhi", "beijin", "background" # "light"
                    ]
                    if (
                        any(any(keyword in _ for _ in json_list["custom_tags"]) for keyword in keywords)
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

        # Returns: 
        # [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Per-image shapes may differ; each image is kept as [c, 1, h, w].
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough estimate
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


class EditImageShotsDataset_sin_ref(ParquetDataset):
    """Build single-reference image-editing samples (sin_ref family)."""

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
                #     keywords = ["weizhi", "beijin", "background"]
                #     if any(any(keyword in _ for _ in json_list["custom_tags"]) for keyword in keywords):
                #         continue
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
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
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


class EditImageShotsDatasetNf_sin_ref(ParquetDataset):
    """Build single-reference video-editing samples (sin_ref family) with shared camera motion."""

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
                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     keywords = ["caizhi", "clothes", "material"]
                #     if all(keyword not in json_list["custom_tags"][0] for keyword in keywords):
                #         continue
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
        if "watermark" in custom_tags[0]:
            images_tensor[0], images_tensor[1] = images_tensor[1], images_tensor[0]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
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
        results["custom_tags"] = custom_tags
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results


class EditImageShotsDataset_sin_ref_replace(ParquetDataset):
    """Build single-reference image-editing samples for the sin_ref_replace task."""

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
                #     keywords = ["element"]
                #     if all(keyword not in json_list["custom_tags"][0] for keyword in keywords):
                #         continue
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


class EditImageShotsDatasetNf_sin_ref_replace(ParquetDataset):
    """Build single-reference video-editing samples for the sin_ref_replace task."""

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

                # if "interleave_meta_list" in data_dict:
                #     json_total_list = data_dict["interleave_meta_list"]
                #     first_node = json.loads(json_total_list[0])
                #     if self.is_non_training_root_node(first_node, len(json_total_list)):
                #         json_total_list = json_total_list[1:]
                #     json_list = json.loads(json_total_list[0])
                #     keywords = ["element"]
                #     if all(keyword not in json_list["custom_tags"][0] for keyword in keywords):
                #         continue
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

        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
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
        results["custom_tags"] = custom_tags
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results
