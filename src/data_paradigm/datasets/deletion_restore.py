"""FlowMimic ID Deletion / restoration data-paradigm dataset classes (IO plumbing trimmed).

These classes cover the ID Deletion / photo-restoration / colourisation task
family: ``*_id_deletion`` performs ID Deletion, ``*_restore`` repairs a degraded
photo and ``*_colorize`` turns a black-and-white photo back into colour. Their
``Nf_*`` counterparts do the same while additionally generating a video editing
sample with the pixel-pair temporal warped flow field via
``WarpFieldGenerator_ref_sin``. Each class shows how a motion generator is configured
and invoked and how the per-shot images, captions and fake latents/embeddings
are assembled into a training sample.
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
from ._motion_captions import motion_caption_for

class EditImageShotsDataset_id_deletion(ParquetDataset):
    """Build image-editing samples for object deletion.

    Recognizes deletion instructions and eligible source captions before marking the
    paired example for local editing.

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
                    if "custom_tags" in json_list:
                        if "yuansuzengshan" not in json_list["custom_tags"][0]:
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
        # images are also unified to the c,t,h,w form; here they are still c,h,w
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # just a rough guess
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
    
        is_delete = False
        background_keywords = [
            "拿掉", "删除", "删掉", "移除", "移去", "删去", "去掉", "去除", "除去", "除掉", "消除", "消去", "delete", "remove", 
        ]
        if any(kw in edit_caption.lower() for kw in background_keywords):
            is_delete = True
        

        no_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "place", "add", "change", "replace"
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_delete = False
        if is_delete and shot_caption[0] != "" and n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + output_caption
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
    

class EditImageShotsDataset_restore(ParquetDataset):
    """Build image-editing samples for image restoration.

    Preserves the formatter-provided degraded-source/restored-target pair and its
    restoration instruction.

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
        # images are also unified to the c,t,h,w form; here they are still c,h,w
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # just a rough guess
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
    
        if n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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

class EditImageShotsDataset_colorize(ParquetDataset):
    """Build image-editing samples for colorization.

    Clones the source as the color target and converts the input to three-channel
    grayscale; the original edited target is replaced.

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
        # images are also unified to the c,t,h,w form; here they are still c,h,w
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # just a rough guess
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
        results["is_insert"] = True
        images_tensor[-1] = images_tensor[0].clone()
        images_tensor[0] = self.convert_to_black_white(images_tensor[0])
        images_tensor = images_tensor[:1] + images_tensor[-1:]
        shot_caption[-1] = shot_caption[0]
        shot_caption = shot_caption[:1] + shot_caption[-1:]
        edit_caption_lst = [
            "给图1添加合适的颜色。",
            "给图1上色。",
            "让图1从黑白照片变成彩色照片。",
            "Colorize image 1.",
            "Add appropriate colors to image 1.",
            "Change image 1 from a black and white photo to a color photo."
        ]
        edit_caption_s = rng.choice(edit_caption_lst)
        if random.random() < 0.1:
            shot_caption[0] = ""
        if random.random() < 0.9:
            shot_caption[-1] = edit_caption_s + " " + shot_caption[-1]
        else:
            shot_caption[-1] = edit_caption_s 
        
        results["frames"] = images_tensor
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        return results

class EditImageShotsDatasetNf_id_deletion(ParquetDataset):
    """Synthesize video-editing samples for object deletion.

    Recognizes deletion instructions and eligible source captions before marking the
    paired example for local editing. Applies sampled motion to the eligible
    source-target pair and adds motion descriptions to the captions.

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
        # arguments to pass: formatter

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
                        if "yuansuzengshan" not in json_list["custom_tags"][0]:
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
        # images are also unified to the c,t,h,w form; here they are still c,h,w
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
        is_delete = False
        background_keywords = [
            "拿掉", "删除", "删掉", "移除", "移去", "删去", "去掉", "去除", "除去", "除掉", "消除", "消去", "delete", "remove", 
        ]
        if any(kw in edit_caption.lower() for kw in background_keywords):
            is_delete = True
        

        no_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "place", "add", "change", "replace"
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_delete = False
        if is_delete and shot_caption[0] != "" and n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + output_caption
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # just a rough guess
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

class EditImageShotsDatasetNf_restore(ParquetDataset):
    """Synthesize video-editing samples for image restoration.

    Preserves the formatter-provided degraded-source/restored-target pair and its
    restoration instruction. Applies sampled motion to the eligible source-target
    pair and adds motion descriptions to the captions.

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
        # arguments to pass: formatter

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
        # images are also unified to the c,t,h,w form; here they are still c,h,w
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
        if n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # just a rough guess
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

class EditImageShotsDatasetNf_colorize(ParquetDataset):
    """Synthesize video-editing samples for colorization.

    Clones the source as the color target and converts the input to three-channel
    grayscale; the original edited target is replaced. Applies sampled motion to the
    eligible source-target pair and adds motion descriptions to the captions.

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
        # arguments to pass: formatter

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
        # images are also unified to the c,t,h,w form; here they are still c,h,w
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
        images_tensor[-1] = images_tensor[0].clone()
        images_tensor[0] = self.convert_to_black_white(images_tensor[0])
        images_tensor = images_tensor[:1] + images_tensor[-1:]
        shot_caption[-1] = shot_caption[0]
        shot_caption = shot_caption[:1] + shot_caption[-1:]
        motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
        num_frames_lst = [1] * len(images_tensor)
        results["ref_image_index"] = 0
        num_frames_lst[0] = motion_num_frames
        num_frames_lst[-1] = motion_num_frames
        num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
        num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
        motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
        results["motion"] = True
        edit_caption_lst = [
            "给图1添加合适的颜色。",
            "给图1上色。",
            "让图1从黑白照片变成彩色照片。",
            "Colorize image 1.",
            "Add appropriate colors to image 1.",
            "Change image 1 from a black and white photo to a color photo."
        ]
        edit_caption_s = rng.choice(edit_caption_lst)
        if random.random() < 0.1:
            shot_caption[0] = ""
        if random.random() < 0.9:
            shot_caption[-1] = edit_caption_s + " " + shot_caption[-1]
        else:
            shot_caption[-1] = edit_caption_s 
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # just a rough guess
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


class EditImageShotsDataset_id_deletion_background(ParquetDataset):
    """Build image-editing samples that delete the subject and keep the background."""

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
        results["task_id"] = 1

        edit_caption_lst = ["移除图1的主体。",
                            "删除图1的主体。",
                            "去除图1的主体。",
                            "除去图1的主体。",
                            "除掉图1的主体。",
                            "消除图1的主体。",
                            "消去图1的主体。",
                            "删掉图1的主体。",
                            "Remove the subject from image 1.",
                            "Delete the subject from image 1.",
                            ]
        is_delete = True
        no_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "结合", "组合", "add", "change", "replace", "combine"
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_delete = False
        if is_delete and n_ref == 2 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                images_tensor = images_tensor[-1:] + images_tensor[:1]
                if "图1" in shot_caption[0].lower() or "image1" in shot_caption[0].lower() or "image 1" in shot_caption[0].lower():
                    shot_caption[0] = ""
                shot_caption = [output_caption] + shot_caption[:1]
                results["is_insert"] = True
                edit_caption = rng.choice(edit_caption_lst)
                if random.random() < 0.1:
                    shot_caption[0] = ""
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + shot_caption[-1]
                else:
                    shot_caption[-1] = edit_caption
        results["frames"] = images_tensor
        results["online_caption"] = shot_caption
        results["num_items"] = len(images_tensor)
        return results


class EditImageShotsDatasetNf_id_deletion_background(ParquetDataset):
    """Build video-editing samples that delete the subject and keep the background."""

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

        edit_caption_lst = ["移除图1的主体。",
                        "删除图1的主体。",
                        "去除图1的主体。",
                        "除去图1的主体。",
                        "除掉图1的主体。",
                        "消除图1的主体。",
                        "消去图1的主体。",
                        "删掉图1的主体。",
                        "Remove the subject from image 1.",
                        "Delete the subject from image 1.",
                        ]
        is_delete = True
        no_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "结合", "组合", "add", "change", "replace", "combine"
        ]

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_delete = False
        if is_delete and n_ref == 2 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                images_tensor = images_tensor[-1:] + images_tensor[:1]
                if "图1" in shot_caption[0].lower() or "image1" in shot_caption[0].lower() or "image 1" in shot_caption[0].lower():
                    shot_caption[0] = ""
                shot_caption = [output_caption] + shot_caption[:1]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [1] * len(images_tensor)
                num_frames_lst[0] = motion_num_frames
                num_frames_lst[-1] = motion_num_frames
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                if motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                    results["motion"] = True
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
