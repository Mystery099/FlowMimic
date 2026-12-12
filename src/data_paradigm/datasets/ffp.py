"""First-frame-propagation dataset variants."""

import json
import random
from typing import Any, Callable, List, Literal, Optional

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger
from ..generators.ffp import WarpFieldGenerator_first_frame_propagation
from ._motion_captions import motion_caption_for


class EditImageShotsDataset_first_frame_propagation(ParquetDataset):
    """Prepare image examples for the first-frame propagation family.

    Packages the formatter-provided editing pair and task captions as single-frame
    items; temporal propagation is constructed by the corresponding ``Nf`` variants.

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
                seed = int(
                    self.seed
                    + self.total_sample * sample_dataset_state.epoch
                    + self.num_rows_cu[self.shards.index(sample_dataset_state.shard)]
                    + sample_dataset_state.shard_offset
                    + 5
                ) % 2**32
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
            except Exception:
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

        latent_h = images_tensor[0].shape[-2] // 16
        latent_w = images_tensor[0].shape[-1] // 16
        latent = torch.empty((96, img_count, latent_h, latent_w)).type(torch.bfloat16)
        results["latent"] = rearrange(latent, "c f h w -> f h w c")
        results["fake_latent"] = True

        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)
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

        if n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


# First-frame-propagation dataset that inserts the edited first frame into the shot
# sequence for propagation to the other frames.
class EditImageShotsDatasetNf_first_frame_propagation_insert(ParquetDataset):
    """Synthesize first-frame propagation samples for insertion.

    Selects and, when needed, reverses the image pair to construct insertion
    supervision. In the propagation branch, ``WarpFieldGenerator_first_frame_propagation``
    produces source and target clips; the edited reference is copied from the target
    clip's first frame. The resulting conditioning order is source video, edited
    frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(random_seed=seed)

    def __iter__(self):
        seed = self.seed
        for data_dict in super().__iter__():
            sample_dataset_state = data_dict["dataset_state"]
            if self.seed is not None:
                seed = int(
                    self.seed
                    + self.total_sample * sample_dataset_state.epoch
                    + self.num_rows_cu[self.shards.index(sample_dataset_state.shard)]
                    + sample_dataset_state.shard_offset
                ) % 2**32
            try:
                rng = np.random.default_rng(seed)
                results = self.prepare_training_sample(data_dict, rng)
                results["uttid"] = data_dict["root_derived_from_uid"]
                results["dataset_state"] = sample_dataset_state
                results["fps"] = 0.0
                yield results
            except Exception:
                continue

    def prepare_training_sample(self, data_dict, rng):
        results = {}
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)
        images_tensor = [item.image.unsqueeze(1) for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)
        images_tensor_ori = images_tensor.copy()
        shot_caption_ori = shot_caption.copy()
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0

        background_keywords = ["放到", "放在", "放于", "处于", "出现", "置于", "融入", "加到"]
        is_insert = any(
            keyword in edit_caption.lower() for keyword in background_keywords
        ) or any(keyword in items[-2].lower() for keyword in background_keywords)
        is_motion = True
        if (
            "结合" in items[-2].lower()
            or "结合" in edit_caption.lower()
            or "组合" in items[-2].lower()
            or "组合" in edit_caption.lower()
            or "变为" in items[-2].lower()
            or "变为" in edit_caption.lower()
            or "替换" in items[-2].lower()
            or "替换" in edit_caption.lower()
            or "改为" in items[-2].lower()
            or "改为" in edit_caption.lower()
        ):
            is_motion = False

        if is_motion and n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set(
            [value.shape for value in images_tensor[:-1]]
        ):
            ref_image_index = [
                index
                for index, value in enumerate(images_tensor[:-1])
                if value.shape == images_tensor[-1].shape
            ]
            keywords = ["放到", "放在", "放于", "处于", "出现", "置于", "融入", "加到"]
            pos1 = edit_caption.lower().find("1")
            pos2 = edit_caption.lower().find("2")
            for keyword in keywords:
                if (
                    pos1 < pos2
                    and edit_caption.lower().find(keyword) < pos2
                    and edit_caption.lower().find(keyword) != -1
                ):
                    ref_image_index = -2
                    images_tensor = images_tensor[-1:] + images_tensor[1:2] + images_tensor[1:2]
                    shot_caption = [output_caption] + (
                        shot_caption[1:2] if random.random() < 0.9 else [""]
                    ) + shot_caption[1:2]
                    break
                elif (
                    pos1 > pos2
                    and edit_caption.lower().find(keyword) < pos1
                    and edit_caption.lower().find(keyword) != -1
                ):
                    ref_image_index = 0
                    images_tensor = images_tensor[-1:] + images_tensor[:1] + images_tensor[:1]
                    shot_caption = [output_caption] + (
                        shot_caption[:1] if random.random() < 0.9 else [""]
                    ) + shot_caption[:1]
                    break
                else:
                    is_insert = False

            for index, caption in enumerate(shot_caption):
                if (
                    "图1:" in caption.lower()
                    or "图2:" in caption.lower()
                    or "image1:" in caption.lower()
                    or "image2:" in caption.lower()
                ):
                    shot_caption[index] = ""

            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [motion_num_frames, 1, motion_num_frames]
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [
                int(value * num_motion_frames_factor) // 4 * 4 + 1
                for value in num_frames_lst
            ]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(
                images_tensor, num_frames_lst=num_frames_lst
            )
            motion_videos[1] = motion_videos[-1][:, :1].clone()
            if is_insert and len(set([value.shape[-2:] for value in motion_videos])) == 1:
                results["motion"] = True
            else:
                motion_videos, motion_type = images_tensor_ori, None
        else:
            motion_videos, motion_type = images_tensor_ori, None

        results["motion_type"] = motion_type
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

        edit_caption_lst = [
            "参考视频1和图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。",
            "参考视频1和图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
            "Edit the first frame of video1 based on the edit result in image2, and generate a complete video editing video that is consistent with image2.",
            "Edit the first frame of video1 based on the edit result in image2, and propagate the edit result to other frames of video1.",
        ]
        for index, caption in enumerate(shot_caption):
            # Paper: 3.2.caption-append
            motion_cap = motion_caption_for(motion_type)
            if motion_cap is not None and motion_videos[index].shape[1] > 1:
                shot_caption[index] = caption + " " + rng.choice(motion_cap)

        if "motion" in results:
            shot_caption[-1] = rng.choice(edit_caption_lst) + (
                shot_caption[-1] if random.random() < 0.9 else ""
            )
            results["online_caption"] = shot_caption
        else:
            results["online_caption"] = shot_caption_ori
        results["num_items"] = len(shot_caption)
        results["task_id"] = task_id
        return results



class EditImageShotsDataset_first_frame_propagation_ref_mul(ParquetDataset):
    """Prepare multi-reference image examples for first-frame propagation.

    Applies task-specific source/reference ordering and caption handling for
    multi-reference editing examples before any video synthesis.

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
                    if "background" not in json_list["custom_tags"][0] and "yuansutihuan" not in json_list["custom_tags"][0] and "style_multi" not in json_list["custom_tags"][0]:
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        # input captiond
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])
        results["text"] = ";".join(shot_caption)  # just for visualization

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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

        results["custom_tags"] = custom_tags[0]
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()
            if "yuansutihuan" in custom_tags[0] and is_replace:
                images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
                shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
                results["ref_image_index"] = 0
                if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                    results["is_insert"] = True
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
                shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
            elif custom_tags[0] == "background_multi":
                if random.random() < 0.5:
                    images_tensor[0], images_tensor[1] = images_tensor[1].clone(), images_tensor[0].clone()
                    shot_caption[0], shot_caption[1] = shot_caption[1], shot_caption[0]
                    results["ref_image_index"] = 0
                    if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                        results["is_insert"] = True
                        if random.random() < 0.9:
                            shot_caption[-1] = edit_caption + output_caption
                        else:
                            shot_caption[-1] = edit_caption
                    shot_caption = [cap.replace("1", "temp").replace("2", "1").replace("temp", "2") for cap in shot_caption]
                else:
                    results["ref_image_index"] = 0
                    if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                        results["is_insert"] = True
                        if random.random() < 0.9:
                            shot_caption[-1] = edit_caption + output_caption
                        else:
                            shot_caption[-1] = edit_caption
            elif custom_tags[0] == "style_multi":
                results["ref_image_index"] = 0
                if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                    results["is_insert"] = True
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
            else:
                results["ref_image_index"] = 0
                if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                    if random.random() < 0.9:
                        shot_caption[-1] = edit_caption + output_caption
                    else:
                        shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDatasetNf_first_frame_propagation_ref_mul(ParquetDataset):
    """Synthesize first-frame propagation samples for multi-reference edits.

    Selects the editable source among the supplied references and handles
    replacement, insertion, and style instructions. In the propagation branch,
    ``WarpFieldGenerator_first_frame_propagation`` produces source and target clips; the
    edited reference is copied from the target clip's first frame. The resulting
    conditioning order is source video, edited frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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
                    if "background" not in json_list["custom_tags"][0] and "yuansutihuan" not in json_list["custom_tags"][0] and "style_multi" not in json_list["custom_tags"][0]:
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        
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

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()
            if ("yuansutihuan" in custom_tags[0] and is_replace) or custom_tags[0] == "background_multi":
                images_tensor = images_tensor[1:2] + images_tensor[-1:] + images_tensor[-1:]
                shot_caption = shot_caption[1:2] + [output_caption] + [output_caption]
            elif custom_tags[0] == "style_multi":
                images_tensor = images_tensor[:1] + images_tensor[-1:] + images_tensor[-1:]
                shot_caption = shot_caption[:1] + [output_caption] + [output_caption]
            # if "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
            #     shot_caption[0] = ""
            if "图2:" in shot_caption[0].lower() or "image 2:" in shot_caption[0].lower() or "figure 2:" in shot_caption[0].lower() or "image2:" in shot_caption[0].lower() or "figure2:" in shot_caption[0].lower() or random.random() < 0.1:
                shot_caption[0] = ""
            edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
            
            edit_caption_s = rng.choice(edit_caption_lst)
            if "yuansutihuan" in custom_tags[0]:
                edit_caption_lst = ["替换图1的主体。",
                            "换掉图1的主体。",
                            "Replace the subject from image 1.",
                            ]
            elif custom_tags[0] == "background_multi":
                edit_caption_lst = ["把主体放到图1的场景中。",
                            "给图1的场景添加主体。",
                            "将主体放在图1的场景中。",
                            "Put the subject into the scene from image 1.",
                            "Place the subject into the scene from image 1.",
                            "Have the subject into the scene from image 1.",
                            ]
            else:
                edit_caption_lst = ["改变图1的风格。",
                            "修改图1的风格。",
                            "Modify the style of image 1.",
                            ]
            edit_caption = rng.choice(edit_caption_lst)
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
            motion_videos[1] = motion_videos[-1][:, :1].clone()
            if len(set([v.shape[-2:] for v in motion_videos])) == 1 and (custom_tags[0] == "background_multi" or ("yuansutihuan" in custom_tags[0] and is_replace) or custom_tags[0] == "style_multi"):  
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf_first_frame_propagation_deletion(ParquetDataset):
    """Synthesize first-frame propagation samples for deletion.

    Uses eligible deletion pairs or constructs colored-occluder removal examples;
    some branches add a moving rectangle. In the propagation branch,
    ``WarpFieldGenerator_first_frame_propagation`` produces source and target clips; the
    edited reference is copied from the target clip's first frame. The resulting
    conditioning order is source video, edited frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        
    def add_color(self, rng, video_frame, moving=False):
        C, F, H, W = video_frame.shape
        mask = torch.zeros(C, F, H, W)
        mask_type = "random_rectangle" if (not moving) else "moving_random_rectangle"
        if mask_type == "random_rectangle":
            width_len = rng.integers(W // 3, W * 3 // 4)
            height_len = rng.integers(H // 3, H * 3 // 4)
            start_x = rng.integers(0, min(W - width_len, W // 3))
            start_y = rng.integers(0, min(H - height_len, H // 3))
            mask[:, :, start_y:start_y+height_len, start_x:start_x+width_len] = 1
        elif mask_type == "moving_random_rectangle":
            width_len = rng.integers(W // 4, W // 2)
            height_len = rng.integers(H // 4, H // 2)
            speed_x = rng.uniform(-W / F, W / F)  
            speed_y = rng.uniform(-H / F, H / F)
            start_x = rng.integers(0, W - width_len)
            start_y = rng.integers(0, H - height_len)
            for frame_idx in range(F):
                current_x = int(start_x + frame_idx * speed_x)
                current_y = int(start_y + frame_idx * speed_y)
                current_x = max(0, min(current_x, W - width_len))
                current_y = max(0, min(current_y, H - height_len))
                mask[:, frame_idx, current_y:current_y+height_len, current_x:current_x+width_len] = 1
        color = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        ref_video_frame = video_frame * (1.0 - mask) + color * mask
        return ref_video_frame
    
    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        is_delete = True
        no_keywords = [
            "添加", "加上", "增加", "修改", "改变", "改为", "变为", "替换", "结合", "组合", "add", "change", "replace", "combine"
        ]

        edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
        edit_caption_s = rng.choice(edit_caption_lst)

        if any(kw in edit_caption.lower() for kw in no_keywords):
            is_delete = False
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]) and is_delete:
            if random.random() < 1.0:
                if "图1:" in shot_caption[0].lower() or "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
                    shot_caption[0] = ""
                # if "image 2:" in shot_caption[0].lower() or "figure 2:" in shot_caption[0].lower() or "image2:" in shot_caption[0].lower() or "figure2:" in shot_caption[0].lower() or random.random() < 0.1:
                #     shot_caption[0] = ""
                images_tensor = images_tensor[-1:] + images_tensor[:1] + images_tensor[:1]
                shot_caption = [output_caption] + shot_caption[:1] + shot_caption[:1]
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
                edit_caption = rng.choice(edit_caption_lst)
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + shot_caption[-1]
                else:
                    shot_caption[-1] = edit_caption
                shot_caption = shot_caption[:1] + (shot_caption[-1:] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + shot_caption[-1]]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [motion_num_frames, 1, motion_num_frames]
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                motion_videos[1] = motion_videos[-1][:, :1].clone()
                if len(set([v.shape[-2:] for v in motion_videos])) == 1:  
                    results["motion"] = True
                else:
                    motion_videos, motion_type = images_tensor, None
            else:
                if "图1:" in shot_caption[0].lower() or "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
                    shot_caption[0] = ""
                if "图2:" in shot_caption[0].lower() or "image 2:" in shot_caption[0].lower() or "figure 2:" in shot_caption[0].lower() or "image2:" in shot_caption[0].lower() or "figure2:" in shot_caption[0].lower() or random.random() < 0.1:
                    shot_caption[0] = ""
                images_tensor = images_tensor[-1:] + images_tensor[-1:] + images_tensor[-1:]
                shot_caption = [output_caption] + [output_caption] + [output_caption]
                add_black_before = random.random() < 0.5
                
                if add_black_before:
                    no_black_tensor = images_tensor[0].clone()
                    no_black_tensor_ori = (((no_black_tensor.clip(-1, 1) * 0.5 + 0.5) * 255))
                    black_tensor_ori = self.add_color(rng, no_black_tensor_ori)
                    black_tensor = black_tensor_ori.float() / 127.5 - 1.0
                    images_tensor[0] = black_tensor.clone()
                edit_caption_lst = ["移除图1主体前方的颜色块。",
                        "删除图1的主体前方的颜色块。",
                        "去除图1的主体前方的颜色块。",
                        "除去图1的主体前方的颜色块。",
                        "除掉图1的主体前方的颜色块。",
                        "消除图1的主体前方的颜色块。",
                        "消去图1的主体前方的颜色块。",
                        "删掉图1的主体前方的颜色块。",
                        "Remove the colorful block in front of the subject from image 1.",
                        "Delete the colorful block in front of the subject from image 1.",
                        ]
                edit_caption = rng.choice(edit_caption_lst)
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + shot_caption[-1]
                else:
                    shot_caption[-1] = edit_caption
                shot_caption = shot_caption[:1] + (shot_caption[-1:] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + shot_caption[-1]]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [motion_num_frames, 1, motion_num_frames]
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                motion_videos[1] = motion_videos[-1][:, :1].clone()

                if not add_black_before:
                    no_black_tensor = motion_videos[0].clone()
                    no_black_tensor_ori = (((no_black_tensor.clip(-1, 1) * 0.5 + 0.5) * 255))
                    black_tensor_ori = self.add_color(rng, no_black_tensor_ori, moving=True)
                    black_tensor = black_tensor_ori.float() / 127.5 - 1.0
                    motion_videos[0] = black_tensor.clone()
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf_first_frame_propagation_background(ParquetDataset):
    """Synthesize first-frame propagation samples for background replacement.

    Uses the edited target frame as visual conditioning for the requested background
    change. In the propagation branch, ``WarpFieldGenerator_first_frame_propagation``
    produces source and target clips; the edited reference is copied from the target
    clip's first frame. The resulting conditioning order is source video, edited
    frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
            
            edit_caption_s = rng.choice(edit_caption_lst)
            edit_caption_lst = ["替换图1的背景。",
                    "换掉图1的背景。",
                    "改变图1的背景。",
                    "Replace the background from image 1.",
                    "Modify the background from image 1.",
                    ]
            edit_caption = rng.choice(edit_caption_lst)
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + shot_caption[-1]
            else:
                shot_caption[-1] = edit_caption
            shot_caption = shot_caption[:1] + ([output_caption] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + output_caption]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [motion_num_frames, 1, motion_num_frames]
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf_first_frame_propagation_element_replace(ParquetDataset):
    """Synthesize first-frame propagation samples for element replacement.

    Uses an existing edit pair or constructs replacement supervision with
    differently colored regions. In the propagation branch,
    ``WarpFieldGenerator_first_frame_propagation`` produces source and target clips; the
    edited reference is copied from the target clip's first frame. The resulting
    conditioning order is source video, edited frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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
        
    def add_color(self, rng, video_frame):
        C, F, H, W = video_frame.shape
        
        mask1 = torch.zeros(C, F, H, W)
        color1 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width1 = rng.integers(W // 3, W * 3 // 4)
        height1 = rng.integers(H // 3, H * 3 // 4)
        start_x1 = rng.integers(0, min(W - width1, W // 3))
        start_y1 = rng.integers(0, min(H - height1, H // 3))
        mask1[:, :, start_y1:start_y1+height1, start_x1:start_x1+width1] = 1
        ref_video_frame1 = video_frame * (1.0 - mask1) + color1 * mask1
        mask2 = torch.zeros(C, F, H, W)
        color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        while torch.allclose(color1, color2, atol=0.2):
            color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width2 = rng.integers(max(W//4, width1//2), min(W*3//4, width1 * 2))
        height2 = rng.integers(max(H//4, height1//2), min(H*3//4, height1 * 2))
        
        offset_x = rng.integers(-width1//3, width1//3)
        offset_y = rng.integers(-height1//3, height1//3)
        start_x2 = max(0, min(W - width2, start_x1 + offset_x))
        start_y2 = max(0, min(H - height2, start_y1 + offset_y))

        mask2[:, :, start_y2:start_y2+height2, start_x2:start_x2+width2] = 1
        ref_video_frame2 = video_frame * (1.0 - mask2) + color2 * mask2
        
        return ref_video_frame1, ref_video_frame2

    def add_color_1(self, rng, video_frame):
        C, F, H, W = video_frame.shape
        mask1 = torch.zeros(C, F, H, W)
        color1 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width1 = rng.integers(W // 3, W * 3 // 4)
        height1 = rng.integers(H // 3, H * 3 // 4)
        start_x1 = rng.integers(0, min(W - width1, W // 3))
        start_y1 = rng.integers(0, min(H - height1, H // 3))
        mask1[:, :, start_y1:start_y1+height1, start_x1:start_x1+width1] = 1
        ref_video_frame1 = video_frame * (1.0 - mask1) + color1 * mask1
        mask2 = torch.zeros(C, F, H, W)
        color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        while torch.allclose(color1, color2, atol=0.2):
            color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        containment_type = rng.choice(['overlap', 'partial_overlap', 'no_overlap'], 
                                    p=[0.35, 0.35, 0.3]) 
        
        if containment_type == 'overlap':
            width2 = rng.integers(
                max(int(width1 * 0.3), 10),
                int(width1 * 0.7)
            )
            height2 = rng.integers(
                max(int(height1 * 0.3), 10),
                int(height1 * 0.7)
            )
            
            margin_x = max(5, (width1 - width2) // 4)
            margin_y = max(5, (height1 - height2) // 4)
            start_x2 = rng.integers(
                start_x1 + margin_x,
                start_x1 + width1 - width2 - margin_x
            )
            start_y2 = rng.integers(
                start_y1 + margin_y,
                start_y1 + height1 - height2 - margin_y
            )
        elif containment_type == 'partial_overlap':
            width2 = rng.integers(
                max(W//4, width1//2),
                min(W*3//4, width1 * 2)
            )
            height2 = rng.integers(
                max(H//4, height1//2),
                min(H*3//4, height1 * 2)
            )
            
            offset_x = rng.integers(-width1//3, width1//3)
            offset_y = rng.integers(-height1//3, height1//3)
            start_x2 = max(0, min(W - width2, start_x1 + offset_x))
            start_y2 = max(0, min(H - height2, start_y1 + offset_y))
            
        else:  
            width2 = rng.integers(W // 4, W // 2)
            height2 = rng.integers(H // 4, H // 2)
            # avoid_zones = [
            #     (start_x1 - width2, start_x1 + width1),
            #     (start_y1 - height2, start_y1 + height1)
            # ]
            # for attempt in range(10):
            #     start_x2 = rng.integers(0, W - width2)
            #     start_y2 = rng.integers(0, H - height2)
            #     x_overlap = not (start_x2 + width2 < start_x1 or start_x2 > start_x1 + width1)
            #     y_overlap = not (start_y2 + height2 < start_y1 or start_y2 > start_y1 + height1)
            #     if not (x_overlap and y_overlap):
            #         break  
            # else:
            #     if start_x1 < W // 2:
            #         start_x2 = rng.integers(start_x1 + width1 + 10, W - width2)
            #     else:
            #         start_x2 = rng.integers(0, start_x1 - width2 - 10)
            #     if start_y1 < H // 2:
            #         start_y2 = rng.integers(start_y1 + height1 + 10, H - height2)
            #     else:
            #         start_y2 = rng.integers(0, start_y1 - height2 - 10)
            available_space_x = W - width2
            available_space_y = H - height2
            for attempt in range(10):
                start_x2 = rng.integers(0, available_space_x)
                start_y2 = rng.integers(0, available_space_y)
                x_overlap = not (start_x2 + width2 < start_x1 or start_x2 > start_x1 + width1)
                y_overlap = not (start_y2 + height2 < start_y1 or start_y2 > start_y1 + height1)
                if not (x_overlap and y_overlap):
                    break
            else:
                min_distance = 10
                safe_left = max(0, start_x1 - width2 - min_distance)
                safe_right = min(available_space_x, start_x1 + width1 + min_distance)
                if safe_left > min_distance:
                    start_x2 = rng.integers(0, safe_left)
                elif safe_right < available_space_x - min_distance:
                    start_x2 = rng.integers(safe_right, available_space_x)
                else:
                    start_x2 = rng.integers(0, available_space_x)
                safe_top = max(0, start_y1 - height2 - min_distance)
                safe_bottom = min(available_space_y, start_y1 + height1 + min_distance)

                if safe_top > min_distance:
                    start_y2 = rng.integers(0, safe_top)
                elif safe_bottom < available_space_y - min_distance:
                    start_y2 = rng.integers(safe_bottom, available_space_y)
                else:
                    start_y2 = rng.integers(0, available_space_y)
        start_x2 = max(0, min(start_x2, W - width2))
        start_y2 = max(0, min(start_y2, H - height2))
        mask2[:, :, start_y2:start_y2+height2, start_x2:start_x2+width2] = 1
        ref_video_frame2 = video_frame * (1.0 - mask2) + color2 * mask2
        return ref_video_frame1, ref_video_frame2
    

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        if n_ref >= 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            if "element" in custom_tags[0]:
                images_tensor = images_tensor + images_tensor[-1:]
                shot_caption = shot_caption[:1] + [output_caption] + [output_caption]
                edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                                "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                                "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                                "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                                ]
                
                edit_caption_s = rng.choice(edit_caption_lst)
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + shot_caption[-1]
                else:
                    shot_caption[-1] = edit_caption
                shot_caption = shot_caption[:1] + (shot_caption[-1:] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + shot_caption[-1]]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [motion_num_frames, 1, motion_num_frames]
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                motion_videos[1] = motion_videos[-1][:, :1].clone()
                if len(set([v.shape[-2:] for v in motion_videos])) == 1:  
                    results["motion"] = True
                else:
                    motion_videos, motion_type = images_tensor, None
            elif "background" in custom_tags[0]:
                if "图1:" in shot_caption[0].lower() or "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
                    shot_caption[0] = ""
                if "图2:" in shot_caption[1].lower() or "image 2:" in shot_caption[1].lower() or "figure 2:" in shot_caption[1].lower() or "image2:" in shot_caption[1].lower() or "figure2:" in shot_caption[1].lower() or random.random() < 0.1:
                    shot_caption[1] = ""
                if random.random() < 0.5:
                    images_tensor = images_tensor[:1] + images_tensor[:1] + images_tensor[:1]
                    shot_caption = shot_caption[:1] + shot_caption[:1] + shot_caption[:1]
                else:
                    images_tensor = images_tensor[1:2] + images_tensor[1:2] + images_tensor[1:2]
                    shot_caption = shot_caption[1:2] + shot_caption[1:2] + shot_caption[1:2]
                no_black_tensor = images_tensor[0].clone()
                no_black_tensor_ori = (((no_black_tensor.clip(-1, 1) * 0.5 + 0.5) * 255))
                if rng.random() < 0.3:
                    color_one_tensor_ori, color_two_tensor_ori = self.add_color(rng, no_black_tensor_ori)
                else:
                    color_one_tensor_ori, color_two_tensor_ori = self.add_color_1(rng, no_black_tensor_ori)
                color_one_tensor = color_one_tensor_ori.float() / 127.5 - 1.0
                images_tensor[0] = color_one_tensor.clone()
                color_two_tensor = color_two_tensor_ori.float() / 127.5 - 1.0
                images_tensor[1] = color_two_tensor.clone()
                images_tensor[2] = color_two_tensor.clone()
                edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
                edit_caption_s = rng.choice(edit_caption_lst)
                edit_caption_lst = ["替换图1的颜色块。",
                    "换掉图1的颜色块。",
                    "Replace the colorful block from image 1.",
                    ]
                edit_caption = rng.choice(edit_caption_lst)
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + " " + shot_caption[-1]
                else:
                    shot_caption[-1] = edit_caption
                shot_caption = shot_caption[:1] + (shot_caption[-1:] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + shot_caption[-1]]
                motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
                num_frames_lst = [motion_num_frames, 1, motion_num_frames]
                num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
                num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
                motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
                motion_videos[1] = motion_videos[-1][:, :1].clone()
                if len(set([v.shape[-2:] for v in motion_videos])) == 1:  
                    results["motion"] = True
                else:
                    motion_videos, motion_type = images_tensor, None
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf_first_frame_propagation_id_replace(ParquetDataset):
    """Synthesize first-frame propagation samples for identity replacement.

    Reorders source and target candidates to propagate identity changes from the
    edited-frame reference. In the propagation branch,
    ``WarpFieldGenerator_first_frame_propagation`` produces source and target clips; the
    edited reference is copied from the target clip's first frame. The resulting
    conditioning order is source video, edited frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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
                    if "yuansutihuan" not in json_list["custom_tags"][0]:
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        
    def add_color(self, rng, video_frame):
        C, F, H, W = video_frame.shape
        
        mask1 = torch.zeros(C, F, H, W)
        color1 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width1 = rng.integers(W // 3, W * 3 // 4)
        height1 = rng.integers(H // 3, H * 3 // 4)
        start_x1 = rng.integers(0, min(W - width1, W // 3))
        start_y1 = rng.integers(0, min(H - height1, H // 3))
        mask1[:, :, start_y1:start_y1+height1, start_x1:start_x1+width1] = 1
        ref_video_frame1 = video_frame * (1.0 - mask1) + color1 * mask1
        mask2 = torch.zeros(C, F, H, W)
        color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        while torch.allclose(color1, color2, atol=0.2):
            color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width2 = rng.integers(max(W//4, width1//2), min(W*3//4, width1 * 2))
        height2 = rng.integers(max(H//4, height1//2), min(H*3//4, height1 * 2))
        
        offset_x = rng.integers(-width1//3, width1//3)
        offset_y = rng.integers(-height1//3, height1//3)
        start_x2 = max(0, min(W - width2, start_x1 + offset_x))
        start_y2 = max(0, min(H - height2, start_y1 + offset_y))

        mask2[:, :, start_y2:start_y2+height2, start_x2:start_x2+width2] = 1
        ref_video_frame2 = video_frame * (1.0 - mask2) + color2 * mask2
        
        return ref_video_frame1, ref_video_frame2
    
    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()
            if ("yuansutihuan" in custom_tags[0] and is_replace):
                images_tensor = images_tensor[1:2] + images_tensor[-1:] + images_tensor[-1:]
                shot_caption = shot_caption[1:2] + [output_caption] + [output_caption]
            if "图1:" in shot_caption[0].lower() or "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
                shot_caption[0] = ""
            # if "image 2:" in shot_caption[0].lower() or "figure 2:" in shot_caption[0].lower() or "image2:" in shot_caption[0].lower() or "figure2:" in shot_caption[0].lower() or random.random() < 0.1:
            #     shot_caption[0] = ""
            edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
            
            edit_caption_s = rng.choice(edit_caption_lst)
            edit_caption_lst = ["替换图1的主体。",
                            "换掉图1的主体。",
                            "Replace the subject from image 1.",
                            ]
            edit_caption = rng.choice(edit_caption_lst)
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
            motion_videos[1] = motion_videos[-1][:, :1].clone()
            if len(set([v.shape[-2:] for v in motion_videos])) == 1 and "yuansutihuan" in custom_tags[0] and is_replace:  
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf_first_frame_propagation_deletion_small(ParquetDataset):
    """Synthesize first-frame propagation samples for small-object deletion.

    Checks the deletion instruction before assembling the source clip and
    edited-frame reference. In the propagation branch,
    ``WarpFieldGenerator_first_frame_propagation`` produces source and target clips; the
    edited reference is copied from the target clip's first frame. The resulting
    conditioning order is source video, edited frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        
    def add_color(self, rng, video_frame):
        C, F, H, W = video_frame.shape
        
        mask1 = torch.zeros(C, F, H, W)
        color1 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width1 = rng.integers(W // 3, W * 3 // 4)
        height1 = rng.integers(H // 3, H * 3 // 4)
        start_x1 = rng.integers(0, min(W - width1, W // 3))
        start_y1 = rng.integers(0, min(H - height1, H // 3))
        mask1[:, :, start_y1:start_y1+height1, start_x1:start_x1+width1] = 1
        ref_video_frame1 = video_frame * (1.0 - mask1) + color1 * mask1
        mask2 = torch.zeros(C, F, H, W)
        color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        while torch.allclose(color1, color2, atol=0.2):
            color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width2 = rng.integers(max(W//4, width1//2), min(W*3//4, width1 * 2))
        height2 = rng.integers(max(H//4, height1//2), min(H*3//4, height1 * 2))
        
        offset_x = rng.integers(-width1//3, width1//3)
        offset_y = rng.integers(-height1//3, height1//3)
        start_x2 = max(0, min(W - width2, start_x1 + offset_x))
        start_y2 = max(0, min(H - height2, start_y1 + offset_y))

        mask2[:, :, start_y2:start_y2+height2, start_x2:start_x2+width2] = 1
        ref_video_frame2 = video_frame * (1.0 - mask2) + color2 * mask2
        
        return ref_video_frame1, ref_video_frame2
    
    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        if is_delete and n_ref >= 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            images_tensor = images_tensor + images_tensor[-1:]
            shot_caption = shot_caption[:1] + [output_caption] + [output_caption]
            edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
            
            edit_caption_s = rng.choice(edit_caption_lst)
            if random.random() < 0.9:
                shot_caption[-1] = edit_caption + " " + shot_caption[-1]
            else:
                shot_caption[-1] = edit_caption
            shot_caption = shot_caption[:1] + (shot_caption[-1:] if random.random() < 0.9 else [""]) + [edit_caption_s + " " + shot_caption[-1]]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [motion_num_frames, 1, motion_num_frames]
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf_first_frame_propagation_id_insert(ParquetDataset):
    """Synthesize first-frame propagation samples for identity insertion.

    Selects the insertion source and duplicated target to form edited-frame-guided
    identity insertion. In the propagation branch,
    ``WarpFieldGenerator_first_frame_propagation`` produces source and target clips; the
    edited reference is copied from the target clip's first frame. The resulting
    conditioning order is source video, edited frame, target video.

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
        self.motion_generator = WarpFieldGenerator_first_frame_propagation(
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

    def is_non_training_root_node(self, root_node, list_length=1):
        element_dtype_array = root_node["element_dtype_array"]
        contain_txt = "text" in element_dtype_array
        return contain_txt and list_length > 1 and root_node["batch_from_str"] == "origin"
        
    def add_color(self, rng, video_frame):
        C, F, H, W = video_frame.shape
        
        mask1 = torch.zeros(C, F, H, W)
        color1 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width1 = rng.integers(W // 3, W * 3 // 4)
        height1 = rng.integers(H // 3, H * 3 // 4)
        start_x1 = rng.integers(0, min(W - width1, W // 3))
        start_y1 = rng.integers(0, min(H - height1, H // 3))
        mask1[:, :, start_y1:start_y1+height1, start_x1:start_x1+width1] = 1
        ref_video_frame1 = video_frame * (1.0 - mask1) + color1 * mask1
        mask2 = torch.zeros(C, F, H, W)
        color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        while torch.allclose(color1, color2, atol=0.2):
            color2 = (torch.rand(C, 1, 1, 1).clip(-1, 1) * 0.5 + 0.5) * 255
        width2 = rng.integers(max(W//4, width1//2), min(W*3//4, width1 * 2))
        height2 = rng.integers(max(H//4, height1//2), min(H*3//4, height1 * 2))
        
        offset_x = rng.integers(-width1//3, width1//3)
        offset_y = rng.integers(-height1//3, height1//3)
        start_x2 = max(0, min(W - width2, start_x1 + offset_x))
        start_y2 = max(0, min(H - height2, start_y1 + offset_y))

        mask2[:, :, start_y2:start_y2+height2, start_x2:start_x2+width2] = 1
        ref_video_frame2 = video_frame * (1.0 - mask2) + color2 * mask2
        
        return ref_video_frame1, ref_video_frame2
    
    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, img2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are unified into the c,t,h,w layout; here it is still c,h,w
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
        if n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            if custom_tags[0] == "background_multi":
                images_tensor = images_tensor[1:2] + images_tensor[-1:] + images_tensor[-1:]
                shot_caption = shot_caption[1:2] + [output_caption] + [output_caption]
            # if "image 1:" in shot_caption[0].lower() or "figure 1:" in shot_caption[0].lower() or "image1:" in shot_caption[0].lower() or "figure1:" in shot_caption[0].lower() or random.random() < 0.1:
            #     shot_caption[0] = ""
            if "图2:" in shot_caption[0].lower() or "image 2:" in shot_caption[0].lower() or "figure 2:" in shot_caption[0].lower() or "image2:" in shot_caption[0].lower() or "figure2:" in shot_caption[0].lower() or random.random() < 0.1:
                shot_caption[0] = ""
            edit_caption_lst = ["参考图2里对视频1首帧的编辑结果，生成对视频1进行完整编辑得到的视频，保持和图2连贯。", 
                            "参考图2里对视频1首帧的编辑结果，将对首帧的编辑结果传递给视频1的其他帧。",
                            "Edit video 1 based on the edited first frame result in image 2, and generate a complete edited video that is consistent with image 2.",
                            "Edit video 1 based on the edited first frame result in image 2, and propagate the edited result to other frames of video 1."
                            ]
            
            edit_caption_s = rng.choice(edit_caption_lst)
            edit_caption_lst = ["把主体放到图1的场景中。",
                        "给图1的场景添加主体。",
                        "将主体放在图1的场景中。",
                        "Put the subject into the scene from image 1.",
                        "Place the subject into the scene from image 1.",
                        "Have the subject into the scene from image 1.",
                        ]
            edit_caption = rng.choice(edit_caption_lst)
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
            motion_videos[1] = motion_videos[-1][:, :1].clone()
            if len(set([v.shape[-2:] for v in motion_videos])) == 1 and custom_tags[0] == "background_multi":  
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

        estimate_token_len = [len(cap) // 2 for cap in shot_caption]  # rough heuristic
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
        results["task_id"] = task_id

        return results
