"""Generic image / video editing dataset classes of FlowMimic.

These are the base general-editing datasets plus their repeat / mask / camera
variants: ``EditImageShotsDataset`` builds plain image-editing samples,
``EditImageShotsDatasetNf`` synthesizes a shared camera motion over the
reference and target, ``EditImageShotsDatasetTi`` is its mimic-latent alias,
``EditImageShotsDatasetT`` repeats still images into a single shot and
``EditImageShotsDatasetMask`` emits the mask / patch training configuration.
"""

from typing import Any, Callable, List, Literal, Optional

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger
from ..generators.base import WarpFieldGenerator
from ._motion_captions import motion_caption_for


class EditImageShotsDataset(ParquetDataset):
    """Build generic image-editing samples from the configured formatter."""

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

        results["online_caption"] = shot_caption
        results["num_items"] = img_count
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        results["task_id"] = task_id

        return results


class EditImageShotsDatasetNf(ParquetDataset):
    """Build video-editing samples by warping the reference and target with a shared camera motion."""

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

        items, edit_tags = self.formatter(data_dict, rng)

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

        results["online_caption"] = shot_caption
        results["num_items"] = img_count
        results["task_id"] = task_id
        return results


class EditImageShotsDatasetTi(ParquetDataset):
    """Build mimic-latent video-editing samples with a shared camera motion.

    Equivalent to ``EditImageShotsDatasetNf`` but annotates the camera-motion
    captions from the camera's point of view (zoom-in reads as "zooms out").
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
        items, edit_tags = self.formatter(data_dict, rng)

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
        if task_id == 1 and n_ref == 1 and edit_tags[1]:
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

        for idx, caption in enumerate(shot_caption):
            if motion_type == "pan_left" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头向左移动。", "The camera pans left."])
            elif motion_type == "pan_right" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头向右移动。", "The camera pans right."])
            elif motion_type == "pan_up" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头向上移动。", "The camera pans up."])
            elif motion_type == "pan_down" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头向下移动。", "The camera pans down."])
            elif motion_type == "pan_random" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头随机平移。", "The camera pans randomly."])
            elif motion_type == "zoom_in" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头后移。", "The camera zooms out."])
            elif motion_type == "zoom_out" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头前移。", "The camera zooms in."])
            elif motion_type == "zoom_random" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头随机前后移动。", "The camera zooms randomly."])
            elif motion_type == "anticlockwise_rotation" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头逆时钟旋转。", "The camera rotates anticlockwise."])
            elif motion_type == "clockwise_rotation" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头顺时针旋转。", "The camera rotates clockwise."])
            elif motion_type == "random_rotation" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头随机旋转。", "The camera rotates randomly."])
            elif motion_type == "stretch_global" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头全局拉伸。", "The camera stretches globally."])
            elif motion_type == "stretch_local" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头局部拉伸。", "The camera stretches locally."])
            elif motion_type == "elastic_motion" and motion_videos[idx].shape[1] > 1:
                shot_caption[idx] = caption + " " + rng.choice(["镜头弹性运动。", "The camera moves elastic."])

        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = img_count
        results["task_id"] = task_id
        return results


class EditImageShotsDatasetT(EditImageShotsDataset):
    """Repeat the reference / target images into a still single-shot video."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.n_repeat = kwargs.get("n_repeat", [13, 25, 37, 49, 61, 97, 121])
        self.MAX_FRAMES = 161

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        images_tensor = [item.image for item in items if isinstance(item, ImageItem)]
        img_count = len(images_tensor)
        n_ref = img_count - 1

        # each shot has a caption, n_shots = n_ref + 1
        # input caption
        shot_caption = [item for item in items[1 : 2 * n_ref : 2]]
        # last shot caption
        shot_caption.append(items[-2])

        postfix = ["镜头保持静止。", "Keep camera still. ", "静止图片", "Static image. "]
        results["online_caption_ori"] = shot_caption.copy()
        shot_caption = [cap + " " + rng.choice(postfix) for cap in shot_caption]

        clip_n_frames = []
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        if task_id == 1 and img_count == 2:
            num = rng.choice(self.n_repeat)
            repeat = [num for _ in images_tensor]
        else:
            repeat = [1 for _ in images_tensor]
        repeat_factor = min(self.MAX_FRAMES / sum(repeat), 1)
        repeat = [int(r * repeat_factor) // 4 * 4 + 1 for r in repeat]
        for i, (r, img, caption) in enumerate(zip(repeat, images_tensor, shot_caption)):
            images_tensor[i] = img.unsqueeze(1).repeat(repeats=(1, r, 1, 1))  # c,t,h,w
            clip_n_frames.append(r // 4 + 1)

        # fake latent
        latent_h = images_tensor[0].shape[2] // 16
        latent_w = images_tensor[0].shape[3] // 16
        latent = torch.empty((96, np.sum(clip_n_frames), latent_h, latent_w)).type(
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
        results["clip_n_frames"] = clip_n_frames
        results["online_caption"] = shot_caption
        results["text"] = ";".join(shot_caption)
        results["num_items"] = img_count
        results["task_id"] = task_id
        if task_id == 1:
            results["use_mimic_latent_edit_loss"] = True

        results["frames"] = images_tensor

        return results


class EditImageShotsDatasetMask(ParquetDataset):
    """Build mask / patch training samples over the formatter's image set."""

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
        self.mask_ratio = kwargs["dataset_cfg"]["mask_ratio"]
        self.min_max_movement = kwargs["dataset_cfg"]["min_max_movement"]
        self.min_max_patch_size = kwargs["dataset_cfg"]["min_max_patch_size"]
        self.min_max_sub_rect = kwargs["dataset_cfg"]["min_max_sub_rect"]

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

        items, edit_tags = self.formatter(data_dict, rng)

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
        results["mask"] = True
        results["mask_ratio"] = [self.mask_ratio[0], self.mask_ratio[1]]
        results["min_max_movement"] = [self.min_max_movement[0], self.min_max_movement[1]]
        results["min_max_patch_size"] = [self.min_max_patch_size[0], self.min_max_patch_size[1]]
        results["min_max_sub_rect"] = [self.min_max_sub_rect[0], self.min_max_sub_rect[1]]
        results["task"] = ["patch"] * n_ref
        results["online_caption"] = shot_caption
        results["num_items"] = img_count
        task_id = 1 if (edit_tags[0][:2] == [0, 1]) else 0
        results["task_id"] = task_id

        return results
