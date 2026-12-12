"""Dataset classes of the FlowMimic ``dedistortion`` data paradigm (IO plumbing trimmed).

These are the FlowMimic "dedistortion" (observational-perspective distortion
removal) data-paradigm dataset classes from the paper's appendix C.10
("Dedistortion Task"), plus their camera-motion counterpart. They show how the
``WarpFieldGenerator_dedistore`` motion generator is configured and invoked and how the
paired "distorted -> restored" samples, captions and fake latents/embeddings are
assembled.
"""

from typing import Any, Callable, List, Literal, Optional
import random

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger
from ._motion_captions import motion_caption_for

from ..generators.dedistortion import WarpFieldGenerator_dedistore


# C.10 · Additional Editing Tasks — Dedistortion Task (image-level dedistortion sample) · related: src/data_paradigm/generators/dedistortion.py
class EditImageShotsDataset_dedistore(ParquetDataset):
    """Build image pairs for distortion removal.

    Uses ``WarpFieldGenerator_dedistore`` to construct the distorted input from the source
    image; the target preserves the corresponding undistorted content. The image
    branch takes one frame from an elastic warp.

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
        self.motion_generator_dedistore = WarpFieldGenerator_dedistore(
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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        results["is_insert"] = True
       
        images_tensor = images_tensor[:1] + images_tensor[-1:]
        shot_caption = shot_caption[:1] + shot_caption[:1]
        edit_caption_lst = [
            "去除图1的扭曲透视效果。",
            "去除图1画面的扭曲透视。",
            "让图1的画面恢复正常。",
            "改善图1的画面质量。",
            "Remove the distortion from image 1.",
            "Decrease the distortion of image 1.",
            "Restore the image quality of image 1.",
            "Improve the image quality of image 1."
        ]
        edit_caption = rng.choice(edit_caption_lst)
        motion_videos, motion_type = self.motion_generator_dedistore.generate_motion_videos(images_tensor[:1], num_frames_lst=[1])
        images_tensor = [motion_videos[0], images_tensor[0]]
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


# C.10 · Additional Editing Tasks — Dedistortion Task (camera-motion dedistortion sample) · related: src/data_paradigm/generators/dedistortion.py
class EditImageShotsDatasetNf_dedistore(ParquetDataset):
    """Synthesize video pairs for distortion removal.

    Uses ``WarpFieldGenerator_dedistore`` to construct the distorted input from the source
    image; the target preserves the corresponding undistorted content. Combined
    motion modes add elastic displacement to the first clip while retaining the base
    trajectory for the target.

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
        self.motion_generator = WarpFieldGenerator_dedistore(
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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        edit_caption_lst = [
            "去除图1的扭曲透视效果。",
            "去除图1画面的扭曲透视。",
            "让图1的画面恢复正常。",
            "改善图1的画面质量。",
            "Remove the distortion from image 1.",
            "Decrease the distortion of image 1.",
            "Restore the image quality of image 1.",
            "Improve the image quality of image 1."
        ]
        images_tensor = images_tensor[:1] + images_tensor[:1]
        edit_caption = rng.choice(edit_caption_lst)
        shot_caption = shot_caption[:1] + shot_caption[:1]
        motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
        results["ref_image_index"] = 0
        num_frames_lst = [motion_num_frames, motion_num_frames]
        num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
        num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
        motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
        results["motion"] = True
        if random.random() < 0.1:
            shot_caption[0] = ""
        if random.random() < 0.9:
            shot_caption[-1] = edit_caption + " " + shot_caption[-1]
        else:
            shot_caption[-1] = edit_caption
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
                motion_cap = motion_caption_for(motion_type, extended=False)
                if motion_cap is not None and motion_videos[idx].shape[1] > 1:
                    shot_caption[idx] = caption + " " + rng.choice(motion_cap)

        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results
