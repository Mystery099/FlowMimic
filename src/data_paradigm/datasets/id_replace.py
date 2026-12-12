"""Dataset classes of the FlowMimic ``id_replace`` (ID Replacement) data paradigm (IO plumbing trimmed).

These are the FlowMimic "ID Replacement" (id_replace) data-paradigm dataset
classes -- replacement, cloth, face, head, texture, colour-tone, lighting and
stylization variants, plus their ``Nf_*`` video editing counterparts generated
with the pixel-pair temporal warped flow field; they show how a motion
generator is configured and invoked and how samples/captions are assembled.
"""

from typing import Any, Callable, List, Literal, Optional
import random
import json

import numpy as np
import torch
from einops import rearrange
from torch import nn

from .._base import EDIT_FORMATTER_TYPES, ImageItem, ParquetDataset, get_logger

from ..generators.id_replace import WarpFieldGenerator_id_replace
from ..generators.id_replace_cloth import WarpFieldGenerator_id_replace_cloth
from ..generators.ref_sin import WarpFieldGenerator_ref_sin
from ._motion_captions import motion_caption_for


class EditImageShotsDataset_stylization(ParquetDataset):
    """Build image-editing samples for global stylization.

    Uses an eligible single-reference pair; the edit instruction describes the
    overall style change.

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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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

        if n_ref == 1 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDataset_id_replace_stylization(ParquetDataset):
    """Build image-editing samples for reference-guided style transfer.

    Uses multiple references, retaining auxiliary style images alongside the
    selected source and edited target.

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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        results["custom_tags"] = custom_tags[0]
        return results


class EditImageShotsDataset_id_replace_texture(ParquetDataset):
    """Build image-editing samples for reference-guided texture replacement.

    Uses multiple references to condition texture changes on the selected source
    image.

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
                        if "texture" not in json_list["custom_tags"][0]:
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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        # is_replace = "replace" in edit_caption.lower()

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDataset_id_replace(ParquetDataset):
    """Build image-editing samples for identity replacement.

    For eligible two-reference replacement examples, reorders references so the
    source to edit occupies the designated slot.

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

    def prepare_training_sample(self, data_dict, rng):
        results = {}

        # Returns: [img1, img1_txt, img2, imt2_txt, ..., (edit_caption+output_txt), output_img]
        items, edit_tags, edit_caption, output_caption, custom_tags = self.formatter(data_dict, rng)

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()

        if is_replace and n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        return results


class EditImageShotsDataset_id_replace_cloth(ParquetDataset):
    """Build image-editing samples for clothing replacement.

    Handles clothing-reference examples, including additional garment references;
    its eligibility check allows up to five references.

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
                        if "cloth" not in json_list["custom_tags"][0]:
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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        # is_replace = "replace" in edit_caption.lower()

        if n_ref > 1 and n_ref <= 5 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDataset_id_replace_face(ParquetDataset):
    """Build image-editing samples for face replacement.

    Keeps auxiliary identity references and uses the selected source-target pair for
    face-edit supervision.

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
                        if "huanlian" not in json_list["custom_tags"][0]:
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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        # is_replace = "replace" in edit_caption.lower()

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDataset_id_replace_head(ParquetDataset):
    """Build image-editing samples for head replacement.

    Reorders eligible references before constructing the head-replacement
    instruction and target conditioning.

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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        # is_replace = "replace" in edit_caption.lower()

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        return results


class EditImageShotsDataset_id_replace_color_tone(ParquetDataset):
    """Build image-editing samples for reference-guided color-tone transfer.

    Uses multiple references to condition the color-tone edit of the selected
    source.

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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        # is_replace = "replace" in edit_caption.lower()

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDataset_lighting(ParquetDataset):
    """Build image-editing samples for lighting edits.

    Uses an eligible single-reference pair with matching source-target shapes for
    the lighting instruction.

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
                        if "light" not in json_list["custom_tags"][0]:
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

        # Each image may have a different shape
        # Images are also normalized to the c,t,h,w form; here it is still c,h,w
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
        # is_replace = "replace" in edit_caption.lower()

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


class EditImageShotsDatasetNf_id_replace_cloth(ParquetDataset):
    """Synthesize video-editing samples for clothing replacement.

    Handles clothing-reference examples, including additional garment references;
    its eligibility check allows up to five references. The configured
    ``WarpFieldGenerator_id_replace_cloth`` warps the selected source and target; auxiliary
    reference images can remain single-frame items.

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
        self.motion_generator = WarpFieldGenerator_id_replace_cloth(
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
                        if "cloth" not in json_list["custom_tags"][0]:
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
        # is_replace = "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 5 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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


class EditImageShotsDatasetNf_id_replace(ParquetDataset):
    """Synthesize video-editing samples for identity replacement.

    For eligible two-reference replacement examples, reorders references so the
    source to edit occupies the designated slot. The configured
    ``WarpFieldGenerator_id_replace`` warps the selected source and target; auxiliary
    reference images can remain single-frame items.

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
        is_replace = "替换" in edit_caption.lower() or "replace" in edit_caption.lower()
        if is_replace and n_ref > 1 and n_ref < 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        return results


class EditImageShotsDatasetNf_id_replace_face(ParquetDataset):
    """Synthesize video-editing samples for face replacement.

    Keeps auxiliary identity references and uses the selected source-target pair for
    face-edit supervision. The configured ``WarpFieldGenerator_id_replace`` warps the
    selected source and target; auxiliary reference images can remain single-frame
    items.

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
                        if "huanlian" not in json_list["custom_tags"][0]:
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
        # is_replace = "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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


class EditImageShotsDatasetNf_id_replace_head(ParquetDataset):
    """Synthesize video-editing samples for head replacement.

    Reorders eligible references before constructing the head-replacement
    instruction and target conditioning. The configured ``WarpFieldGenerator_id_replace``
    warps the selected source and target; auxiliary reference images can remain
    single-frame items.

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
        # is_replace = "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        return results


class EditImageShotsDatasetNf_stylization(ParquetDataset):
    """Synthesize video-editing samples for global stylization.

    Uses an eligible single-reference pair; the edit instruction describes the
    overall style change. The configured ``WarpFieldGenerator_id_replace`` warps the
    selected source and target; auxiliary reference images can remain single-frame
    items.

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
        results["custom_tags"] = custom_tags[0]
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_id_replace_stylization(ParquetDataset):
    """Synthesize video-editing samples for reference-guided style transfer.

    Uses multiple references, retaining auxiliary style images alongside the
    selected source and edited target. The configured ``WarpFieldGenerator_id_replace``
    warps the selected source and target; auxiliary reference images can remain
    single-frame items.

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
       
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
        results["custom_tags"] = custom_tags[0]
        results["task_id"] = 1
        return results


class EditImageShotsDatasetNf_id_replace_texture(ParquetDataset):
    """Synthesize video-editing samples for reference-guided texture replacement.

    Uses multiple references to condition texture changes on the selected source
    image. The configured ``WarpFieldGenerator_id_replace`` warps the selected source and
    target; auxiliary reference images can remain single-frame items.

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
                        if "texture" not in json_list["custom_tags"][0]:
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
        # is_replace = "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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


class EditImageShotsDatasetNf_id_replace_color_tone(ParquetDataset):
    """Synthesize video-editing samples for reference-guided color-tone transfer.

    Uses multiple references to condition the color-tone edit of the selected
    source. The configured ``WarpFieldGenerator_id_replace`` warps the selected source and
    target; auxiliary reference images can remain single-frame items.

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
        # is_replace = "replace" in edit_caption.lower()
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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


class EditImageShotsDatasetNf_lighting(ParquetDataset):
    """Synthesize video-editing samples for lighting edits.

    Uses an eligible single-reference pair with matching source-target shapes for
    the lighting instruction. The configured ``WarpFieldGenerator_id_replace`` warps the
    selected source and target; auxiliary reference images can remain single-frame
    items.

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
                        if "light" not in json_list["custom_tags"][0]:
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
        # is_replace = "replace" in edit_caption.lower()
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


class EditImageShotsDataset_tone(ParquetDataset):
    """Build image-editing samples that shift the source into warm/cool tones."""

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

    def adjust_tone(self, color_tensor: torch.Tensor, tone_type: str = 'warm', intensity: float = 0.3) -> torch.Tensor:
        intensity = max(0.0, min(1.0, intensity))
        color_tensor_01 = (color_tensor + 1) / 2
        r = color_tensor_01[0:1]
        g = color_tensor_01[1:2]
        b = color_tensor_01[2:3]
        if tone_type == 'warm':
            r = torch.clamp(r * (1 + intensity * 0.5) + intensity * 0.1, 0, 1)
            g = torch.clamp(g * (1 + intensity * 0.2) + intensity * 0.05, 0, 1)
            b = torch.clamp(b * (1 - intensity * 0.3) - intensity * 0.05, 0, 1)
        elif tone_type == 'cool':
            r = torch.clamp(r * (1 - intensity * 0.2) - intensity * 0.05, 0, 1)
            g = torch.clamp(g * (1 - intensity * 0.1) - intensity * 0.02, 0, 1)
            b = torch.clamp(b * (1 + intensity * 0.4) + intensity * 0.1, 0, 1)
        adjusted_tensor_01 = torch.cat([r, g, b], dim=0)
        adjusted_tensor = adjusted_tensor_01 * 2 - 1
        return adjusted_tensor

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

        results["ref_image_index"] = 0
        results["is_insert"] = True
        if random.random() < 0.5:
            images_tensor[-1] = self.adjust_tone(images_tensor[0].clone(), tone_type="warm", intensity=rng.uniform(0.3, 0.35))
            shot_caption[-1] = shot_caption[0]
            edit_caption_lst = [
                "把图1变为暖色调。",
                "让图1变为暖色调。",
                "Turn the scene from image 1 into warm tones.",
                "Change the scene from image 1 into warm tones."
            ]
        else:
            images_tensor[-1] = self.adjust_tone(images_tensor[0].clone(), tone_type="cool", intensity=rng.uniform(0.3, 0.35))
            shot_caption[-1] = shot_caption[0]
            edit_caption_lst = [
                "把图1变为冷色调。",
                "让图1变为冷色调。",
                "Turn the scene from image 1 into cool tones.",
                "Change the scene from image 1 into cool tones."
            ]
        images_tensor = images_tensor[:1] + images_tensor[-1:]
        shot_caption = shot_caption[:1] + shot_caption[-1:]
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


class EditImageShotsDatasetNf_tone(ParquetDataset):
    """Build video-editing samples that shift the source into warm/cool tones."""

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

    def adjust_tone(self, color_tensor: torch.Tensor, tone_type: str = 'warm', intensity: float = 0.3) -> torch.Tensor:
        intensity = max(0.0, min(1.0, intensity))
        color_tensor_01 = (color_tensor + 1) / 2
        r = color_tensor_01[0:1]
        g = color_tensor_01[1:2]
        b = color_tensor_01[2:3]
        if tone_type == 'warm':
            r = torch.clamp(r * (1 + intensity * 0.5) + intensity * 0.1, 0, 1)
            g = torch.clamp(g * (1 + intensity * 0.2) + intensity * 0.05, 0, 1)
            b = torch.clamp(b * (1 - intensity * 0.3) - intensity * 0.05, 0, 1)
        elif tone_type == 'cool':
            r = torch.clamp(r * (1 - intensity * 0.2) - intensity * 0.05, 0, 1)
            g = torch.clamp(g * (1 - intensity * 0.1) - intensity * 0.02, 0, 1)
            b = torch.clamp(b * (1 + intensity * 0.4) + intensity * 0.1, 0, 1)
        adjusted_tensor_01 = torch.cat([r, g, b], dim=0)
        adjusted_tensor = adjusted_tensor_01 * 2 - 1
        return adjusted_tensor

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

        ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
        if random.random() < 0.5:
            images_tensor[-1] = self.adjust_tone(images_tensor[0].clone(), tone_type="warm", intensity=rng.uniform(0.3, 0.35))
            edit_caption_lst = [
                "把图1变为暖色调。",
                "让图1变为暖色调。",
                "Turn the scene from image 1 into warm tones.",
                "Change the scene from image 1 into warm tones."
            ]
        else:
            images_tensor[-1] = self.adjust_tone(images_tensor[0].clone(), tone_type="cool", intensity=rng.uniform(0.3, 0.35))
            edit_caption_lst = [
                "把图1变为冷色调。",
                "让图1变为冷色调。",
                "Turn the scene from image 1 into cool tones.",
                "Change the scene from image 1 into cool tones."
            ]
        images_tensor = images_tensor[:1] + images_tensor[-1:]
        edit_caption_s = rng.choice(edit_caption_lst)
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


class EditImageShotsDataset_id_replace_lighting(ParquetDataset):
    """Build image-editing samples that transfer lighting from image 2 to image 1."""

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
                #         if "light" not in json_list["custom_tags"][0]:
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

        edit_caption_lst = ["将图2的光影效果和色调迁移给图1的场景。",
                            "把图2的光影效果和色调迁移给图1的场景。",
                            "让图2的光影效果和色调出现在图1的场景中。",
                            "将图2的光影效果和色调应用到图1的场景中。",
                            "Transfer the lighting effect and color tone from image 2 to the scene in image 1.",
                            "Transfer the lighting style and color tone from image 2 to the scene in image 1.",
                            "Apply the lighting effect and color tone of image 2 to the scene in image 1."
                            ]
        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                results["is_insert"] = True
                edit_caption_s = rng.choice(edit_caption_lst)
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption_s + " " + edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption_s + " " + edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDatasetNf_id_replace_lighting(ParquetDataset):
    """Build video-editing samples that transfer lighting from image 2 to image 1."""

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
                #     json_list = json.loads(data_dict["interleave_meta_list"][0])
                #     if "custom_tags" in json_list:
                #         if "light" not in json_list["custom_tags"][0]:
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

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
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
                edit_caption_lst = [
                            "将图2的光影效果和色调迁移给图1的场景。",
                            "把图2的光影效果和色调迁移给图1的场景。",
                            "让图2的光影效果和色调出现在图1的场景中。",
                            "将图2的光影效果和色调应用到图1的场景中。",
                            "Transfer the lighting effect and color tone from image 2 to the scene in image 1.",
                            "Transfer the lighting style and color tone from image 2 to the scene in image 1.",
                            "Apply the lighting effect and color tone from image 2 to the scene in image 1."
                            ]
                results["motion"] = True
                edit_caption_s = rng.choice(edit_caption_lst)
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption_s + " " + edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption_s + " " + edit_caption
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


class EditImageShotsDataset_id_replace_color_tone_brightness(ParquetDataset):
    """Build image-editing samples that transfer color tone and brightness."""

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

    def adjust_brightness(self, color_tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        img1 = (color_tensors[0] + 1) / 2
        img2 = (color_tensors[1] + 1) / 2

        def rgb_to_ycbcr(rgb):
            r, g, b = rgb[0], rgb[1], rgb[2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 0.5
            cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 0.5
            return torch.stack([y, cb, cr], dim=0)

        def ycbcr_to_rgb(ycbcr):
            y, cb, cr = ycbcr[0], ycbcr[1], ycbcr[2]
            r = y + 1.402 * (cr - 0.5)
            g = y - 0.34414 * (cb - 0.5) - 0.71414 * (cr - 0.5)
            b = y + 1.772 * (cb - 0.5)
            return torch.stack([r, g, b], dim=0)

        img1_squeezed = img1.squeeze(1)
        img2_squeezed = img2.squeeze(1)
        ycbcr1 = rgb_to_ycbcr(img1_squeezed)
        ycbcr2 = rgb_to_ycbcr(img2_squeezed)
        y1 = ycbcr1[0]
        y2 = ycbcr2[0]
        mean_y1 = torch.mean(y1)
        mean_y2 = torch.mean(y2)
        brightness_offset = mean_y1 - mean_y2
        y2_adjusted = y2 + brightness_offset
        y2_adjusted = torch.clamp(y2_adjusted, 0, 1)

        adjusted_ycbcr2 = torch.stack([
            y2_adjusted,
            ycbcr2[1],
            ycbcr2[2]
        ], dim=0)
        adjusted_img2 = ycbcr_to_rgb(adjusted_ycbcr2)
        adjusted_img2 = torch.clamp(adjusted_img2, 0, 1)
        adjusted_img2 = adjusted_img2.unsqueeze(1)
        adjusted_img2 = adjusted_img2 * 2 - 1
        adjusted_img1 = color_tensors[0].clone()

        return [adjusted_img1, adjusted_img2]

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

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            edit_caption_lst = [
                "将图2的色调和亮度运用到图1上。",
                "将图2的色调和亮度运用到图1。",
                "Apply the color tone and brightness from Figure 2 to Figure 1",
                "Apply the color tone and brightness of Figure 2 to Figure 1."
            ]
            edit_caption = rng.choice(edit_caption_lst)
            results["ref_image_index"] = 0
            if images_tensor[results["ref_image_index"]].shape == images_tensor[-1].shape:
                images_tensor[-2:] = self.adjust_brightness(images_tensor[-2:])
                results["is_insert"] = True
                if random.random() < 0.9:
                    shot_caption[-1] = edit_caption + output_caption
                else:
                    shot_caption[-1] = edit_caption
        results["online_caption"] = shot_caption
        return results


class EditImageShotsDatasetNf_id_replace_color_tone_brightness(ParquetDataset):
    """Build video-editing samples that transfer color tone and brightness."""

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

    def adjust_brightness(self, color_tensors: List[torch.Tensor]) -> List[torch.Tensor]:
        img1 = (color_tensors[0] + 1) / 2
        img2 = (color_tensors[1] + 1) / 2

        def rgb_to_ycbcr(rgb):
            r, g, b = rgb[0], rgb[1], rgb[2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            cb = -0.1687 * r - 0.3313 * g + 0.5 * b + 0.5
            cr = 0.5 * r - 0.4187 * g - 0.0813 * b + 0.5
            return torch.stack([y, cb, cr], dim=0)

        def ycbcr_to_rgb(ycbcr):
            y, cb, cr = ycbcr[0], ycbcr[1], ycbcr[2]
            r = y + 1.402 * (cr - 0.5)
            g = y - 0.34414 * (cb - 0.5) - 0.71414 * (cr - 0.5)
            b = y + 1.772 * (cb - 0.5)
            return torch.stack([r, g, b], dim=0)

        img1_squeezed = img1.squeeze(1)
        img2_squeezed = img2.squeeze(1)
        ycbcr1 = rgb_to_ycbcr(img1_squeezed)
        ycbcr2 = rgb_to_ycbcr(img2_squeezed)
        y1 = ycbcr1[0]
        y2 = ycbcr2[0]
        mean_y1 = torch.mean(y1)
        mean_y2 = torch.mean(y2)
        brightness_offset = mean_y1 - mean_y2
        y2_adjusted = y2 + brightness_offset
        y2_adjusted = torch.clamp(y2_adjusted, 0, 1)

        adjusted_ycbcr2 = torch.stack([
            y2_adjusted,
            ycbcr2[1],
            ycbcr2[2]
        ], dim=0)
        adjusted_img2 = ycbcr_to_rgb(adjusted_ycbcr2)
        adjusted_img2 = torch.clamp(adjusted_img2, 0, 1)
        adjusted_img2 = adjusted_img2.unsqueeze(1)
        adjusted_img2 = adjusted_img2 * 2 - 1
        adjusted_img1 = color_tensors[0].clone()

        return [adjusted_img1, adjusted_img2]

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

        if n_ref > 1 and n_ref <= 3 and images_tensor[-1].shape in set([v.shape for v in images_tensor[:-1]]):
            ref_image_index = [i for i, v in enumerate(images_tensor[:-1]) if v.shape == images_tensor[-1].shape]
            motion_num_frames = rng.choice(self.n_camera_frame_local_edit)
            num_frames_lst = [1] * len(images_tensor)
            results["ref_image_index"] = 0
            num_frames_lst[0] = motion_num_frames
            num_frames_lst[-1] = motion_num_frames
            num_motion_frames_factor = min(self.MAX_FRAMES / sum(num_frames_lst), 1)
            num_frames_lst = [int(r * num_motion_frames_factor) // 4 * 4 + 1 for r in num_frames_lst]
            images_tensor[-2:] = self.adjust_brightness(images_tensor[-2:])
            motion_videos, motion_type = self.motion_generator.generate_motion_videos(images_tensor, num_frames_lst=num_frames_lst)
            if motion_videos[results["ref_image_index"]].shape == motion_videos[-1].shape:
                edit_caption_lst = [
                    "将图2的色调和亮度运用到图1上。",
                    "将图2的色调和亮度运用到图1。",
                    "Apply the color tone and brightness from Figure 2 to Figure 1",
                    "Apply the color tone and brightness of Figure 2 to Figure 1."
                ]
                edit_caption = rng.choice(edit_caption_lst)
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
        if "motion" in results:
            results["use_mimic_latent_edit_loss"] = True
        results["online_caption"] = shot_caption
        results["num_items"] = len(shot_caption)
        results["task_id"] = 1
        return results
