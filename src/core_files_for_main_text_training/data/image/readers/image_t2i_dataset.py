import io
import json
import pickle
import traceback
from typing import Any, Callable, List, Literal, Optional
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_tensor

from common.logger import get_logger
from common.seed import local_seed
from data.common.parquet_dataset import ParquetDataset
from data.text.samplers.sampler import TextFrequencySampler, TextSampler


class OnlineImageParquetDataset(ParquetDataset):
    """
    Image parquet dataset.

    Arguments:
        path: a directory path that contains *.parquet files.
        seed: seed for deterministic sampling. If None, just random.
        image_transform: a callable function to perform transformation on image.
        text_transform: a callable function to perform transformation on text.
        class_transform: a callable function to perform transformation on class.
        partition: partition strategy. Split by *.parquet file or by row groups in each file.
        infinite: If True, data will be returned infinitely.
        use_offline_emb: If True, load latent/text_emb from offline dataset.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        name: str = None,
        shuffle: bool = True,
        infinite: bool = True,
        partition: Optional[Literal["file", "group"]] = "file",
        padding: bool = False,
        columns: List[str] = None,
        supp_paths: Optional[List[str]] = None,
        supp_columns: Optional[List[Optional[List[str]]]] = None,
        state_dict: dict = {},
        shard_sizes: dict = {},
        *,
        image_transform: Callable[[torch.Tensor], Any] = nn.Identity(),
        image_predicate: Optional[Callable[[Any], Any]] = None,
        text_sampler: TextSampler = TextFrequencySampler(),
        text_predicate: Optional[Callable[[Any], Any]] = None,
        text_transform: Callable[[str], Any] = nn.Identity(),
        class_transform: Callable[[str], Any] = nn.Identity(),
        use_offline_emb: bool = False,
        latent_channels: int = 4,
        txt_in_dim: int = 4096,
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
        self.image_transform = image_transform
        self.text_transform = text_transform
        self.class_transform = class_transform
        self.text_sampler = text_sampler
        self.logger = get_logger(self.__class__.__name__)
        self.use_offline_emb = use_offline_emb
        self.latent_channels = latent_channels
        self.txt_in_dim = txt_in_dim
        self.text_predicate = text_predicate
        self.image_predicate = image_predicate

        self.caption_decoder = kwargs["caption_decoder"]

        self.force_compute_text_emb = kwargs.get("force_compute_text_emb", False)
        assert self.force_compute_text_emb, "T2I-SFT dataset force_compute_text_emb must be True"

        self.sft_extra_info = kwargs.get("sft_extra_info", {})

    def _decode_image(self, sample):
        image_bytes = sample["image"]
        with Image.open(io.BytesIO(image_bytes)) as image:
            if image.mode == "RGBA" or image.info.get("transparency", None) is not None:
                image = image.convert("RGBA")
                white = Image.new(mode="RGB", size=image.size, color=(255, 255, 255))
                white.paste(image, mask=image.split()[3])
                image = white
            else:
                image = image.convert("RGB")
        return image

    def __iter__(self):
        assert self.use_offline_emb
        seed = self.seed

        for sample in super().__iter__():
            sample_dataset_state = sample["dataset_state"]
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
                results = {}

                # Return offline embedding if provided.
                if True:
                    if not sample.get("is_valid", True):
                        self.logger.debug(f"Skip invalid sample: {sample['uid']}.")
                        continue
                    if sample["caption_dict"] is None:
                        self.logger.warning(
                            f"Skip empty caption: {sample['uid']}. {sample['data_source']}"
                        )
                        continue

                    # Decode image to PIL. always yield with image-binary
                    image = self._decode_image(sample)
                    if image.size[0] <= 256 or image.size[1] <= 256:
                        continue
                    # Image transform
                    with local_seed(seed):
                        results["image"] = self.image_transform(
                            to_tensor(image).type(torch.bfloat16)
                        )  # c,h,w tensor

                    if "latent" in sample:
                        latent = pickle.loads(sample["latent"]).cpu()
                        results["latent"] = rearrange(latent, "c f h w -> f h w c")
                    else:
                        latent_h = results["image"].shape[1] // 16
                        latent_w = results["image"].shape[2] // 16
                        results["latent"] = torch.zeros((1, latent_h, latent_w, 96)).type(
                            torch.bfloat16
                        )

                    results["fake_latent"] = True

                    #  `image_predict` in latent space, filter extreme aspect ratio
                    if self.image_predicate and not self.image_predicate(results["latent"]):
                        continue

                    sample["sft_extra_info"] = self.sft_extra_info
                    sample["data_name"] = sample_dataset_state.name
                    sample = self.caption_decoder.process(sample)
                    sampled_text_keys = sample["choice_caption_key"]
                    caption = sample["caption"]

                    if caption is None:
                        continue

                    caption_len = len(caption)
                    estimate_token_len = (
                        caption_len / 4 if sample["language"] == "en" else caption_len / 1.6
                    )

                    results["text_emb"] = torch.from_numpy(
                        np.zeros((max(int(estimate_token_len), 1), 3584), dtype=np.float16)
                    ).type(torch.bfloat16)
                    results["fake_txt_emb"] = True

                    results["text"] = caption
                    results["online_caption"] = caption
                    results["sampled_text_keys"] = sampled_text_keys
                    results["seed"] = seed
                    results["uttid"] = sample["uid"]
                    results["meta"] = (
                        json.loads(sample["extra_meta"]) if "extra_meta" in sample else dict()
                    )
                    results["dataset_state"] = sample_dataset_state
                    results["fps"] = 0.0

                    self.logger.debug(
                        f"final sft {sampled_text_keys}-caption {caption}. "
                        f"{sample['data_name']}-{sample['uid']}, url={sample.get('tos_url', None)}"
                    )
                    yield results
            except Exception as ex:

                self.logger.warning(f"OnlineImageParquetDataset got unexpected exception: {ex}")
                continue
