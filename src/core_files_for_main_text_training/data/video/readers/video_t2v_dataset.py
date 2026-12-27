import io
import json
import pickle
import traceback
from typing import Any, Callable, List, Literal, Optional
import decord
import numpy as np
import torch
from einops import rearrange
from PIL import Image
from torch import nn
from torchvision.transforms.functional import to_tensor

from common.logger import get_logger
from common.seed import local_seed
from data.common.parquet_dataset import ParquetDataset
from data.text.samplers.sampler import TextFrequencySampler, TextProbabilitySampler, TextSampler
from data.video.samplers.frames import AllFrameSampler, FrameSampler


class VideoParquetDatasetWan(ParquetDataset):
    """
    Video parquet dataset.

    Arguments:
        path: a directory path that contains *.parquet files.
        video_frame_sampler: a callable function to sample frames from video.
        video_transform: a callable function to perform transformation on video.
        text_transform: a callable function to perform transformation on text.
        seed: seed for deterministic sampling. If None, just random.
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
        partition: Literal["file", "group", "item"] = "item",
        padding: bool = False,
        columns: List[str] = None,
        supp_paths: Optional[List[str]] = None,
        supp_columns: Optional[List[Optional[List[str]]]] = None,
        state_dict: dict = {},
        shard_sizes: dict = {},
        *,
        video_frame_sampler: FrameSampler = AllFrameSampler(),
        video_transform: Callable[[torch.Tensor], Any] = nn.Identity(),
        text_sampler: TextSampler = TextFrequencySampler(),
        text_predicate: Optional[Callable[[Any], Any]] = None,
        text_transform: Callable[[str], Any] = nn.Identity(),
        system_prompt_sampler: TextSampler = TextProbabilitySampler(),
        use_offline_emb: bool = False,
        latent_channels: int = 4,
        system_prompt_prob: float = 0.0,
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
        self.video_frame_sampler = video_frame_sampler
        self.video_transform = video_transform
        self.text_sampler = text_sampler
        self.text_transform = text_transform
        self.system_prompt_sampler = system_prompt_sampler
        self.logger = get_logger(self.__class__.__name__)
        self.use_offline_emb = use_offline_emb
        self.system_prompt_prob = system_prompt_prob
        self.latent_channels = latent_channels
        self.text_predicate = text_predicate
        # self.txt_in_dim = txt_in_dim

        self.force_compute_text_emb = kwargs.get("force_compute_text_emb", False)
        self.vae_dict_identifier = kwargs.get("vae_dict_identifier", "video_vae_v4_test")
        self.decode_raw_frames = kwargs["dataset_cfg"].get("decode_raw_frames", False)
        self.use_fake_video_latents = kwargs["dataset_cfg"].get("use_fake_video_latents", False)

    def __iter__(self):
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
                rng = np.random.default_rng(seed=seed)

                assert self.use_offline_emb

                if not sample.get("is_valid", True) or sample["caption_dict"] is None:
                    self.logger.debug(f"Skip invalid sample: {sample['uid']}.")
                    continue
                sample["sft_extra_info"] = {}
                sample["data_name"] = sample_dataset_state.name
                caption_dict = json.loads(sample["caption_dict"])

                if "image_cn_caption" in caption_dict and "video_cn_caption" in caption_dict:
                    caption_dict["caption_zh"] = [
                        caption_dict["image_cn_caption"]["text"],
                        caption_dict["video_cn_caption"]["text"],
                    ]
                if "image_en_caption" in caption_dict and "video_en_caption" in caption_dict:
                    caption_dict["caption_en"] = [
                        caption_dict["image_en_caption"]["text"],
                        caption_dict["video_en_caption"]["text"],
                    ]

                # caption
                with local_seed(seed):
                    sampled_text_keys = self.text_sampler(text=caption_dict).keys
                # is a list of [image_caption, video_caption]
                # make sure image/video captions are in the same language
                shot_caption = caption_dict[sampled_text_keys]
                assert (
                    isinstance(shot_caption, list) and len(shot_caption) == 2
                ), f"{sample['uid']}: wrong shot caption: {shot_caption}"
                results["text"] = ";".join(shot_caption)  # just for visualization

                estimate_token_len = [
                    len(cap) // 4 if "en" in sampled_text_keys else len(cap) // 1.6
                    for cap in shot_caption
                ]
                results["fake_txt_emb"] = True
                # fake text_emb just for workload balance
                text_embs = [
                    torch.empty(max(int(l), 1), 3584).type(torch.bfloat16)
                    for l in estimate_token_len
                ]
                results["text_emb"] = torch.cat(text_embs, dim=0)
                results["text_emb_len"] = [text_emb.size(0) for text_emb in text_embs]

                if self.force_compute_text_emb:
                    results["online_caption"] = shot_caption

                results["dataset_state"] = sample_dataset_state

                if "latent_last" in sample:
                    latent_last = pickle.loads(sample["latent_last"])
                    if isinstance(latent_last, dict):
                        latent_last = pickle.loads(latent_last["emb"])
                    else:
                        latent_last = latent_last.cpu()
                    results["latent_last"] = rearrange(latent_last, "c f h w -> f h w c")

                if self.use_fake_video_latents:
                    if rng.random() < 0.5:
                        frames = torch.zeros((3, 96, 480, 832), dtype=torch.float32)
                    else:
                        frames = torch.randn((3, 55, 480, 832), dtype=torch.float32)
                    results["latent"] = torch.empty(
                        (frames.size(1) // 4, frames.size(2) // 8, frames.size(3) // 8, 16 * 2),
                        dtype=torch.bfloat16,
                    )
                    results["fake_latent"] = True
                    results["clip_n_frames"] = [results["latent"].size(0)]
                    results["frames"] = frames
                elif self.decode_raw_frames:
                    assert (
                        "raw_video" in sample
                    ), "data must have `raw_video` field. Make sure the data-packing is correct."
                    raw_video = sample["raw_video"]
                    vr, frames_info = self._decode_video(raw_video)

                    frames_indices, add_info = self.video_frame_sampler(frames_info)
                    video = vr.get_batch(frames_indices).asnumpy()  # [T, H, W, 3]
                    frames = []
                    for i in range(video.shape[0]):
                        frame = Image.fromarray(video[i]).convert("RGB")
                        frame = to_tensor(frame)
                        frames.append(frame)
                    frames = torch.stack(frames)  # [T, C, H, W]
                    with local_seed(seed):
                        frames = self.video_transform(frames)  # [C=3, T=4n+1, H, W]

                    results["latent"] = torch.empty(
                        (
                            (frames.size(1) - 1) // 4 + 1,
                            frames.size(2) // 8,
                            frames.size(3) // 8,
                            16 * 2,
                        ),
                        dtype=torch.bfloat16,
                    )
                    results["fake_latent"] = True
                    results["clip_n_frames"] = [results["latent"].size(0)]
                    results["frames"] = frames
                elif self.vae_dict_identifier in sample:
                    # wan2.1 vae offline vae_dict
                    wan_vae_dict = sample[self.vae_dict_identifier]
                    wan_vae_dict = pickle.loads(
                        pickle.loads(wan_vae_dict)["emb"]
                    )

                    latent = wan_vae_dict["latent"]
                    n_latent_frames = wan_vae_dict["frame_info"]["clip_n_latent_frames"][0]

                    latent = rearrange(latent, "c f h w -> f h w c")
                    results["latent"] = latent
                    results["clip_n_frames"] = [n_latent_frames]

                    if n_latent_frames > 60:
                        self.logger.debug(f"Skip long video sample: {sample['uid']}.")
                        continue
                else:
                    raise ValueError("no offline latent")

                results["uttid"] = sample["uid"]
                yield results
            except Exception as ex:
                self.logger.warning(
                    f"[alchemy] VideoParquetDatasetWan got unexpected exception: {ex}\n"
                    f"{traceback.format_exc()}"
                    f" from {sample_dataset_state.shard}"
                )
                continue

    @staticmethod
    def _decode_frames(frame_raw: List[bytes], frame_idx: List[int]):
        frames = []
        for idx in frame_idx:
            frame_byte = frame_raw[idx]
            with Image.open(io.BytesIO(frame_byte)) as frame:
                frame = frame.convert("RGB")
                frame = to_tensor(frame)
            frames.append(frame)
        frames = torch.stack(frames)
        return frames

    @staticmethod
    def _decode_video(video_data: bytes):
        buffer = io.BytesIO()
        buffer.write(video_data)
        buffer.seek(0)

        vr = decord.VideoReader(buffer, num_threads=1, ctx=decord.cpu(0))
        vr.seek(0)

        original_fps = vr.get_avg_fps()
        original_total_frames = vr._num_frame
        duration = original_total_frames / original_fps

        frames_info = {
            "fps": original_fps,
            "duration": duration,
            "clip_indices": [(0, original_total_frames)],
            "total_frames": original_total_frames,
        }

        return vr, frames_info
