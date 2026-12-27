"""
Train video diffusion models.
"""

import gc
import itertools
import math
import time
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch._C._distributed_c10d import ReduceOp
from torch.distributed import all_reduce
from torch.nn.modules.utils import _triple
from torchvision.transforms import Compose, Normalize
from tqdm import tqdm

from common.config import create_dataset
from common.decorators import barrier_on_entry, log_on_entry, log_runtime
from common.distributed import get_device, get_local_rank, get_world_size
from common.distributed.advanced import get_data_parallel_rank, get_sequence_parallel_world_size
from common.distributed.basic import set_pg_timeouts
from common.distributed.ops import sync_data, sync_inputs
from common.mfu import enable_flops_accumulate
from common.seed import set_seed
from data.common.na import EditNaMixBatchify
from data.common.parquet_sampler import create_parquet_sampler
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.common.collection import CollectionDataset as CollectionDataset
from data.dataloader.dataloader import DataLoader
from data.text.samplers.utils import create_text_sampler
from .train_wan_uive import WanEditVideoDiffusionTrainer


class WanEditMixVideoDiffusionTrainer(WanEditVideoDiffusionTrainer):
    def configure_edit_dataloader(self, **kwargs):
        # Load downsample factors.
        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        pt, ph, pw = _triple(self.config.dit.model.patch_size)
        def attn_seq_shape_compute_fn(t, h, w):
            if self.use_offline_emb:
                return math.ceil(t / pt), h // ph, w // pw
            else:
                return math.ceil(((t - 1) // vt + 1) / pt), h // vs // ph, w // vs // pw

        process_func = kwargs.pop("process_func", None)

        def _process_datasets(datasets, process_func=None):
            datasets = process_func(datasets) if process_func else datasets
            if isinstance(datasets, ListConfig):
                return DictConfig({f"dataset_{i}": dataset for i, dataset in enumerate(datasets)})
            if not isinstance(datasets, DictConfig):
                raise ValueError("The input datasets must be of type DictConfig or ListConfig.")
            return datasets

        edit_image_loader_state_dict = {}
        edit_image_loader_state_dict_all = {}
        edit_video_loader_state_dict = {}
        edit_video_loader_state_dict_all = {}

        if self.resume and not self.config.data.get("skip_load_ckpt", False):
            edit_video_loader_state_dict_all, edit_image_loader_state_dict_all = (
                DataLoader.load_and_merge_edit_mix_ckpts(self.resume.dataloaders)
            )
            if edit_video_loader_state_dict_all:
                edit_video_loader_state_dict = {
                    get_data_parallel_rank(): edit_video_loader_state_dict_all[
                        get_data_parallel_rank()
                    ]
                }
            if edit_image_loader_state_dict_all:
                edit_image_loader_state_dict = {
                    get_data_parallel_rank(): edit_image_loader_state_dict_all[
                        get_data_parallel_rank()
                    ]
                }

        if self.config.data.get("edit_image", False):
            datasets = _process_datasets(
                datasets=self.config.data.edit_image.datasets, process_func=process_func
            )
            self.edit_image_dataset = CollectionDataset.from_list(
                datasets=[
                    create_dataset(
                        path=dataset.path,
                        seed=self.seed,
                        state_dict=edit_image_loader_state_dict,
                        parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                        text_sampler=create_text_sampler(dataset.text_sampler),
                        image_transform=Compose(
                            [
                                NaResize(
                                    resolution=dataset.resolution,
                                    mode=dataset.get("resize", "area"),
                                    downsample_only=False,
                                ),
                                DivisibleCrop((vs * ph, vs * pw)),
                                Normalize(0.5, 0.5),
                            ]
                        ),
                        use_offline_emb=True,
                        overwrite_metafile=self.config.data.get("overwrite_metafile"),
                        dataset_cfg=dataset,
                        version=dataset.get("version", "image_shots"),
                        vae_dict_identifier=dataset.get(
                            "vae_dict_identifier", "wan2_1_640p_12fps_vae_dict"
                        ),
                        **kwargs,
                        **self.config.data.edit.common,
                    )
                    for dataset in datasets.values()
                    if dataset is not None
                ],
                weights=[dataset.weight for dataset in datasets.values() if dataset is not None],
                seed=self.seed,
                state_dict=edit_image_loader_state_dict,
                name="edit_image",
            )
            self.edit_image_dataloader = DataLoader(
                dataset=self.edit_image_dataset,
                batch_size=None,
                num_workers=self.config.data.edit_image.dataloader.num_workers,
                prefetch_factor=self.config.data.edit_image.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
                name="edit_image",
                state_dict=edit_image_loader_state_dict_all,
            )
        else:
            self.edit_image_dataloader = itertools.cycle([])

        if self.config.data.get("edit_video", False):
            datasets = _process_datasets(
                datasets=self.config.data.edit_video.datasets, process_func=process_func
            )
            self.edit_video_dataset = CollectionDataset.from_list(
                datasets=[
                    create_dataset(
                        path=dataset.path,
                        seed=self.seed,
                        state_dict=edit_video_loader_state_dict,
                        parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                        text_sampler=create_text_sampler(dataset.text_sampler),
                        image_transform=Compose(
                            [
                                NaResize(
                                    resolution=dataset.resolution,
                                    mode=dataset.get("resize", "area"),
                                    downsample_only=False,
                                ),
                                DivisibleCrop((vs * ph, vs * pw)),
                                Normalize(0.5, 0.5),
                            ]
                        ),
                        use_offline_emb=True,
                        overwrite_metafile=self.config.data.get("overwrite_metafile"),
                        dataset_cfg=dataset,
                        version=dataset.get("version", "image_shots"),
                        vae_dict_identifier=dataset.get(
                            "vae_dict_identifier", "wan2_1_640p_12fps_vae_dict"
                        ),
                        **kwargs,
                        **self.config.data.edit.common,
                    )
                    for dataset in datasets.values()
                    if dataset is not None
                ],
                weights=[dataset.weight for dataset in datasets.values() if dataset is not None],
                seed=self.seed,
                state_dict=edit_video_loader_state_dict,
                name="edit_video",
            )
            self.edit_video_dataloader = DataLoader(
                dataset=self.edit_video_dataset,
                batch_size=None,
                num_workers=self.config.data.edit_video.dataloader.num_workers,
                prefetch_factor=self.config.data.edit_video.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
                name="edit_video",
                state_dict=edit_video_loader_state_dict_all,
            )
        else:
            self.edit_video_dataloader = itertools.cycle([])

        self.edit_datamixer = EditNaMixBatchify(
            video_dataset=iter(self.edit_video_dataloader),
            image_dataset=iter(self.edit_image_dataloader),
            attn_seq_max_length=self.config.data.edit.get("attn_seq_max_length", None),
            video_ratio=self.config.data.edit.get("video_ratio", 0.65), # V2V data weight: I2I data weight = 0.65
            attn_seq_shape_compute_fn=attn_seq_shape_compute_fn,
            use_offline_emb=True,  # no used here
            video_state_dict=edit_video_loader_state_dict,
            image_state_dict=edit_image_loader_state_dict,
            vae_spatial_downsample_factor=vs,
        )
        self.edit_data_iter = self.edit_datamixer

    @barrier_on_entry
    @log_on_entry
    def training_loop(self):
        assert self.use_offline_emb

        # Set steps.
        init_step = self.resume.step + 1 if self.resume else 0
        last_step = self.config.training.steps
        step = init_step

        # Set up progress bar.
        pbar = tqdm(
            initial=init_step - 1,
            total=last_step - 1,
            dynamic_ncols=True,
            disable=get_local_rank() != 0,
        )

        # Set up manual garbage collection.
        # Manual gc prevents performance slowdown over time.
        gc.disable()
        gc.collect()

        # Set up data iterator.
        t2i_t2v_data_iter = iter(self.databalancer)
        edit_data_iter = iter(self.edit_data_iter)

        # Start the profiler.
        if self.profiler:
            self.profiler.start()

        # Loop over the dataloader.
        edit_step_num = 0
        t2v_step_num = 0
        while step < last_step:
            # Start iter timing.
            if self.log_mfu:
                self.mfu_start.record()
            if step == init_step + 10:
                set_pg_timeouts(self.dit, self.logger)

            # Get batch.
            rng = np.random.default_rng(step)  # ensure all ranks share the same tasks
            is_edit_step = rng.random() < self.config.data.get("edit_prob", 0.2) # Generation training steps : Editing training steps = 4 : 1, edit_prob=0.2

            if is_edit_step:
                # edit step
                dataloading_start_time = time.perf_counter()
                edit_video_batch, edit_image_batch = next(edit_data_iter)
                edit_batch = edit_video_batch + edit_image_batch
                dataloading_time = time.perf_counter() - dataloading_start_time

                edit_video_batch_size = torch.tensor(len(edit_video_batch), device=get_device())
                edit_image_batch_size = torch.tensor(len(edit_image_batch), device=get_device())
                edit_world_total_batch_size = torch.stack(
                    [edit_video_batch_size, edit_image_batch_size]
                )
                all_reduce(edit_world_total_batch_size, op=ReduceOp.SUM, async_op=True)
                edit_world_total_batch_size //= get_sequence_parallel_world_size()
                edit_world_video_batch_size, edit_world_image_batch_size = (
                    edit_world_total_batch_size
                )

                # set seed for prepare inputs
                if self.config.data.get("edit_video", False):
                    data_iterationse = self.edit_data_iter.video_dataset.iteration
                else:
                    data_iterationse = self.edit_data_iter.image_dataset.iteration
                set_seed(
                    self.seed + self.dp_group_size * data_iterationse + self.dp_rank,
                    same_across_ranks=True,
                )

                with enable_flops_accumulate():
                    inputs = self.prepare_edit_shots_input(edit_batch, step, edit_step_num)
            else:
                # t2v step
                # Get batch
                dataloading_start_time = time.perf_counter()
                video_ratio = self.datamixer_schedule[step] # T2V data weight: T2I data weight= 4 : 1, video_ratio=0.8
                self.datamixer.set_video_ratio(video_ratio)
                video_batch, image_batch = next(t2i_t2v_data_iter)
                dataloading_time = time.perf_counter() - dataloading_start_time

                inputs = self.prepare_t2x_input_warp(step, video_batch, image_batch, t2v_step_num)

            # Train body
            for sp_idx, inputs in enumerate(sync_inputs(inputs, self.sp_data_rank_order)):
                # Set seed for training_step
                set_seed(
                    self.seed + self.dp_group_size * step + self.dp_rank,
                    same_across_ranks=True,
                )

                if self.sp_rank == self.sp_data_rank_order[sp_idx]:
                    if is_edit_step:
                        if self.config.data.get("edit_image", False):
                            self.edit_image_dataloader.update_state_dict(edit_image_batch)
                        if self.config.data.get("edit_video", False):
                            self.edit_video_dataloader.update_state_dict(edit_video_batch)
                    else:
                        if self.config.data.get("video"):
                            self.video_dataloader.update_state_dict(video_batch)
                        if self.config.data.get("image"):
                            self.image_dataloader.update_state_dict(image_batch)

                # Train step
                uttid = inputs.pop("uttid")
                shard = inputs.pop("shard")
                with enable_flops_accumulate():
                    if is_edit_step:
                        losses, results = self.edit_training_step(step, **inputs)
                    else:
                        losses, results = self.training_step(step, **inputs)

                # For detecting faulty machines that cause unexpected NAN.
                if self.config.training.get("nan_detection", False):
                    has_nan = losses["loss/origin"].isnan().any()
                    result = has_nan.new_empty(get_world_size())
                    torch.distributed.all_gather_into_tensor(result, has_nan)
                    nan_ranks = result.nonzero(as_tuple=True)[0]
                    execs = (nan_ranks // torch.cuda.device_count()).unique()
                    nan_ranks = nan_ranks.tolist()
                    if get_local_rank() == 0 and len(nan_ranks) > 0:
                        self.logger.info(
                            f"[NAN detection] "
                            f"nan_ranks={nan_ranks} "
                            f"exec_ids={execs.tolist()}"
                        )
                    if has_nan:
                        uttid = uttid.cpu().numpy().tobytes().decode("utf-8")
                        shard = shard.cpu().numpy().tobytes().decode("utf-8")
                        self.logger.warning(
                            f"step={step} DETECT NAN!! uttid={uttid} shard={shard} "
                            f"latent {inputs['latents'].isnan().any()} losses={losses}"
                        )
                        exit(1)

                # Loss backward.
                losses.pop("loss/origin", None)
                accumulation = self.config.training.get("gradient_accumulation", 1)
                losses["loss/total"].div(accumulation).backward()

                stats_optimizer = self.optimizer_step(step)

                # Update ema.
                if hasattr(self, "ema"):
                    for tgt, src in zip(self.ema.parameters(), self.dit.parameters(), strict=True):
                        tgt.data.lerp_(src.data.to(tgt), 1 - self.config.ema.decay)

                # Record gpu mem
                stats_gpu = self.get_gpu_memory_statistics()
                self.metrics_max_accumulator.add(**stats_gpu)
                if (step + 1) % 50 == 0:
                    self.clean_gpu_memory_statistics()

                # End iter timing, get training mfu.
                if self.log_mfu:
                    self.mfu_end.record()
                    torch.cuda.synchronize()

                # Save checkpoints.
                if (step + 1) % self.config.persistence.interval == 0:
                    is_last_save = step + self.config.persistence.interval >= last_step
                    async_save = self.config.persistence.get("async_save", True)
                    self.save_checkpoint(step, blocking=is_last_save or (not async_save))

                # Get timesteps statistics.
                if self.config.writer.interval.get("timesteps", -1) > 0:
                    self.timesteps_accumulator.update_timesteps(inputs)
                    if (step + 1) % self.config.writer.interval.timesteps == 0:
                        self.timesteps_accumulator.reduce_hist(step)

                if is_edit_step:
                    stats_latents = self.get_edit_latents_statistics(results, inputs)
                else:
                    stats_latents = self.get_latents_statistics(results)
                stats_mfu, stats_compute, iter_time = self.get_mfu_statistics(step)
                if self.log_mfu and self.config.writer.get("log_mfu_compute_itertime", False):
                    self.logger.info(f"{step=} {stats_mfu}, {stats_compute}, {iter_time}")
                stats_mlao = self.get_mlao_statistics()
                self.metrics_avg_accumulator.add(
                    **losses,
                    **stats_latents,
                    **stats_mfu,
                    **stats_mlao,
                    **stats_optimizer,
                )
                if is_edit_step:
                    edit_bs_info = {
                        "edit/edit_world_video_batch_size": edit_world_video_batch_size,
                        "edit/edit_wrold_image_batch_size": edit_world_image_batch_size,
                    }
                    self.metrics_avg_accumulator.add(**edit_bs_info)
                self.compute_accumulator.add(**stats_compute)

                # Write metrics.
                if (step + 1) % self.config.writer.interval.metrics == 0:
                    self.write_metrics(step)

                # Write timesteps.
                if (
                    self.config.writer.interval.get("timesteps", -1) > 0
                    and (step + 1) % self.config.writer.interval.timesteps == 0
                ):
                    self.timesteps_accumulator.write_hist(step)

                # Update progress bar.
                pbar.set_postfix(
                    {
                        "loss": losses["loss/total_ori"].item() if "loss/total_ori" in losses.keys() else losses["loss/total"].item(),
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "is_edit": is_edit_step,
                        "seq": stats_latents["latents/seq_len"],
                        "seq_attn": stats_latents["latents/seq_len_attn"],
                        "img": len(image_batch) if not is_edit_step else len(edit_image_batch),
                        "vid": len(video_batch) if not is_edit_step else len(edit_video_batch),
                        "ratio": video_ratio,
                        "t_data": dataloading_time,
                        # **stats_mfu,
                    },
                    refresh=False,
                )
                pbar.update()

                # Do garbage collection.
                if (step + 1) % 10 == 0:
                    gc.collect()

                # Profiler step
                if self.profiler:
                    self.profiler.step()

                # Start next iter timing.
                if self.log_mfu:
                    self.mfu_start.record()

                step += 1
                if is_edit_step:
                    edit_step_num += 1
                else:
                    t2v_step_num += 1


        # End the profiler.
        if self.profiler:
            self.profiler.stop()

    @log_on_entry
    @log_runtime
    def save_checkpoint(self, step, blocking=False):
        super().save_checkpoint(step, blocking)

        if self.config.data.get("edit_image", False):
            self.persistence.save_dataloaders(
                step=step,
                name="edit_image",
                states=self.edit_image_dataloader.get_state_dict(),
                blocking=blocking,
            )
        if self.config.data.get("edit_video", False):
            self.persistence.save_dataloaders(
                step=step,
                name="edit_video",
                states=self.edit_video_dataloader.get_state_dict(),
                blocking=blocking,
            )
