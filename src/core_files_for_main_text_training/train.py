"""
Train video diffusion models.
"""

import datetime
import gc
import itertools
import math
import random
import time
from copy import deepcopy
from itertools import chain
from statistics import mean
from typing import Any, Dict, List, Optional, Tuple, Union
import torch
from einops import rearrange
from omegaconf import DictConfig, ListConfig, OmegaConf
from torch import Tensor
from torch.distributed import ReduceOp, all_reduce
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import (
    BackwardPrefetch,
    FullyShardedDataParallel,
    MixedPrecision,
    ShardingStrategy,
)
from torch.nn import functional as F
from torch.nn.modules.utils import _triple
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize
from torchvision.utils import make_grid
from tqdm import tqdm

from common import precision
from common.accumulator import DistributedAccumulator, TimestepsAccumulator
from common.config import create_dataset, create_object
from common.decorators import barrier_on_entry, global_rank_zero_only, log_on_entry, log_runtime
from common.diffusion import (
    classifier_free_guidance_dispatcher,
    create_sampler_from_config,
    create_sampling_timesteps_from_config,
    create_schedule_from_config,
    create_training_timesteps_from_config,
)
from common.distributed import (
    get_device,
    get_global_rank,
    get_local_rank,
    get_world_size,
    init_torch,
)
from common.distributed.advanced import (
    get_data_parallel_cpu_group,
    get_data_parallel_rank,
    get_data_parallel_world_size,
    get_model_shard_cpu_intra_group,
    get_sequence_parallel_rank,
    get_sequence_parallel_world_size,
    init_process_groups,
)
from common.distributed.dataclass import ParallelConfig
from common.distributed.meta_init_utils import (
    meta_non_persistent_buffer_init_fn,
    meta_param_init_fn,
)
from common.distributed.numa_affinity import set_numa_affinity
from common.distributed.ops import sync_data, sync_inputs
from common.evaluation.metrics import ModifiedMetricCollection
from common.fs import download
from common.mfu import Flops, enable_flops_accumulate, get_mfu
from common.mlao import get_activation_manager, initialize_mlao
from common.persistence import (
    PersistenceMixin,
    get_fsdp_optimizer_states,
    get_model_states,
    set_fsdp_optimizer_states,
)
from common.profiler import Profiler, trace_handler
from common.schedules import apply_lr
from common.schedules import create_schedule_from_config as create_schedule
from common.seed import enable_full_determinism, set_seed, shift_seed
from common.trainer import Trainer
from common.writers import WriterMixin
from data.common.collection import CollectionDataset
from data.common.na import NaBatchify, NaLoadBalance, NaMixBatchify
from data.common.parquet_sampler import create_parquet_sampler
from data.common.timer import timer
from data.image.transforms.divisible_crop import DivisibleCrop
from data.image.transforms.na_resize import NaResize
from data.common.collection import CollectionDataset as CollectionDataset
from data.dataloader.dataloader import DataLoader
from data.text.samplers.utils import create_text_sampler
from data.video.samplers.utils import create_frame_sampler
from data.video.transforms.rearrange import Rearrange
from models.dit import na
from models.mlao_wrap import recursive_wrap_fn as recursive_wrap_dit
from models.mlao_wrap import wrap_strategy_parser
from models.text.encoder import TextEncoder
from projects.wan2_1.helper import JensenShannonDivergence, HellingerDistance

class VideoDiffusionTrainer(Trainer, PersistenceMixin, WriterMixin):
    def entrypoint(self):
        init_torch(cudnn_benchmark=False, timeout=datetime.timedelta(seconds=3600))
        self.configure_training_parallel()
        self.configure_persistence(
            models=["dit", "ema"] if self.config.get("ema", None) else ["dit"],
            optimizers=["optimizer"],
        )
        self.configure_seed()
        self.configure_numa_affinity()
        self.configure_dataloaders()  # Start data prefetch as early as possible.
        self.configure_eval_dataloaders()
        self.configure_models()
        self.configure_mlao()  # Configure mlao after configure models.
        self.configure_optimizers()
        self.configure_diffusion()
        self.configure_writer()  # Accumulator take writer as arg.
        self.configure_accumulators()
        self.configure_evaluators()
        self.configure_profilers()
        if not self.config.data.get("use_m_dataloader", False):
            self.configure_seed()  # Reset seed again before train loop.
        self.training_loop()

    # -------------------------- Training Parallel -------------------------- #

    @log_on_entry
    def configure_training_parallel(self):
        parallel_config = ParallelConfig(
            data_parallel_size=get_world_size(),
            fsdp_sharding_strategy=self.config.dit.fsdp.sharding_strategy,
            fsdp_device_mesh=self.config.dit.fsdp.get("device_mesh", None),
            sequence_parallel_size=self.config.training.get("sp_size", 1),
            load_balance_group_size=self.config.data.get("balance_group_size", get_world_size()),
        )
        init_process_groups(parallel_config)

        self.sp_rank = get_sequence_parallel_rank()
        self.sp_group_size = self.config.training.get("sp_size", 1)
        self.dp_rank = get_data_parallel_rank()
        self.dp_group_size = get_data_parallel_world_size()

        # when training with sequence parallel， sp_data_rank_order determines
        # the data consumption order in rank dimension for bitwise resume.
        self.sp_data_rank_order = list(range(self.sp_group_size))

        # When training with both sequence parallel and load_balance,
        # persistence.interval must be divided by sp_group_size for
        # bitwise resume.
        if (
            self.config.data.get("use_m_dataloader", False)
            and self.config.data.get("prefetch_batches", 1) > 1
        ):
            assert self.config.persistence.interval % self.sp_group_size == 0

    # ----------------------------- Determinism ----------------------------- #

    def configure_seed(self):
        # For bit-wise code validation only (will decrease mfu).
        if self.config.training.get("full_determinism", False):
            enable_full_determinism()

        # Get initial seed.
        self.seed = self.config.training.get("seed", None)
        # Offset by resume step.
        if self.resume and not self.config.data.get("use_m_dataloader", False):
            self.seed = shift_seed(self.seed, self.resume.step)

        # Set seed.
        set_seed(self.seed)
        self.logger.info(f"Setting seed={self.seed}.")

    # ----------------------------- Numa Affinity ----------------------------- #

    def configure_numa_affinity(self):
        # Avoid training process accessing CPU memory across NUMA.
        if self.config.training.get("numa_affinity", False):
            set_numa_affinity(get_local_rank())

    # -------------------------------- Model -------------------------------- #
    @log_runtime
    def configure_models(self):
        # Assume using `bf16_fsdp` in this file.
        precision._PRECISION = "bf16_fsdp"

        # Initialize models.
        self.configure_dit_model()
        self.configure_ema_model()
        self.configure_vae_model()

        self.force_compute_text_emb = self.config.data.get("force_compute_text_emb", False)

        if not self.use_offline_emb or self.force_compute_text_emb:
            self.configure_text_model()
        self.motion_sample_cache = []

        self.ori_mask_cache = []
        from data_paradigm.generators.lim import WarpFieldGenerator_lim
        self.lim = WarpFieldGenerator_lim(random_seed=0)
        # always load empty embedding
        # self.configure_text_null_embedding()

        # Initialize mfu.
        self.configure_mfu_model()

        # Initialize fsdp.
        self.configure_dit_fsdp_model()
        if not self.use_offline_emb or self.force_compute_text_emb:
            self.configure_text_fsdp_model()
        
        self.image_tensor_cache = None
        self.image_caption_cache = None

    @log_on_entry
    @log_runtime
    def configure_dit_model(self, device="cpu"):
        # Load dit checkpoint.
        checkpoint = self.config.dit.get("checkpoint", None)
        if self.resume:
            checkpoint = self.resume.models["dit"].states.path

        # For fast init & resume,
        #   when training from scratch, rank0 init DiT on cpu, then sync to other ranks with FSDP.
        #   otherwise, all ranks init DiT on meta device, then load_state_dict with assign=True.
        if self.config.dit.get("init_with_meta_device", False):
            init_device = "cpu" if get_global_rank() == 0 and checkpoint is None else "meta"
        else:
            init_device = "cpu"

        # Create dit model.
        with torch.device(init_device):
            self.dit = create_object(self.config.dit.model)
        self.dit.set_gradient_checkpointing(self.config.dit.gradient_checkpoint)

        if checkpoint:
            chkpt = download(checkpoint)
            if get_global_rank() == 0:
                state = torch.load(chkpt, map_location="cpu", mmap=True)
                state = Flops.unwrap_state_dict(state)
                loading_info = self.dit.load_state_dict(state, strict=False, assign=True)
                # self.logger.info(f"Loading pretrained ckpt from {checkpoint}")
                # self.logger.info(f"Loading info: {loading_info}")
            self.dit = meta_non_persistent_buffer_init_fn(self.dit)

        if device in [get_device(), "cuda"]:
            self.dit.to(get_device())

        # Print model size.
        num_params = sum(p.numel() for p in self.dit.parameters() if p.requires_grad)
        self.logger.info(f"DiT trainable parameters: {num_params:,}")

    @log_on_entry
    @log_runtime
    def configure_ema_model(self, device="cpu"):
        # Skip if not needed.
        if not self.config.get("ema"):
            return

        # Create ema model.
        self.ema = deepcopy(self.dit)

        # Load ema checkpoint.
        checkpoint = self.config.ema.get("checkpoint", None)
        if self.resume:
            checkpoint = self.resume.models["ema"].states.path
        if checkpoint:
            chkpt = download(checkpoint)
            if get_global_rank() == 0:
                state = torch.load(chkpt, map_location="cpu", mmap=True)
                self.ema.load_state_dict(state, strict=True, assign=True)

        if device in [get_device(), "cuda"]:
            self.ema.to(get_device())

    @log_on_entry
    @log_runtime
    def configure_vae_model(self):
        # Create vae model.
        dtype = getattr(torch, self.config.vae.dtype)
        self.vae = create_object(self.config.vae.model)
        self.vae.requires_grad_(False).eval()
        self.vae.to(device=get_device(), dtype=dtype)

        # Load vae checkpoint.
        state = torch.load(
            download(self.config.vae.checkpoint), map_location=get_device(), mmap=True
        )
        self.vae.load_state_dict(state)

        # Set causal slicing.
        if hasattr(self.vae, "set_causal_slicing") and hasattr(self.config.vae, "slicing"):
            self.vae.set_causal_slicing(**self.config.vae.slicing)

        # Compile vae if needed.
        if self.config.vae.compile:
            self.vae.encode = torch.compile(self.vae.encode, dynamic=True)
            self.vae.decode = torch.compile(self.vae.decode, dynamic=True)

    @log_on_entry
    def configure_text_model(self, device="cpu"):
        # Create text model.
        dtype = getattr(torch, self.config.text.dtype)
        self.text_encoder = TextEncoder(self.config.text)
        self.text_encoder.requires_grad_(False).eval()
        self.text_encoder.to(dtype=dtype)

        # Compile text model if needed.
        if self.config.text.compile:
            self.text_encoder = torch.compile(self.text_encoder)

        if device in [get_device(), "cuda"]:
            self.text_encoder.to(get_device())

        if isinstance(self.config.text.dropout, ListConfig):
            assert len(self.config.text.dropout) == len(self.config.text.models)

    @log_on_entry
    def configure_text_null_embedding(self):
        # Assert null text embedding has the correct dtype.
        dtype = getattr(torch, self.config.text.dtype)

        def _load_embedding(path):
            embedding = torch.load(download(path), map_location=get_device(), mmap=True)
            assert embedding.dtype == dtype, f"Expected dtype {dtype}, but got {embedding.dtype}"
            return embedding

        # Load offline null text embedding.
        if isinstance(self.config.text.offline_null_emb, ListConfig):
            self.text_null_embedding = [
                _load_embedding(path) for path in self.config.text.offline_null_emb
            ]
            if isinstance(self.config.text.dropout, ListConfig):
                assert len(self.config.text.dropout) == len(self.text_null_embedding)
        else:
            self.text_null_embedding = _load_embedding(self.config.text.offline_null_emb)

    # --------------------------------- FSDP -------------------------------- #

    @log_on_entry
    @log_runtime
    def configure_dit_fsdp_model(self):
        from models.dit.blocks import dit_blocks
        from models.dit.nablocks import nadit_blocks
        from models.dit.blocks import dit_blocks as dit_blocks_v2
        from models.dit.nablocks import nadit_blocks as nadit_blocks_v2

        dit_blocks = tuple(
            chain(
                dit_blocks.values(),
                dit_blocks_v2.values(),
                nadit_blocks.values(),
                nadit_blocks_v2.values(),
            )
        )

        # Assert that dit has wrappable blocks.
        assert any(isinstance(m, dit_blocks) for m in self.dit.modules())

        # Define wrap policy on all dit blocks.
        def custom_auto_wrap_policy(module, recurse, *args, **kwargs):
            return recurse or isinstance(module, dit_blocks)

        # Configure FSDP settings.
        device_mesh, fsdp_strategy = self.get_fsdp_sharding_config(
            self.config.dit.fsdp.sharding_strategy,
            self.config.dit.fsdp.get("device_mesh", None),
        )

        settings = dict(
            auto_wrap_policy=custom_auto_wrap_policy,
            sharding_strategy=fsdp_strategy,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            device_id=get_local_rank(),
            use_orig_params=False,
            sync_module_states=True,  # sync param here
            forward_prefetch=True,
            limit_all_gathers=True,
            mixed_precision=MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                buffer_dtype=torch.float32,
            ),
            device_mesh=device_mesh,
            param_init_fn=meta_param_init_fn,
        )

        zero2_mapper = {
            ShardingStrategy.HYBRID_SHARD: ShardingStrategy._HYBRID_SHARD_ZERO2,
            ShardingStrategy.FULL_SHARD: ShardingStrategy.SHARD_GRAD_OP,
        }
        if fsdp_strategy in zero2_mapper and self.config.dit.fsdp.get(
            "skip_reshard_last_block", False
        ):
            # Skip reshard for the last block.
            self.dit.blocks[-1]._wrap_overrides = dict(
                sharding_strategy=zero2_mapper[fsdp_strategy],
            )

        # Apply FSDP.
        self.dit = FullyShardedDataParallel(self.dit, **settings)

        if hasattr(self, "ema"):
            self.ema = FullyShardedDataParallel(self.ema, **settings)
            self.ema.requires_grad_(False)

    @log_on_entry
    def configure_text_fsdp_model(self):
        # If FSDP is not enabled, put text_encoder to GPU and return.
        if not self.config.text.fsdp.enabled:
            self.text_encoder.to(get_device())
            return

        from transformers.models.clip.modeling_clip import CLIPEncoderLayer
        from transformers.models.t5.modeling_t5 import T5Block, T5Model

        text_blocks = (T5Model, T5Block, CLIPEncoderLayer)
        text_blocks_names = (
            "QWenBlock",
            "QWenModel",
            "Qwen2DecoderLayer",
            "Qwen2Model",
        )  # QWen cannot be imported. Use str.

        # Assert that text_encoder has wrappable blocks.
        assert any(
            isinstance(m, text_blocks) or m.__class__.__name__ in text_blocks_names
            for m in self.text_encoder.modules()
        )

        def custom_auto_wrap_policy(module, recurse, *args, **kwargs):
            return (
                recurse
                or isinstance(module, text_blocks)
                or module.__class__.__name__ in text_blocks_names
            )

        # Apply FSDP.
        text_encoder_dtype = getattr(torch, self.config.text.dtype)
        device_mesh, fsdp_strategy = self.get_fsdp_sharding_config(
            self.config.text.fsdp.sharding_strategy,
            self.config.text.fsdp.get("device_mesh", None),
        )
        self.text_encoder = FullyShardedDataParallel(
            module=self.text_encoder,
            auto_wrap_policy=custom_auto_wrap_policy,
            sharding_strategy=fsdp_strategy,
            backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
            device_id=get_local_rank(),
            use_orig_params=False,
            sync_module_states=False,
            forward_prefetch=True,
            limit_all_gathers=True,
            mixed_precision=MixedPrecision(
                param_dtype=text_encoder_dtype,
                reduce_dtype=text_encoder_dtype,
                buffer_dtype=text_encoder_dtype,
            ),
            device_mesh=device_mesh,
        )
        self.text_encoder.to(get_device()).requires_grad_(False)

    def get_fsdp_sharding_config(self, sharding_strategy, device_mesh_config):
        device_mesh = None
        fsdp_strategy = ShardingStrategy[sharding_strategy]
        if (
            fsdp_strategy in [ShardingStrategy._HYBRID_SHARD_ZERO2, ShardingStrategy.HYBRID_SHARD]
            and device_mesh_config is not None
        ):
            device_mesh = init_device_mesh("cuda", tuple(device_mesh_config))
        return device_mesh, fsdp_strategy

    # --------------------------------- MFU --------------------------------- #

    @log_on_entry
    def configure_mfu_model(self):
        self.log_mfu = self.config.writer.get("mfu", False)
        if self.log_mfu:
            self.flops_modules = []
            # Set up timing event.
            self.mfu_start = torch.cuda.Event(enable_timing=True)
            self.mfu_end = torch.cuda.Event(enable_timing=True)

            # Set up flops modules.
            self.dit = Flops(self.dit)
            self.flops_modules.append(self.dit)
            if not self.use_offline_emb:
                self.vae = Flops(self.vae)
                self.flops_modules.append(self.vae)
            if not self.use_offline_emb:
                self.text_encoder = Flops(self.text_encoder)
                self.flops_modules.append(self.text_encoder)

    # -------------------------- MLAO -------------------------- #

    @log_on_entry
    def configure_mlao(self):
        if self.config.training.get("mlao", None) and self.config.dit.gradient_checkpoint:
            initialize_mlao(
                fp32_size=self.config.training.mlao.get("fp32", 1),  
                bf16_size=self.config.training.mlao.get("bf16", 24),  
                max_alloc_mem_ratio=self.config.training.mlao.get("max_alloc_mem_ratio", 0.6),
                prefetch_limit=self.config.training.mlao.get("prefetch_limit", 1),
                debug=self.config.training.mlao.get("debug", False),
            )

            dit_wrap_policy = wrap_strategy_parser(
                self.config.training.mlao.get("wrap_strategy", {})
            )
            recursive_wrap_dit(self.dit, **dit_wrap_policy)

    # ------------------------------ Optimizer ------------------------------ #

    @log_on_entry
    @log_runtime
    def configure_optimizers(self):
        # Create optimizer.
        self.optimizer = AdamW(
            self.dit.parameters(),
            **OmegaConf.to_object(self.config.optimizer),
        )

        # Load state if needed.
        if self.resume:
            set_fsdp_optimizer_states(
                states=self.resume.optimizers["optimizer"].states.load(device="cpu"),
                optimizer=self.optimizer,
                model=self.dit,
            )

        # Create lr schedule.
        self.lr_schedule = create_schedule(self.config.lr_schedule)

    # ------------------------------ Diffusion ------------------------------ #

    def configure_diffusion(self):
        self.schedule = create_schedule_from_config(
            config=self.config.diffusion.schedule,
            device=get_device(),
        )
        self.training_timesteps = create_training_timesteps_from_config(
            config=self.config.diffusion.timesteps.training,
            schedule=self.schedule,
            device=get_device(),
        )
        self.sampling_timesteps = create_sampling_timesteps_from_config(
            config=self.config.diffusion.timesteps.sampling,
            schedule=self.schedule,
            device=get_device(),
        )
        self.sampler = create_sampler_from_config(
            config=self.config.diffusion.sampler,
            schedule=self.schedule,
            timesteps=self.sampling_timesteps,
        )

        self.jskl_loss = JensenShannonDivergence()
        self.hellinger_loss = HellingerDistance()

    # ----------------------------- Dataloaders ----------------------------- #

    @log_runtime
    def configure_dataloaders(self, balance_extra_kwargs=None, **kwargs):
        if balance_extra_kwargs is None:
            balance_extra_kwargs = {}

        self.use_offline_emb = self.config.data.get("offline_emb", False)

        # Load downsample factors.
        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        pt, ph, pw = _triple(self.config.dit.model.patch_size)

        def seq_shape_compute_fn(t, h, w):
            return (t - 1) // vt + 1, h // vs, w // vs

        # For fake dataset.
        kwargs.update(
            fake_txt_seqlen_range=self.config.data.get("fake_txt_seqlen_range", None),
            fake_vid_shape_range=self.config.data.get("fake_vid_shape_range", None),
            latent_channel=self.config.vae.model.latent_channels,
            txt_in_dim=self.config.dit.model.txt_in_dim,
            seq_shape_compute_fn=seq_shape_compute_fn,
            force_compute_text_emb=self.config.data.get("force_compute_text_emb", False),
            vae_dict_identifier=self.config.data.get("vae_dict_identifier", "video_vae_v4_test"),
        )

        # Create dataset.
        self.video_dataset = None
        self.image_dataset = None

        process_func = kwargs.pop("process_func", None)

        def _process_datasets(datasets, process_func=None):
            datasets = process_func(datasets) if process_func else datasets
            if isinstance(datasets, ListConfig):
                return DictConfig({f"dataset_{i}": dataset for i, dataset in enumerate(datasets)})
            if not isinstance(datasets, DictConfig):
                raise ValueError("The input datasets must be of type DictConfig or ListConfig.")
            return datasets

        # Load and merge state_dict of dataloader
        video_dataloader_state_dict = {}
        image_dataloader_state_dict = {}
        video_dataloader_state_dict_all = {}
        image_dataloader_state_dict_all = {}
        if self.resume and self.config.data.get("use_m_dataloader", False):
            if not self.config.data.get("skip_load_ckpt", False):
                video_dataloader_state_dict_all, image_dataloader_state_dict_all = (
                    DataLoader.load_and_merge_ckpts(self.resume.dataloaders)
                )
                if video_dataloader_state_dict_all:
                    video_dataloader_state_dict = {
                        get_data_parallel_rank(): video_dataloader_state_dict_all[
                            get_data_parallel_rank()
                        ]
                    }
                if image_dataloader_state_dict_all:
                    image_dataloader_state_dict = {
                        get_data_parallel_rank(): image_dataloader_state_dict_all[
                            get_data_parallel_rank()
                        ]
                    }

        if self.config.data.get("video"):
            datasets = _process_datasets(
                datasets=self.config.data.video.datasets, process_func=process_func
            )
            if self.config.data.get("use_m_dataloader", False):
                self.video_dataset = CollectionDataset.from_list(
                    datasets=[
                        create_dataset(
                            path=dataset.path,
                            seed=self.seed,
                            state_dict=video_dataloader_state_dict,
                            parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                            text_sampler=create_text_sampler(dataset.text_sampler),
                            system_prompt_sampler=create_text_sampler(
                                dataset.get("system_prompt_sampler")
                            ),
                            video_frame_sampler=create_frame_sampler(dataset.frame_sampler),
                            video_transform=Compose(
                                [
                                    NaResize(
                                        resolution=dataset.resolution,
                                        mode=dataset.get("resize", "area"),
                                        downsample_only=True,
                                    ),
                                    DivisibleCrop((vs * ph, vs * pw)),
                                    Normalize(0.5, 0.5),
                                    Rearrange("t c h w -> c t h w"),
                                ]
                            ),
                            use_offline_emb=self.use_offline_emb,
                            system_prompt_prob=dataset.get("system_prompt_prob", 0.0),
                            overwrite_metafile=self.config.data.get("overwrite_metafile"),
                            dataset_cfg=dataset,
                            version=dataset.get("version", "alchemy_wan"),
                            **kwargs,
                        )
                        for dataset in datasets.values()
                    ],
                    weights=[dataset.weight for dataset in datasets.values()],
                    seed=self.seed,
                    state_dict=video_dataloader_state_dict,
                    name="video",
                )
            else:
                self.video_dataset = CollectionDataset.from_list(
                    datasets=[
                        create_dataset(
                            path=dataset.path,
                            seed=shift_seed(self.seed, i),
                            parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                            text_sampler=create_text_sampler(dataset.text_sampler),
                            system_prompt_sampler=create_text_sampler(
                                dataset.get("system_prompt_sampler")
                            ),
                            video_frame_sampler=create_frame_sampler(dataset.frame_sampler),
                            video_transform=Compose(
                                [
                                    NaResize(
                                        resolution=dataset.resolution,
                                        mode=dataset.get("resize", "area"),
                                        downsample_only=True,
                                    ),
                                    DivisibleCrop((vs * ph, vs * pw)),
                                    Normalize(0.5, 0.5),
                                    Rearrange("t c h w -> c t h w"),
                                ]
                            ),
                            use_offline_emb=self.use_offline_emb,
                            system_prompt_prob=dataset.get("system_prompt_prob", 0.0),
                            key=key,
                            **kwargs,
                        )
                        for i, (key, dataset) in enumerate(datasets.items())
                    ],
                    weights=[dataset.weight for dataset in datasets.values()],
                    seed=self.seed,
                )

        if self.config.data.get("image"):
            datasets = _process_datasets(
                datasets=self.config.data.image.datasets, process_func=process_func
            )
            if self.config.data.get("use_m_dataloader", False):
                self.image_dataset = CollectionDataset.from_list(
                    datasets=[
                        create_dataset(
                            path=dataset.path,
                            seed=self.seed,
                            state_dict=image_dataloader_state_dict,
                            parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                            text_sampler=create_text_sampler(dataset.text_sampler),
                            image_transform=Compose(
                                [
                                    NaResize(
                                        resolution=dataset.resolution,
                                        mode=dataset.get("resize", "area"),
                                        downsample_only=True,
                                    ),
                                    DivisibleCrop((vs * ph, vs * pw)),
                                    Normalize(0.5, 0.5),
                                ]
                            ),
                            use_offline_emb=self.use_offline_emb,
                            overwrite_metafile=self.config.data.get("overwrite_metafile"),
                            dataset_cfg=dataset,
                            **kwargs,
                        )
                        for dataset in datasets.values()
                    ],
                    weights=[dataset.weight for dataset in datasets.values()],
                    seed=self.seed,
                    state_dict=image_dataloader_state_dict,
                    name="image",
                )
            else:
                self.image_dataset = CollectionDataset.from_list(
                    datasets=[
                        create_dataset(
                            path=dataset.path,
                            seed=shift_seed(self.seed, i),
                            parquet_sampler=create_parquet_sampler(dataset.get("parquet_sampler")),
                            text_sampler=create_text_sampler(dataset.text_sampler),
                            image_transform=Compose(
                                [
                                    NaResize(
                                        resolution=dataset.resolution,
                                        mode=dataset.get("resize", "area"),
                                        downsample_only=True,
                                    ),
                                    DivisibleCrop((vs * ph, vs * pw)),
                                    Normalize(0.5, 0.5),
                                ]
                            ),
                            use_offline_emb=self.use_offline_emb,
                            key=key,
                            **kwargs,
                        )
                        for i, (key, dataset) in enumerate(datasets.items())
                    ],
                    weights=[dataset.weight for dataset in datasets.values()],
                    seed=self.seed,
                )

        # Create video dataloader.
        if self.video_dataset is None:
            self.video_dataloader = itertools.cycle([])
        elif self.config.data.get("use_m_dataloader", False):
            self.video_dataloader = DataLoader(
                dataset=self.video_dataset,
                batch_size=None,
                num_workers=self.config.data.video.dataloader.num_workers,
                prefetch_factor=self.config.data.video.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
                name="video",
                state_dict=video_dataloader_state_dict_all,
            )
            self.sp_data_rank_order = self.video_dataloader.sp_data_rank_order
        else:
            self.video_dataloader = DataLoader(
                dataset=self.video_dataset,
                batch_size=None,
                num_workers=self.config.data.video.dataloader.num_workers,
                prefetch_factor=self.config.data.video.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
            )

        # Create image dataloader
        if self.image_dataset is None:
            self.image_dataloader = itertools.cycle([])
        elif self.config.data.get("use_m_dataloader", False):
            self.image_dataloader = DataLoader(
                dataset=self.image_dataset,
                batch_size=None,
                num_workers=self.config.data.image.dataloader.num_workers,
                prefetch_factor=self.config.data.image.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
                name="image",
                state_dict=image_dataloader_state_dict_all,
            )
            self.sp_data_rank_order = self.image_dataloader.sp_data_rank_order
        else:
            self.image_dataloader = DataLoader(
                dataset=self.image_dataset,
                batch_size=None,
                num_workers=self.config.data.image.dataloader.num_workers,
                prefetch_factor=self.config.data.image.dataloader.prefetch_factor,
                pin_memory=True,
                pin_memory_device=str(get_device()),
            )

        # Create data mixer.
        self.datamixer_schedule = create_schedule(
            config=self.config.data.mixer.video_ratio_schedule,
        )

        def attn_seq_shape_compute_fn(t, h, w):
            if self.use_offline_emb:
                return math.ceil(t / pt), h // ph, w // pw
            else:
                return math.ceil(((t - 1) // vt + 1) / pt), h // vs // ph, w // vs // pw

        # Do `iter(dataloader)` to initiate data prefetching.
        self.datamixer = NaMixBatchify(
            video_dataset=iter(self.video_dataloader),
            image_dataset=iter(self.image_dataloader),
            attn_seq_max_length=self.config.data.mixer.attn_seq_max_length,
            video_ratio=self.datamixer_schedule[self.resume.step + 1 if self.resume else 0],
            attn_seq_shape_compute_fn=attn_seq_shape_compute_fn,
            use_offline_emb=self.use_offline_emb,
            video_state_dict=video_dataloader_state_dict,
            image_state_dict=image_dataloader_state_dict,
            vae_spatial_downsample_factor=vs,
        )

        if self.config.data.get("prefetch_batches", 1) > 1:
            self.databalancer = NaLoadBalance(
                datamixer=self.datamixer,
                balance_group_size=self.config.data.get("balance_group_size", get_world_size()),
                prefetch_batches=self.config.data.get("prefetch_batches", 1),
                hid_dim=self.config.dit.model.vid_dim,
                debug=self.config.data.get("debug", False),
                balance_mode=self.config.data.get("balance_mode", None),
                efficiency_info_pkl=self.config.data.get("efficiency_info_pkl", None),
                temperal_window_size=self.config.dit.model.get("temporal_window_size", None),
                temporal_shifted=self.config.dit.model.get("temporal_shifted", None),
                state_dict=(
                    video_dataloader_state_dict
                    if video_dataloader_state_dict
                    else image_dataloader_state_dict
                ),
                **balance_extra_kwargs,
            )
        else:
            self.databalancer = self.datamixer

    def configure_eval_dataloaders(self):
        if not self.config.data.get("eval"):
            return

        # Load downsample factors.
        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        pt, ph, pw = _triple(self.config.dit.model.patch_size)

        # Create dataset.
        self.eval_dataset = None
        eval_data_config = self.config.data.eval
        if eval_data_config.type == "video":
            self.eval_dataset = create_dataset(
                path=eval_data_config.dataset.path,
                seed=self.seed,
                text_sampler=create_text_sampler(eval_data_config.dataset.text_sampler),
                video_frame_sampler=create_frame_sampler(eval_data_config.dataset.frame_sampler),
                video_transform=Compose(
                    [
                        NaResize(
                            resolution=eval_data_config.dataset.resolution,
                            mode=eval_data_config.dataset.get("resize", "area"),
                            downsample_only=True,
                        ),
                        DivisibleCrop((vs * ph, vs * pw)),
                        Normalize(0.5, 0.5),
                        Rearrange("t c h w -> c t h w"),
                    ]
                ),
                use_offline_emb=self.use_offline_emb,
            )

        elif eval_data_config.type == "image":
            self.eval_dataset = create_dataset(
                path=eval_data_config.dataset.path,
                seed=self.seed,
                text_sampler=create_text_sampler(eval_data_config.dataset.text_sampler),
                image_transform=Compose(
                    [
                        NaResize(
                            resolution=eval_data_config.dataset.resolution,
                            mode=eval_data_config.dataset.get("resize", "area"),
                            downsample_only=True,
                        ),
                        DivisibleCrop((vs * ph, vs * pw)),
                        Normalize(mean=0.5, std=0.5),
                    ]
                ),
                use_offline_emb=self.use_offline_emb,
            )
        else:
            raise ValueError("eval dataset type could only be image or video.")

        # Create dataloader.
        self.eval_dataloader = DataLoader(
            dataset=self.eval_dataset,
            batch_size=None,
            num_workers=eval_data_config.dataloader.num_workers,
            prefetch_factor=eval_data_config.dataloader.prefetch_factor,
            pin_memory=True,
            pin_memory_device=str(get_device()),
        )

        def attn_seq_shape_compute_fn(t, h, w):
            if self.use_offline_emb:
                return math.ceil(t / pt), h // ph, w // pw
            else:
                return math.ceil(((t - 1) // vt + 1) / pt), h // vs // ph, w // vs // pw

        self.eval_datamixer = NaBatchify(
            dataset=self.eval_dataloader,
            attn_seq_max_length=self.config.data.mixer.attn_seq_max_length,
            attn_seq_shape_compute_fn=attn_seq_shape_compute_fn,
            use_offline_emb=self.use_offline_emb,
        )

    # ------------------------------ Profiler ------------------------------- #

    def configure_profilers(self):
        self.profiler = None
        if not self.config.get("profiling"):
            return

        # Set scheduler.
        wait = self.config.profiling.get("wait", 30)
        active = self.config.profiling.get("active", 2)
        repeat = self.config.profiling.get("repeat", 1)
        schedule = torch.profiler.schedule(wait=wait, warmup=2, active=active, repeat=repeat)

        # Set profiler.
        self.profiler = Profiler(
            exp_name=self.config.training.name,
            hdfs_dir=self.config.persistence.path,
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=schedule,
            with_stack=True,
            record_shapes=True,
            with_modules=True,
            on_trace_ready=trace_handler,
        )

    # ----------------------------- Accumulator ----------------------------- #

    @log_on_entry
    def configure_accumulators(self):
        self.metrics_avg_accumulator = DistributedAccumulator(mode="avg")
        self.metrics_min_accumulator = DistributedAccumulator(mode="min")
        self.metrics_max_accumulator = DistributedAccumulator(mode="max")
        self.compute_accumulator = DistributedAccumulator(mode="sum")
        self.timesteps_accumulator = TimestepsAccumulator(
            accumulator=DistributedAccumulator(mode="sum"),
            group=get_data_parallel_cpu_group(),
            writer=self.writer,
            training_timesteps=self.training_timesteps,
            num_bin=self.config.writer.wandb.get("shown_bin", 100),
            do_async=self.config.writer.get("async_log_hist", True),
        )

        # Resume compute accumulator.
        if self.resume and "compute" in self.resume.models.keys():
            compute = self.resume.models["compute"].states.load(get_device())["compute"]
            self.logger.info(f"Load previous compute: {compute:.2e} PF-days.")
            compute = compute / get_world_size()
            self.compute_accumulator.add(compute=compute)

    # ------------------------------ Evaluator ------------------------------ #

    @log_on_entry
    def configure_evaluators(self):
        if self.config.get("evaluation") is not None:
            metrics = {}
            for key, metric in self.config.evaluation.metrics.items():
                metrics[key] = create_object(metric).to(get_device())
            self.evaluator = ModifiedMetricCollection(metrics)

    # ------------------------------ Training ------------------------------- #

    @barrier_on_entry
    @log_on_entry
    def training_loop(self):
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
        data_iter = iter(self.databalancer)

        # Start the profiler.
        if self.profiler:
            self.profiler.start()

        # Loop over the dataloader.
        while step < last_step:
            # Start iter timing.
            if self.log_mfu:
                self.mfu_start.record()

            # Get batch.
            dataloading_start_time = time.perf_counter()
            video_ratio = self.datamixer_schedule[step]
            self.datamixer.set_video_ratio(video_ratio)
            video_batch, image_batch = next(data_iter)
            dataloading_time = time.perf_counter() - dataloading_start_time

            if self.use_offline_emb and self.config.data.get("text_embed_slice"):
                for sample in video_batch:
                    if isinstance(sample["text_emb"], list):
                        sample["text_emb"] = sample["text_emb"][0]
                for sample in image_batch:
                    if isinstance(sample["text_emb"], list):
                        sample["text_emb"] = sample["text_emb"][0]

                if len(image_batch) > 0 and "image" in image_batch[0]:
                    images = [sample["image"] for sample in image_batch]
                    latents = self.vae_encode(images)
                    for sample, latent in zip(image_batch, latents, strict=True):
                        sample["latent"] = latent

            # Get data statistics.
            stats_data = self.get_data_statistics(video_batch, image_batch)
            self.metrics_avg_accumulator.add(**stats_data["avg"])
            self.metrics_min_accumulator.add(**stats_data["min"])
            self.metrics_max_accumulator.add(**stats_data["max"])

            # Set seed for prepare_input
            if self.config.data.get("use_m_dataloader", False):
                if self.config.data.get("prefetch_batches", 1) > 1:
                    data_iterationse = self.databalancer.iteration
                else:
                    if self.config.data.get("video"):
                        data_iterationse = self.datamixer.video_dataset.iteration

                    elif self.config.data.get("image"):
                        data_iterationse = self.datamixer.image_dataset.iteration
                    else:
                        assert False
                set_seed(
                    self.seed + self.dp_group_size * data_iterationse + self.dp_rank,
                    same_across_ranks=True,
                )

            # Prepare inputs.
            with enable_flops_accumulate():
                inputs = self.prepare_input(video_batch, image_batch)

            # Get Input token statistics.
            token_stats = self.get_token_statistics(inputs)
            self.metrics_avg_accumulator.add(**token_stats["avg"])
            self.metrics_min_accumulator.add(**token_stats["min"])
            self.metrics_max_accumulator.add(**token_stats["max"])

            # Get timesteps statistics.
            if self.config.writer.interval.get("timesteps", -1) > 0:
                self.timesteps_accumulator.update_timesteps(inputs)

            # Train body.
            for sp_idx, inputs in enumerate(sync_inputs(inputs, self.sp_data_rank_order)):
                # Async all_reduce timesteps.
                if (
                    self.config.writer.interval.get("timesteps", -1) > 0
                    and (step + 1) % self.config.writer.interval.timesteps == 0
                ):
                    self.timesteps_accumulator.reduce_hist(step)

                # Set seed for training_step.
                if self.config.data.get("use_m_dataloader", False):
                    set_seed(
                        self.seed + self.dp_group_size * step + self.dp_rank,
                        same_across_ranks=True,
                    )

                # Only update state_dict of dataloader when
                # batch_data produced by sp_rank be comsumed.
                if self.config.data.get("use_m_dataloader", False):
                    if self.sp_rank == self.sp_data_rank_order[sp_idx]:
                        if self.config.data.get("video"):
                            self.video_dataloader.update_state_dict(video_batch)

                        if self.config.data.get("image"):
                            self.image_dataloader.update_state_dict(image_batch)

                # Train step.
                with enable_flops_accumulate():
                    losses, results = self.training_step(step, **inputs)

                # For detecting faulty machines that cause unexpected NAN.
                if self.config.training.get("nan_detection", False):
                    has_nan = losses["loss/total"].isnan().any()
                    result = has_nan.new_empty(get_world_size())
                    torch.distributed.all_gather_into_tensor(result, has_nan)
                    nan_ranks = result.nonzero(as_tuple=True)[0]
                    execs = (nan_ranks // torch.cuda.device_count()).unique()
                    if get_local_rank() == 0:
                        self.logger.info(
                            f"[NAN detection] "
                            f"nan_ranks={nan_ranks.tolist()} "
                            f"exec_ids={execs.tolist()}"
                        )
                    if has_nan:
                        self.logger.warning(f"{step=} DETECT NAN!! {losses=} {inputs=}")
                        exit(1)

                # Loss backward.
                accumulation = self.config.training.get("gradient_accumulation", 1)
                losses["loss/total"].div(accumulation).backward()

                # Optimizer step.
                stats_optimizer = self.optimizer_step(step)

                # Update ema.
                if hasattr(self, "ema"):
                    for tgt, src in zip(self.ema.parameters(), self.dit.parameters(), strict=True):
                        tgt.data.lerp_(src.data.to(tgt), 1 - self.config.ema.decay)

                # End iter timing, get training mfu.
                if self.log_mfu:
                    self.mfu_end.record()
                    torch.cuda.synchronize()

                # Accumulate metrics for logging.
                stats_latents = self.get_latents_statistics(results)
                stats_mfu, stats_compute, iter_time = self.get_mfu_statistics(step)
                if self.log_mfu and self.config.writer.get("log_mfu_compute_itertime", False):
                    self.logger.info(f"{step=} {stats_mfu}, {stats_compute}, {iter_time}")
                stats_mlao = self.get_mlao_statistics()
                self.metrics_avg_accumulator.add(
                    **losses, **stats_latents, **stats_mfu, **stats_mlao, **stats_optimizer
                )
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

                # Write visuals.
                if (
                    self.config.writer.interval.visuals > 0
                    and (step + 1) % self.config.writer.interval.visuals == 0
                ):
                    video_batch_sp_data_rank, image_batch_sp_data_rank = sync_data(
                        (video_batch, image_batch),
                        self.sp_data_rank_order[sp_idx],
                        name="batch_data",
                    )
                    self.write_visuals(
                        step, video_batch_sp_data_rank, image_batch_sp_data_rank, results
                    )

                # Save checkpoints.
                if (step + 1) % self.config.persistence.interval == 0:
                    is_last_save = step + self.config.persistence.interval >= last_step
                    async_save = self.config.persistence.get("async_save", True)
                    self.save_checkpoint(step, blocking=is_last_save or (not async_save))

                # Validation.
                if (
                    self.config.validation.enabled
                    and (step + 1) % self.config.validation.interval == 0
                ):
                    video_batch_sp_data_rank, image_batch_sp_data_rank = sync_data(
                        (video_batch, image_batch),
                        self.sp_data_rank_order[sp_idx],
                        name="batch_data",
                    )
                    self.validation(
                        step, video_batch_sp_data_rank, image_batch_sp_data_rank, results
                    )

                # Evaluation.
                if (
                    step != 0
                    and self.config.get("evaluation")
                    and (step + 1) % self.config.evaluation.interval == 0
                ):
                    self.evaluate(step)

                # Update progress bar.
                pbar.set_postfix(
                    {
                        "loss": losses["loss/total"].item(),
                        "lr": self.optimizer.param_groups[0]["lr"],
                        "seq": stats_latents["latents/seq_len"],
                        "seq_attn": stats_latents["latents/seq_len_attn"],
                        "img": len(image_batch),
                        "vid": len(video_batch),
                        "ratio": video_ratio,
                        "t_data": dataloading_time,
                        **stats_mfu,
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

        # End the profiler.
        if self.profiler:
            self.profiler.stop()

    def prepare_input(
        self, video_batch: List[Dict[str, Any]], image_batch: List[Dict[str, Any]]
    ) -> Dict[str, Tensor]:

        total_batch = [*video_batch, *image_batch]
        batch_size = len(total_batch)
        video_batch_size = torch.tensor(len(video_batch), device=get_device())
        image_batch_size = torch.tensor(len(image_batch), device=get_device())

        if not self.use_offline_emb:

            # Text embedding.
            text = [sample["text"] for sample in total_batch]
            if isinstance(self.config.text.dropout, ListConfig):
                text = [
                    [t if random.random() >= dropout else "" for t in text]
                    for dropout in self.config.text.dropout
                ]
            else:
                text = [t if random.random() >= self.config.text.dropout else "" for t in text]
            text_embeds, text_shapes = self.text_encode(text)

            # VAE embedding.
            videos = [sample["video"] for sample in video_batch]
            images = [sample["image"] for sample in image_batch]
            latents = self.vae_encode([*videos, *images])
            latents_last = [None] * len(total_batch)
        else:
            device_kwargs = {"device": get_device(), "non_blocking": True}

            # Text embedding.
            def _get_text_embed(sample_emb, text_null_emb, is_sampled):
                return sample_emb.to(**device_kwargs) if is_sampled else text_null_emb

            if isinstance(self.text_null_embedding, list):
                for sample in total_batch:
                    assert len(sample["text_emb"]) == len(self.text_null_embedding)
                if isinstance(self.config.text.dropout, ListConfig):
                    # dropout separately
                    is_sampled_list = [
                        [random.random() >= dropout for _ in total_batch]
                        for dropout in self.config.text.dropout
                    ]
                else:
                    # dropout globally
                    is_sampled_list = [
                        [random.random() >= self.config.text.dropout for _ in total_batch]
                    ] * len(self.text_null_embedding)

                text_embeds = [
                    [
                        _get_text_embed(sample["text_emb"][i], text_null_emb, is_sampled)
                        for sample, is_sampled in zip(total_batch, is_sampled_list[i], strict=True)
                    ]
                    for i, text_null_emb in enumerate(self.text_null_embedding)
                ]

                text_embeds, text_shapes = zip(
                    *[na.flatten(text_embed) for text_embed in text_embeds],
                    strict=True,
                )
                text_embeds = list(text_embeds)
                text_shapes = list(text_shapes)
            else:
                is_sampled_list = [
                    random.random() >= self.config.text.dropout for _ in total_batch
                ]
                text_embeds = [
                    _get_text_embed(sample["text_emb"], self.text_null_embedding, is_sampled)
                    for sample, is_sampled in zip(total_batch, is_sampled_list, strict=True)
                ]
                text_embeds, text_shapes = na.flatten(text_embeds)

            # VAE embedding.
            latents = [sample["latent"].to(**device_kwargs) for sample in total_batch]
            latents_last = [sample.get("latent_last") for sample in total_batch]
            latents_last = [
                latent.to(**device_kwargs) if latent is not None else None
                for latent in latents_last
            ]

        # Sample conditions.
        latents_cond, task_ids = self.sample_conditions(latents, latents_last)

        # Convert variable size tensor list to a single flattened tensor for nadit input.
        latents, latents_shapes = na.flatten(latents)
        latents_cond, _ = na.flatten(latents_cond)

        # Cast latents to fp32 to avoid error.
        latents = latents.float()
        latents_cond = latents_cond.float()

        # Diffusion process.
        noises = torch.randn_like(latents)
        timesteps = self.training_timesteps.sample([batch_size], device=get_device())
        timesteps = self.timestep_transform(timesteps, latents_shapes)
        timesteps_repeated = timesteps.repeat_interleave(latents_shapes.prod(-1))
        latents_noised = self.schedule.forward(latents, noises, timesteps_repeated)

        return {
            "latents": latents,
            "latents_shapes": latents_shapes,
            "latents_cond": latents_cond,
            "latents_noised": latents_noised,
            "noises": noises,
            "timesteps": timesteps,
            "timesteps_repeated": timesteps_repeated,
            "text_embeds": text_embeds,
            "text_shapes": text_shapes,
            "video_batch_size": video_batch_size,
            "image_batch_size": image_batch_size,
            "video_task_ids": task_ids[:video_batch_size],
        }

    def get_loss_by_buckets(
        self, timesteps: Tensor, loss: Tensor, prefix_key: str = "loss"
    ) -> Dict:
        """
        Assign loss to timesteps bins.
        """
        loss_prefix = {
            "loss": "all",
            "loss_t2i": "t2i",
            "loss_t2v": "t2v",
            "loss_i2v": "i2v",
            "loss_v2v": "v2v",
            "loss_i2v_last": "i2v_last",
        }

        buckets_config = self.config.writer.get("buckets", None)
        if buckets_config is None:
            return {}

        loss_buckets = buckets_config.get(loss_prefix[prefix_key], None)
        if loss_buckets is None:
            return {}

        buckets = [0.0] + [float(l) for l in loss_buckets] + [self.config.diffusion.schedule.T]
        results = {}
        for lower, upper in zip(buckets[:-1], buckets[1:], strict=True):
            results[f"{prefix_key}/{lower}-{upper}"] = loss[
                (timesteps >= lower) & (timesteps < upper)
            ].tolist()
        return results

    def training_step(
        self,
        step: int,
        *,
        latents: Tensor,
        latents_shapes: Tensor,
        latents_cond: Tensor,
        latents_noised: Tensor,
        noises: Tensor,
        timesteps: Tensor,
        timesteps_repeated: Tensor,
        text_embeds: Tensor,
        text_shapes: Tensor,
        video_batch_size: Tensor,
        image_batch_size: Tensor,
        video_task_ids: Tensor,
    ):
        # Gather world batch size.
        world_total_batch_size = torch.stack([video_batch_size, image_batch_size])
        world_task_batch_size = torch.stack([(video_task_ids == i).sum() for i in range(4)])

        handler_list = [
            all_reduce(world_total_batch_size, op=ReduceOp.SUM, async_op=True),
            all_reduce(world_task_batch_size, op=ReduceOp.SUM, async_op=True),
        ]

        # DiT model forward.
        pred = self.dit(
            vid=torch.cat([latents_noised, latents_cond], dim=-1),
            txt=text_embeds,
            vid_shape=latents_shapes,
            txt_shape=text_shapes,
            timestep=timesteps,
        ).vid_sample

        latents_pred, noises_pred = self.schedule.convert_from_pred(
            pred=pred,
            pred_type=self.sampler.prediction_type,
            x_t=latents_noised,
            t=timesteps_repeated,
        )

        # Compute mse per sample loss
        loss = F.mse_loss(
            input=self.schedule.convert_to_pred(
                x_0=latents_pred,
                x_T=noises_pred,
                t=timesteps_repeated,
                pred_type=self.config.diffusion.loss.type,
            ),
            target=self.schedule.convert_to_pred(
                x_0=latents,
                x_T=noises,
                t=timesteps_repeated,
                pred_type=self.config.diffusion.loss.type,
            ),
            reduction="none",
        )
        loss = na.unflatten(loss, latents_shapes)
        loss = torch.stack([x.mean() for x in loss])

        # Compute loss weighting based on predefined weight or data ratio
        video_weight = self.config.training.get("video_loss_weight", self.datamixer_schedule[step])
        image_weight = 1 - video_weight

        for handler in handler_list:
            handler.wait()
        world_size = get_world_size() // get_sequence_parallel_world_size()
        world_total_batch_size //= get_sequence_parallel_world_size()
        world_video_batch_size, world_image_batch_size = world_total_batch_size

        # Compute video and image loss separately and sum them by ratio.
        video_batch_loss, image_batch_loss = loss.split([video_batch_size, image_batch_size])
        video_loss = (
            video_batch_loss.sum()
            .div(world_video_batch_size / world_size)
            .nan_to_num()
            .clamp(0.0, 100.0)
        )
        image_loss = (
            image_batch_loss.sum()
            .div(world_image_batch_size / world_size)
            .nan_to_num()
            .clamp(0.0, 100.0)
        )
        total_loss = video_weight * video_loss + image_weight * image_loss

        # Compute video t2v/i2v/v2v task loss separately and sum them by ratio.
        world_task_batch_size //= get_sequence_parallel_world_size()
        task_batch_losses = [video_batch_loss[video_task_ids == i] for i in range(4)]
        task_batch_timesteps = [
            timesteps[:video_batch_size][video_task_ids == i] for i in range(4)
        ]
        task_batch_loss = torch.stack([i.sum() for i in task_batch_losses])

        t2v_loss, i2v_loss, v2v_loss, i2v_last_loss = (
            task_batch_loss.div(world_task_batch_size / world_size).nan_to_num().clamp(0.0, 100.0)
        )
        t2v_ratio, i2v_ratio, v2v_ratio, i2v_last_ratio = (
            world_task_batch_size / world_task_batch_size.sum()
        )
        return (
            {
                "loss/total": total_loss,
                "loss/video": video_loss,
                "loss/image": image_loss,
                **self.get_loss_by_buckets(timesteps, loss),
                "loss_t2i/total": image_loss,
                "loss_t2v/total": t2v_loss,
                "loss_i2v/total": i2v_loss,
                "loss_v2v/total": v2v_loss,
                "loss_i2v_last/total": i2v_last_loss,
                **self.get_loss_by_buckets(
                    timesteps[video_batch_size:], image_batch_loss, "loss_t2i"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[0], task_batch_losses[0], "loss_t2v"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[1], task_batch_losses[1], "loss_i2v"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[2], task_batch_losses[2], "loss_v2v"
                ),
                **self.get_loss_by_buckets(
                    task_batch_timesteps[3], task_batch_losses[3], "loss_i2v_last"
                ),
                "video/t2v_ratio": t2v_ratio,
                "video/i2v_ratio": i2v_ratio,
                "video/v2v_ratio": v2v_ratio,
                "video/i2v_last_ratio": i2v_last_ratio,
                "video/batch_size_world": world_video_batch_size,
                "image/batch_size_world": world_image_batch_size,
            },
            {
                "latents": latents,
                "latents_pred": latents_pred,
                "latents_noised": latents_noised,
                "latents_shapes": latents_shapes,
                "latents_cond": latents_cond,
                "timesteps": timesteps,
            },
        )

    def optimizer_step(self, step: int) -> Dict[str, Any]:
        optimizer_stats = {}

        grad_accu = self.config.training.get("gradient_accumulation", 1)
        grad_clip = self.config.training.get("gradient_clip")

        # Gradient accumulation.
        if (step + 1) % grad_accu == 0:

            # Clip grad norm.
            if grad_clip is not None:
                optimizer_stats["grad_norm"] = self.dit.clip_grad_norm_(grad_clip)

            # Step optimzier.
            apply_lr(self.optimizer, self.lr_schedule, step)
            self.optimizer.step()
            self.optimizer.zero_grad()

        return optimizer_stats

    # -------------------------------- Helper ------------------------------- #

    @torch.no_grad()
    def vae_encode(self, samples: List[Tensor]) -> List[Tensor]:
        use_sample = self.config.vae.get("use_sample", True)
        latents = []
        if len(samples) > 0:
            device = get_device()
            dtype = getattr(torch, self.config.vae.dtype)
            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            # Group samples of the same shape to batches if enabled.
            if self.config.vae.grouping:
                batches, indices = na.pack(samples)
            else:
                batches = [sample.unsqueeze(0) for sample in samples]

            # Vae process by each group.
            for sample in batches:
                sample = sample.to(device, dtype)
                if hasattr(self.vae, "preprocess"):
                    sample = self.vae.preprocess(sample)
                if use_sample:
                    latent = self.vae.encode(sample).latent
                else:
                    # Deterministic vae encode, only used for i2v inference (optionally)
                    latent = self.vae.encode(sample).posterior.mode().squeeze(2)
                latent = latent.unsqueeze(2) if latent.ndim == 4 else latent
                latent = rearrange(latent, "b c ... -> b ... c")
                latent = (latent - shift) * scale
                latents.append(latent)

            # Ungroup back to individual latent with the original order.
            if self.config.vae.grouping:
                latents = na.unpack(latents, indices)
            else:
                latents = [latent.squeeze(0) for latent in latents]

        return latents

    @torch.no_grad()
    def vae_decode(self, latents: List[Tensor]) -> List[Tensor]:
        samples = []
        if len(latents) > 0:
            device = get_device()
            dtype = getattr(torch, self.config.vae.dtype)
            scale = self.config.vae.scaling_factor
            shift = self.config.vae.get("shifting_factor", 0.0)

            if isinstance(scale, ListConfig):
                scale = torch.tensor(scale, device=device, dtype=dtype)
            if isinstance(shift, ListConfig):
                shift = torch.tensor(shift, device=device, dtype=dtype)

            # Group latents of the same shape to batches if enabled.
            if self.config.vae.grouping:
                latents, indices = na.pack(latents)
            else:
                latents = [latent.unsqueeze(0) for latent in latents]

            # Vae process by each group.
            for latent in latents:
                latent = latent.to(device, dtype)
                latent = latent / scale + shift
                latent = rearrange(latent, "b ... c -> b c ...")
                latent = latent.squeeze(2)
                sample = self.vae.decode(latent).sample
                if hasattr(self.vae, "postprocess"):
                    sample = self.vae.postprocess(sample)
                samples.append(sample)

            # Ungroup back to individual sample with the original order.
            if self.config.vae.grouping:
                samples = na.unpack(samples, indices)
            else:
                samples = [sample.squeeze(0) for sample in samples]

        return samples

    @torch.no_grad()
    def text_encode(
        self, texts: List[str]
    ) -> Tuple[Union[Tensor, List[Tensor]], Union[Tensor, List[Tensor]]]:
        # Text encoder forward.
        text_outputs = self.text_encoder(texts)
        # Convert to nadit input format.
        if isinstance(text_outputs.embeddings, list):
            text_embeds = [
                e[m] for e, m in zip(text_outputs.embeddings, text_outputs.masks, strict=True)
            ]
            text_shapes = [m.sum(-1).unsqueeze(-1) for m in text_outputs.masks]
        else:
            text_embeds = text_outputs.embeddings[text_outputs.masks]
            text_shapes = text_outputs.masks.sum(-1).unsqueeze(-1)
        # Return flattened embeddings and shapes.
        return text_embeds, text_shapes

    def sample_conditions(
        self, latents: List[Tensor], latents_last: List[Tensor] = None
    ) -> List[Tensor]:
        tasks = ["t2v", "i2v", "v2v", "i2v_last"]
        p_i2v = self.config.condition.i2v
        p_i2v_last = self.config.condition.get("i2v_last", 0.0)
        p_v2v = self.config.condition.v2v
        p_t2v = 1 - p_i2v - p_v2v - p_i2v_last
        task_ids = random.choices(
            range(len(tasks)), [p_t2v, p_i2v, p_v2v, p_i2v_last], k=len(latents)
        )
        if latents_last is None:
            latents_last = [None] * len(latents)

        # Rollback to i2v if there is no latent_last
        for i in range(len(task_ids)):
            if tasks[task_ids[i]] == "i2v_last" and latents_last[i] is None:
                task_ids[i] = tasks.index("i2v")

        conds = [
            self.get_condition(latent, tasks[task_id], latent_last)
            for latent, latent_last, task_id in zip(latents, latents_last, task_ids, strict=True)
        ]
        return conds, torch.tensor(task_ids, device=get_device())

    def get_condition(self, latent: Tensor, task: str, latent_last: Tensor = None) -> Tensor:
        t, h, w, c = latent.shape
        cond = torch.zeros([t, h, w, c + 1], device=latent.device, dtype=latent.dtype)
        if task == "t2v" or t == 1:
            # t2i or t2v generation.
            return cond
        if task == "i2v" or task == "i2v_last":
            # i2v generation.
            cond[:1, ..., :-1] = latent[:1]
            cond[:1, ..., -1:] = 1.0
            if task == "i2v_last":
                # i2v generation conditioned on last frame.
                cond[-1:, ..., :-1] = latent_last
                cond[-1:, ..., -1:] = 1.0
            return cond
        if task == "v2v":
            # v2v frame extension.
            cond[:2, ..., :-1] = latent[:2]
            cond[:2, ..., -1:] = 1.0
            return cond
        raise NotImplementedError

    def timestep_transform(self, timesteps: Tensor, latents_shapes: Tensor):
        # Skip if not needed.
        if not self.config.diffusion.timesteps.get("transform", False):
            return timesteps

        # Compute resolution.
        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        frames = (latents_shapes[:, 0] - 1) * vt + 1
        heights = latents_shapes[:, 1] * vs
        widths = latents_shapes[:, 2] * vs

        # Compute shift factor.
        def get_lin_function(x1, y1, x2, y2):
            m = (y2 - y1) / (x2 - x1)
            b = y1 - m * x1
            return lambda x: m * x + b

        img_shift_fn = get_lin_function(x1=256 * 256, y1=1.0, x2=1024 * 1024, y2=3.2)
        vid_shift_fn = get_lin_function(x1=256 * 256 * 37, y1=1.0, x2=1280 * 720 * 145, y2=5.0)
        shift = torch.where(
            frames > 1,
            vid_shift_fn(heights * widths * frames),
            img_shift_fn(heights * widths),
        )

        # Shift timesteps.
        timesteps = timesteps / self.schedule.T
        timesteps = shift * timesteps / (1 + (shift - 1) * timesteps)
        timesteps = timesteps * self.schedule.T
        return timesteps

    # -------------------------------- Writer ------------------------------- #

    @torch.no_grad()
    def write_metrics(self, step):
        with timer("get_model_statistics", 0.1):
            stats_model = self.get_model_statistics()
        self.writer.log_metrics(
            step=step,
            metrics={
                **self.metrics_avg_accumulator.get_and_reset(),
                # **self.metrics_min_accumulator.get_and_reset(),
                **self.metrics_max_accumulator.get_and_reset(),
                **stats_model,
                **self.compute_accumulator.get(),
                "lr": self.optimizer.param_groups[0]["lr"],
                "video_ratio": self.datamixer_schedule[step],
                "i2v_ratio": self.config.condition.i2v,
                "v2v_ratio": self.config.condition.v2v,
            },
        )

    @torch.no_grad()
    @global_rank_zero_only
    @log_on_entry
    def write_visuals(self, step, video_batch, image_batch, results):
        # Split video and images.
        def split(samples):
            assert len(samples) == len(video_batch) + len(image_batch)
            return samples[: len(video_batch)], samples[len(video_batch) :]

        # Latents.
        latents = na.unflatten(results["latents"], results["latents_shapes"])
        latents_pred = na.unflatten(results["latents_pred"], results["latents_shapes"])
        latents_noised = na.unflatten(results["latents_noised"], results["latents_shapes"])
        latents_cond = na.unflatten(results["latents_cond"], results["latents_shapes"])
        latents_last = [cond[-1:, ..., :-1] for cond in latents_cond]

        video_latents, image_latents = split(latents)
        video_latents_pred, image_latents_pred = split(latents_pred)
        video_latents_noised, image_latents_noised = split(latents_noised)
        video_latents_cond, image_latents_cond = split(latents_cond)

        # Timesteps
        video_timesteps, image_timesteps = split(results["timesteps"].tolist())

        # Expand image as a single frame video for logging
        def img2vid(img):
            return rearrange(img, "c h w -> c 1 h w") if img.ndim == 3 else img

        # Convert latent channels to a grid for visualization.
        def latent_make_grid(latent):
            latent = rearrange(latent, "t h w c -> c t 1 h w")
            latent = [make_grid(x, nrow=4) for x in latent.unbind(dim=1)]
            latent = torch.stack(latent, dim=1)
            return latent

        # VAE Decode
        additional_stats, additional_captions = {}, {}
        vae_decode_type = self.config.writer.interval.get("vae_decode_type", ["video", "image"])

        if "video" in vae_decode_type:
            # Vae reconstruction.
            video_vae = self.vae_decode(video_latents)
            # Diffusion prediction.
            video_pred = self.vae_decode(video_latents_pred)
            # Original data.
            videos = (
                video_vae if self.use_offline_emb else [sample["video"] for sample in video_batch]
            )
            additional_stats.update(
                {"video/data": videos, "video/pred": video_pred, "video/vae": video_vae}
            )
            additional_captions.update(
                {
                    "video/data": [sample["text"] for sample in video_batch],
                    "video/pred": [f"timesteps: {round(t, 2)}" for t in video_timesteps],
                }
            )
        if "image" in vae_decode_type:
            # Vae reconstruction.
            image_vae = self.vae_decode(image_latents)
            video_last_vae = self.vae_decode(latents_last)
            # Diffusion prediction.
            image_pred = self.vae_decode(image_latents_pred)
            # Original data.
            images = (
                image_vae if self.use_offline_emb else [sample["image"] for sample in image_batch]
            )
            additional_stats.update(
                {
                    "image/data": list(map(img2vid, images)),
                    "image/pred": list(map(img2vid, image_pred)),
                    "image/vae": list(map(img2vid, image_vae)),
                    "video/last_vae": video_last_vae,
                }
            )
            additional_captions.update(
                {
                    "image/data": [sample["text"] for sample in image_batch],
                    "image/pred": [f"timesteps: {round(t, 2)}" for t in image_timesteps],
                }
            )
        if not self.use_offline_emb:
            additional_stats.update(
                {
                    "image/data": [sample["image"] for sample in image_batch],
                    "video/data": [sample["video"] for sample in video_batch],
                }
            )
            additional_captions.update(
                {
                    "image/data": [sample["text"] for sample in image_batch],
                    "video/data": [sample["text"] for sample in video_batch],
                }
            )

        self.writer.log_videos(
            step=step,
            videos={
                "image/latents": list(map(latent_make_grid, image_latents)),
                "image/latents_pred": list(map(latent_make_grid, image_latents_pred)),
                "image/latents_noised": list(map(latent_make_grid, image_latents_noised)),
                "image/latents_cond": list(map(latent_make_grid, image_latents_cond)),
                "video/latents": list(map(latent_make_grid, video_latents)),
                "video/latents_pred": list(map(latent_make_grid, video_latents_pred)),
                "video/latents_noised": list(map(latent_make_grid, video_latents_noised)),
                "video/latents_cond": list(map(latent_make_grid, video_latents_cond)),
                **additional_stats,
            },
            captions={
                "image/latents": [sample["text"] for sample in image_batch],
                "image/latents_pred": [f"timesteps: {round(t, 2)}" for t in image_timesteps],
                "video/latents": [sample["text"] for sample in video_batch],
                "video/latents_pred": [f"timesteps: {round(t, 2)}" for t in video_timesteps],
                **additional_captions,
            },
            value_range=(-1, 1),
            value_format="NCTHW",
            fps=self.config.writer.settings.fps,
        )

    # ------------------------------ Statistics ----------------------------- #

    def get_data_statistics(self, video_batch, image_batch):
        stats_avg, stats_min, stats_max = {}, {}, {}

        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)

        if not self.use_offline_emb:
            # c h w
            image_h = [sample["image"].size(-2) for sample in image_batch]
            image_w = [sample["image"].size(-1) for sample in image_batch]
        else:
            # t h w c
            image_h = [sample["latent"].size(1) * vs for sample in image_batch]
            image_w = [sample["latent"].size(2) * vs for sample in image_batch]
        image_text_len = [len(sample.get("text", "")) for sample in image_batch]

        image_h, image_w, image_text_len = map(
            lambda x: x if len(x) > 0 else [0], (image_h, image_w, image_text_len)
        )
        image_asp = [w / (h + 1e-5) for w, h in zip(image_w, image_h, strict=True)]
        stats_avg.update(
            {
                "image/batch_size_per_rank": len(image_batch),
                "image/height_avg": image_h,
                "image/width_avg": image_w,
                "image/aspect_ratio_avg": image_asp,
                "image/text_len_avg": image_text_len,
            }
        )
        stats_min.update(
            {
                "image/height_min": min(image_h),
                "image/width_min": min(image_w),
                "image/aspect_ratio_min": min(image_asp),
                "image/text_len_min": min(image_text_len),
            }
        )
        stats_max.update(
            {
                "image/height_max": max(image_h),
                "image/width_max": max(image_w),
                "image/aspect_ratio_max": max(image_asp),
                "image/text_len_max": max(image_text_len),
            }
        )

        if not self.use_offline_emb:
            # c t h w
            video_f = [sample["video"].size(-3) for sample in video_batch]
            video_h = [sample["video"].size(-2) for sample in video_batch]
            video_w = [sample["video"].size(-1) for sample in video_batch]
        else:
            # t h w c
            video_f = [sample["latent"].size(0) * vt - (vt - 1) for sample in video_batch]
            video_h = [sample["latent"].size(1) * vs for sample in video_batch]
            video_w = [sample["latent"].size(2) * vs for sample in video_batch]
        video_text_len = [len(sample.get("text", "")) for sample in video_batch]

        video_f, video_h, video_w, video_text_len = map(
            lambda x: x if len(x) > 0 else [0], (video_f, video_h, video_w, video_text_len)
        )
        video_asp = [w / (h + 1e-5) for w, h in zip(video_w, video_h, strict=True)]
        stats_avg.update(
            {
                "video/batch_size_per_rank": len(video_batch),
                "video/frame_avg": video_f,
                "video/height_avg": video_h,
                "video/width_avg": video_w,
                "video/aspect_ratio_avg": video_asp,
                "video/text_len_avg": video_text_len,
            }
        )
        stats_min.update(
            {
                "video/frame_min": min(video_f),
                "video/height_min": min(video_h),
                "video/width_min": min(video_w),
                "video/aspect_ratio_min": min(video_asp),
                "video/text_len_min": min(video_text_len),
            }
        )
        stats_max.update(
            {
                "video/frame_max": max(video_f),
                "video/height_max": max(video_h),
                "video/width_max": max(video_w),
                "video/aspect_ratio_max": max(video_asp),
                "video/text_len_max": max(video_text_len),
            }
        )
        return {"avg": stats_avg, "min": stats_min, "max": stats_max}

    def get_latents_statistics(self, results):
        seq_len = results["latents"].size(0)
        latents_shapes = results["latents_shapes"]
        latents = results["latents"].split(latents_shapes.prod(-1).tolist())
        pt, ph, pw = _triple(self.config.dit.model.patch_size)
        return {
            "latents/mean": [latent.mean() for latent in latents],
            "latents/std": [latent.std() for latent in latents],
            "latents/seq_len": seq_len,
            "latents/seq_len_attn": sum(
                [math.ceil(t / pt) * (h // ph) * (w // pw) for t, h, w in latents_shapes.tolist()]
            ),
        }

    def clean_gpu_memory_statistics(self):
        torch.cuda.reset_max_memory_allocated()
        torch.cuda.reset_max_memory_cached()

    def get_gpu_memory_statistics(self):
        gpu_max_memory_allocated = torch.cuda.max_memory_allocated() / 1e9
        gpu_max_memory_reserved = torch.cuda.max_memory_reserved() / 1e9

        try:
            gpu_alloc_retry = int(
                torch.cuda.memory_summary().split("|\n|")[3].split(":")[-1].strip()
            )
        except Exception:
            gpu_alloc_retry = 0

        return {
            "gpu/max_memory_allocated": gpu_max_memory_allocated,
            "gpu/max_memory_reserved": gpu_max_memory_reserved,
            "gpu/alloc_retry": gpu_alloc_retry,
        }

    def get_model_statistics(self):
        param_mean = [p.detach().mean().item() for p in self.dit.parameters()]
        param_std = [p.detach().std().item() for p in self.dit.parameters()]
        num_buffers = sum(b.numel() for b in self.dit.buffers())
        num_params = sum(p.numel() for p in self.dit.parameters())
        num_params_trainable = sum(p.numel() for p in self.dit.parameters() if p.requires_grad)
        return {
            "model/num_buffers": num_buffers,
            "model/num_params": num_params,
            "model/num_params_trainable": num_params_trainable,
            "model/param_mean_avg": mean(param_mean),
            "model/param_mean_min": min(param_mean),
            "model/param_mean_max": max(param_mean),
            "model/param_std_avg": mean(param_std),
            "model/param_std_min": min(param_std),
            "model/param_std_max": max(param_std),
        }

    def get_mfu_statistics(self, step):
        if not self.log_mfu:
            return {}, {}, {}
        iter_time = self.mfu_start.elapsed_time(self.mfu_end) / 1e3  # seconds
        return get_mfu(iter_time, self.flops_modules, show=step == 0)

    def get_mlao_statistics(self):
        if (manager := get_activation_manager()) is not None:
            return manager.get_statistics()
        return {}

    def get_token_statistics(self, inputs):
        result = {"avg": {}, "min": {}, "max": {}}
        text_shapes = (
            inputs["text_shapes"]
            if isinstance(inputs["text_shapes"], list)
            else [inputs["text_shapes"]]
        )
        lengths = [l.squeeze(-1).tolist() for l in text_shapes]
        for num, length in enumerate(lengths):
            video_text_token_len = length[: inputs["video_batch_size"]]
            image_text_token_len = length[inputs["video_batch_size"] :]
            video_text_token_len, image_text_token_len = map(
                lambda x: x if len(x) > 0 else [0], (video_text_token_len, image_text_token_len)
            )

            result["avg"].update(
                {
                    f"tokenizer_{num}/video_text_token_len_avg": video_text_token_len,
                    f"tokenizer_{num}/image_text_token_len_avg": image_text_token_len,
                }
            )
            result["min"].update(
                {
                    f"tokenizer_{num}/video_text_token_len_min": min(video_text_token_len),
                    f"tokenizer_{num}/image_text_token_len_min": min(image_text_token_len),
                }
            )
            result["max"].update(
                {
                    f"tokenizer_{num}/video_text_token_len_max": max(video_text_token_len),
                    f"tokenizer_{num}/image_text_token_len_max": max(image_text_token_len),
                }
            )
        return result

    # ------------------------------ Inference ------------------------------ #

    @torch.no_grad()
    def validation(self, step, video_batch, image_batch, results):
        max_batch_size = self.config.validation.max_batch_size
        negative_prompt = self.config.validation.negative_prompt

        # Use VAE latents from results to calculate shapes.
        # Split and limit image and video to max_batch_size.
        total_latents = na.unflatten(results["latents"], results["latents_shapes"])
        video_latents = total_latents[: len(video_batch)][:max_batch_size]
        image_latents = total_latents[len(video_batch) :][:max_batch_size]

        video_batch = video_batch[:max_batch_size]
        image_batch = image_batch[:max_batch_size]

        # Inference video.
        video_noises = [torch.randn_like(latent) for latent in video_latents]
        video_noises = sync_data(video_noises, 0, name="video_noises")
        video_noises = [noise.to(get_device()) for noise in video_noises]
        video_conditions = [self.get_condition(latent, task="t2v") for latent in video_latents]
        if not self.use_offline_emb:
            video_texts_pos = [sample["text"] for sample in video_batch]
            video_texts_neg = [negative_prompt] * len(video_texts_pos)
        else:
            if isinstance(self.text_null_embedding, list):
                video_texts_pos = [
                    [text_emb.to(get_device()) for text_emb in sample["text_emb"]]
                    for sample in video_batch
                ]
            else:
                video_texts_pos = [sample["text_emb"].to(get_device()) for sample in video_batch]
            video_texts_neg = [self.text_null_embedding] * len(video_texts_pos)
        video_samples = self.inference(
            noises=video_noises,
            conditions=video_conditions,
            texts_pos=video_texts_pos,
            texts_neg=video_texts_neg,
        )

        # Inference image.
        image_noises = [torch.randn_like(latent) for latent in image_latents]
        image_noises = sync_data(image_noises, 0, name="image_noises")
        image_noises = [noise.to(get_device()) for noise in image_noises]
        image_conditions = [self.get_condition(latent, task="t2i") for latent in image_latents]
        if not self.use_offline_emb:
            image_texts_pos = [sample["text"] for sample in image_batch]
            image_texts_neg = [negative_prompt] * len(image_texts_pos)
        else:
            if isinstance(self.text_null_embedding, list):
                image_texts_pos = [
                    [text_emb.to(get_device()) for text_emb in sample["text_emb"]]
                    for sample in image_batch
                ]
            else:
                image_texts_pos = [sample["text_emb"].to(get_device()) for sample in image_batch]
            image_texts_neg = [self.text_null_embedding] * len(image_texts_pos)
        image_samples = self.inference(
            noises=image_noises,
            conditions=image_conditions,
            texts_pos=image_texts_pos,
            texts_neg=image_texts_neg,
        )
        image_samples = [
            rearrange(sample, "c h w -> c 1 h w") if sample.ndim == 3 else sample
            for sample in image_samples
        ]

        self.writer.log_videos(
            step=step,
            videos={
                "image/validation": image_samples,
                "video/validation": video_samples,
            },
            captions={
                "image/validation": [sample["text"] for sample in image_batch],
                "video/validation": [sample["text"] for sample in video_batch],
            },
            value_range=(-1, 1),
            value_format="NCTHW",
            fps=self.config.writer.settings.fps,
        )

    @torch.no_grad()
    def inference(
        self,
        noises: List[Tensor],
        conditions: List[Tensor],
        texts_pos: Union[List[str], List[Tensor], List[Tuple[Tensor]]],
        texts_neg: Union[List[str], List[Tensor], List[Tuple[Tensor]]],
        cfg_scale: Optional[float] = None,
    ) -> List[Tensor]:
        assert len(noises) == len(conditions) == len(texts_pos) == len(texts_neg)
        batch_size = len(noises)

        # Return if empty.
        if batch_size == 0:
            return []

        # Set cfg scale
        if cfg_scale is None:
            cfg_scale = self.config.diffusion.cfg.scale

        # Text embeddings.
        assert type(texts_pos[0]) is type(texts_neg[0])
        if isinstance(texts_pos[0], str):
            text_pos_embeds, text_pos_shapes = self.text_encode(texts_pos)
            text_neg_embeds, text_neg_shapes = self.text_encode(texts_neg)
        elif torch.is_tensor(texts_pos[0]):
            text_pos_embeds, text_pos_shapes = na.flatten(texts_pos)
            text_neg_embeds, text_neg_shapes = na.flatten(texts_neg)
        else:
            text_pos_embeds, text_pos_shapes = [], []
            text_neg_embeds, text_neg_shapes = [], []
            for pos in zip(*texts_pos, strict=True):
                emb, shape = na.flatten(pos)
                text_pos_embeds.append(emb)
                text_pos_shapes.append(shape)
            for neg in zip(*texts_neg, strict=True):
                emb, shape = na.flatten(neg)
                text_neg_embeds.append(emb)
                text_neg_shapes.append(shape)

        # Flatten.
        latents, latents_shapes = na.flatten(noises)
        latents_cond, _ = na.flatten(conditions)

        # Enter eval mode.
        was_training = self.dit.training
        self.dit.eval()

        # Sampling.
        latents = self.sampler.sample(
            x=latents,
            f=lambda args: classifier_free_guidance_dispatcher(
                pos=lambda: self.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=text_pos_embeds,
                    vid_shape=latents_shapes,
                    txt_shape=text_pos_shapes,
                    timestep=args.t.repeat(batch_size),
                ).vid_sample,
                neg=lambda: self.dit(
                    vid=torch.cat([args.x_t, latents_cond], dim=-1),
                    txt=text_neg_embeds,
                    vid_shape=latents_shapes,
                    txt_shape=text_neg_shapes,
                    timestep=args.t.repeat(batch_size),
                ).vid_sample,
                scale=(
                    cfg_scale
                    if (args.i + 1) / len(self.sampler.timesteps)
                    <= self.config.diffusion.cfg.get("partial", 1)
                    else 1.0
                ),
                rescale=self.config.diffusion.cfg.rescale,
            ),
        )

        # Exit eval mode.
        self.dit.train(was_training)

        # Unflatten.
        latents = na.unflatten(latents, latents_shapes)

        # Vae decode.
        samples = self.vae_decode(latents)
        return samples

    # ----------------------------- Evaluation ------------------------------ #

    @torch.no_grad()
    def evaluate(self, step):
        device = get_device()
        data_type = self.config.data.eval.type
        negative_prompt = self.config.evaluation.negative_prompt

        vt = self.config.vae.model.get("temporal_downsample_factor", 4)
        vs = self.config.vae.model.get("spatial_downsample_factor", 8)
        ch = self.config.vae.model.latent_channels

        # 1. Go through eval dataset.
        for eval_batch in tqdm(
            iterable=self.eval_datamixer,
            disable=get_local_rank() != 0,
            desc="Evaluation",
            dynamic_ncols=True,
        ):

            # 2. Generate samples per prompt from dataset. Use inference method.
            eval_noises = torch.randn(
                size=[
                    len(eval_batch),
                    self.config.evaluation.frames // vt + 1,  # frame size
                    self.config.evaluation.height // vs,  # height
                    self.config.evaluation.width // vs,  # width
                    ch,  # channel
                ],
                device=device,
            ).unbind()
            eval_conditions = [self.get_condition(noise, task="t2v") for noise in eval_noises]

            if not self.use_offline_emb:
                eval_texts_pos = [sample["text"] for sample in eval_batch]
                eval_texts_neg = [negative_prompt] * len(eval_texts_pos)
            else:
                if isinstance(self.text_null_embedding, list):
                    eval_texts_pos = [
                        [text_emb.to(device) for text_emb in sample["text_emb"]]
                        for sample in eval_batch
                    ]
                else:
                    eval_texts_pos = [sample["text_emb"].to(device) for sample in eval_batch]
                eval_texts_neg = [self.text_null_embedding] * len(eval_texts_pos)

            eval_samples = self.inference(
                noises=eval_noises,
                conditions=eval_conditions,
                texts_pos=eval_texts_pos,
                texts_neg=eval_texts_neg,
            )

            eval_samples = torch.stack(eval_samples).float()
            if eval_samples.ndim == 5:
                eval_samples = eval_samples[:, :, : self.config.evaluation.frames]
            eval_samples = eval_samples * 0.5 + 0.5
            eval_targets = torch.stack(
                [sample[data_type].to(device, non_blocking=True) for sample in eval_batch]
            )
            eval_targets = eval_targets * 0.5 + 0.5  # ignored when target info set

            # 3. Pass it to evaluator to accumulator.
            self.evaluator.update(preds=eval_samples, text=eval_texts_pos, target=eval_targets)

        # 4. After going through the entire dataset, get the final metrics from evaluators.
        results = self.evaluator.compute_and_reset()
        results = {f"eval/{key}": value.item() for key, value in results.items()}

        # 5. Write to writer (wandb).
        self.writer.log_metrics(step=step, metrics=results)
        self.logger.info(f"Evaluation Results: {results}")

    # ----------------------------- Persistence ----------------------------- #

    @log_on_entry
    @log_runtime
    def save_checkpoint(self, step, blocking=False):
        self.persistence.save_model(
            step=step,
            name="dit",
            config=self.config.dit.model,
            states=get_model_states(self.dit, sharded=True),
            transform=Flops.unwrap_state_dict,
            process_group=get_model_shard_cpu_intra_group(),
            blocking=blocking,
        )
        if self.log_mfu:
            self.persistence.save_model(
                step=step,
                name="compute",
                config=None,
                states=self.compute_accumulator.get(),
                blocking=blocking,
            )
        if hasattr(self, "ema"):
            self.persistence.save_model(
                step=step,
                name="ema",
                config=self.config.dit.model,
                states=get_model_states(self.ema, sharded=True),
                process_group=get_model_shard_cpu_intra_group(),
                blocking=blocking,
            )
        self.persistence.save_optimizer(
            step=step,
            states=get_fsdp_optimizer_states(
                optimizer=self.optimizer,
                model=self.dit,
                sharded=True,
            ),
            process_group=get_model_shard_cpu_intra_group(),
            blocking=blocking,
        )

        if self.config.data.get("use_m_dataloader", False):
            if self.config.data.get("video"):
                self.persistence.save_dataloaders(
                    step=step,
                    name="video",
                    states=self.video_dataloader.get_state_dict(),
                    blocking=blocking,
                )
        if self.config.data.get("use_m_dataloader", False):
            if self.config.data.get("image"):
                self.persistence.save_dataloaders(
                    step=step,
                    name="image",
                    states=self.image_dataloader.get_state_dict(),
                    blocking=blocking,
                )
