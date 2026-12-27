from dataclasses import dataclass
from typing import List, Optional, Union
from omegaconf import ListConfig


@dataclass
class ParallelConfig:
    fsdp_sharding_strategy: Optional[str] = None
    fsdp_device_mesh: Optional[Union[List, ListConfig]] = None
    data_parallel_size: Optional[int] = None
    sequence_parallel_size: Optional[int] = None
    load_balance_group_size: Optional[int] = None
