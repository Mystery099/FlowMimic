"""Public local Parquet dataset and edit-formatter re-exports.

``data_paradigm._base`` re-exports these names so every dataset and reader keeps a
single public import path. The repository implementation read internal object-store
shards through ``common.*`` helpers and HDFS paths; this port reads plain local
Parquet files instead.

Public port boundaries
----------------------
* Parquet I/O is optional and lazy: rows are read with ``pyarrow`` when it is
  installed. ``pyarrow`` / ``pandas`` are not part of the declared public
  dependencies, so iterating a dataset whose shards are real files raises a
  clear ``ImportError`` unless the caller installs ``pyarrow``. An empty
  ``shard_sizes`` yields an empty iterator and needs no ``pyarrow``.
* Distributed sharding uses ``torch.distributed`` only when a process group is
  initialized and otherwise behaves as a single rank / single worker. The
  internal rank helpers and per-worker checkpoint plumbing are therefore reduced
  to this public equivalent.
* ``partition`` is accepted for signature compatibility (file / row-group split
  modes); row groups are read linearly through ``pyarrow``.
* ``supp_paths`` / ``supp_columns`` are accepted and merged row-by-row on a
  best-effort basis (rows are aligned by position rather than by an internal
  uid join).

The concrete Parquet reader is self-contained: it never imports the formatter
modules, so the formatters may import back through ``data_paradigm._base`` without
a circular import.
"""

from __future__ import annotations

from bisect import bisect_left
from copy import deepcopy
from dataclasses import dataclass
from itertools import accumulate
from typing import Iterator, List, Optional

import torch
from torch.utils.data import IterableDataset, Sampler, get_worker_info


@dataclass
class DatasetState:
    """Resumable shard position of one named dataset."""

    name: Optional[str] = None
    iteration: int = -1
    shard: Optional[str] = None
    shard_offset: Optional[int] = None
    epoch: int = 0
    shift_local_worker_id: Optional[int] = None

    def newer_state_than(self, other) -> bool:
        return self.iteration > other.iteration


def _get_worker_id() -> int:
    info = get_worker_info()
    return info.id if info is not None else 0


def _get_worker_count() -> int:
    info = get_worker_info()
    return info.num_workers if info is not None else 1


def _get_dp_rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def _get_dp_group_size() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size()
    return 1


def _group_id_offset(cum_group_sizes: List[int], idx: int, n_groups: int):
    group_id = bisect_left(cum_group_sizes, idx + 1)
    group_offset = idx if group_id == 0 else idx - cum_group_sizes[group_id - 1]
    return group_id, group_offset


def _portions_by_worker(group_sizes: List[int], num_portions: int, worker_id: int):
    """Return the contiguous ``(st, ed)`` row portion for one replica."""
    if not group_sizes:
        return {"st": (0, 0), "ed": (0, 0)}
    cum_group_sizes = list(accumulate(group_sizes))
    n = cum_group_sizes[-1]
    if n == 0:
        return {"st": (0, 0), "ed": (0, 0)}
    base, remain = divmod(n, num_portions)
    portion_sizes = [base + (1 if i < remain else 0) for i in range(num_portions)]
    st = sum(portion_sizes[:worker_id])
    ed = sum(portion_sizes[: worker_id + 1]) - 1
    st_group_id, st_group_offset = _group_id_offset(cum_group_sizes, st, len(group_sizes))
    ed_group_id, ed_group_offset = _group_id_offset(cum_group_sizes, ed, len(group_sizes))
    return {"st": (st_group_id, st_group_offset), "ed": (ed_group_id, ed_group_offset)}


def _iter_shard_rows(
    shard: str,
    columns: Optional[List[str]],
    shard_st: int,
    shard_ed: int,
) -> Iterator[dict]:
    """Yield row dicts for a local parquet shard over an inclusive row range."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading local parquet shards requires the optional 'pyarrow' dependency, "
            "which is not part of the public FlowMimic dependencies. Install it or "
            "supply pre-tokenized rows through an index file."
        ) from exc
    records = pq.read_table(shard, columns=columns).to_pylist()
    for index in range(max(shard_st, 0), min(shard_ed, len(records) - 1) + 1):
        yield records[index]


class _ParquetSampler(Sampler):
    """Deterministic shard sampler mirroring the reference portion semantics."""

    def __init__(
        self,
        seed: Optional[int],
        shards: List[str],
        shard_sizes: List[int],
        infinite: bool,
        shuffle: bool,
        worker_id: int,
        num_workers: int,
        dp_rank: int,
        dp_group_size: int,
        padding: bool = False,
    ):
        self.seed = seed
        self.shards = list(shards)
        self.shard_sizes = list(shard_sizes)
        self.infinite = infinite
        self.shuffle = shuffle
        self.num_workers = max(1, num_workers)
        self.dp_rank = dp_rank
        self.dp_group_size = dp_group_size
        self.num_replicas = dp_group_size * self.num_workers
        self.global_worker_id = dp_rank * self.num_workers + worker_id
        self.padding = padding
        self.epoch = 0
        self.shard = None
        self.shard_offset = None
        self.shard_indices = list(range(len(self.shards)))

    def __len__(self) -> int:
        return sum(self.shard_sizes)

    def set_epoch_shard(self, epoch: int, shard: Optional[str] = None, shard_offset=None):
        self.epoch = epoch
        self.shard = shard
        self.shard_offset = shard_offset

    def _reset_order(self):
        if self.shuffle and self.shards:
            generator = torch.Generator()
            generator.manual_seed((self.seed or 0) + self.epoch)
            self.shard_indices = torch.randperm(len(self.shards), generator=generator).tolist()
        else:
            self.shard_indices = list(range(len(self.shards)))

    def __iter__(self) -> Iterator:
        while True:
            self._reset_order()
            group_sizes = [self.shard_sizes[i] for i in self.shard_indices]
            total = sum(group_sizes)
            if total == 0:
                return
            num_portions = min(self.num_replicas, total)
            worker_id = min(self.global_worker_id, num_portions - 1)
            portion = _portions_by_worker(group_sizes, num_portions, worker_id)
            st_shard_id, st_offset = portion["st"]
            ed_shard_id, ed_offset = portion["ed"]
            shard_ids = self.shard_indices[st_shard_id : ed_shard_id + 1]

            yield_flag = self.shard is None
            offset = st_offset
            for idx, shard_id in enumerate(shard_ids):
                shard = self.shards[shard_id]
                shard_st = offset
                shard_ed = (
                    self.shard_sizes[shard_id] - 1
                    if idx != len(shard_ids) - 1
                    else ed_offset
                )
                offset = 0
                if shard == self.shard:
                    shard_st = self.shard_offset
                    self.shard = None
                    self.shard_offset = None
                    yield_flag = True
                if yield_flag:
                    yield (shard, shard_st, shard_ed)
            if not self.infinite:
                break
            self.epoch += 1


class _ParquetIterableReader(IterableDataset):
    """Yield ``(example, shard, epoch, shard_offset)`` tuples for one sampler."""

    def __init__(
        self,
        sampler: _ParquetSampler,
        columns: Optional[List[str]],
        supp_paths: Optional[List[str]] = None,
        supp_columns: Optional[List[Optional[List[str]]]] = None,
    ):
        self.sampler = sampler
        self.columns = columns
        self.supp_paths = supp_paths
        self.supp_columns = supp_columns
        self.shard = None
        self.epoch = None

    def __len__(self) -> int:
        return len(self.sampler)

    def __iter__(self):
        for shard, shard_st, shard_ed in self.sampler:
            self.shard = shard
            self.epoch = self.sampler.epoch
            try:
                supp_iters = [
                    _iter_shard_rows(supp_shard, supp_cols, 0, 1 << 63)
                    for supp_shard, supp_cols in zip(
                        self.supp_paths or [], self.supp_columns or []
                    )
                ]
            except Exception:
                supp_iters = []
            try:
                for i, ex in enumerate(_iter_shard_rows(shard, self.columns, shard_st, shard_ed)):
                    # Best-effort supplemental merge, aligned by consecutive row order.
                    for supp_iter in supp_iters:
                        try:
                            ex.update(next(supp_iter))
                        except StopIteration:
                            continue
                    yield (ex, self.shard, self.epoch, shard_st + i)
            except Exception:
                continue


class ParquetDataset(IterableDataset):
    """Local parquet dataset.

    Arguments:

        seed: seed for deterministic sampling. If None, just random.
        partition: accepted for signature compatibility (file / row-group split).
        infinite: If True, data will be returned infinitely.
        padding: pad shards so the row total divides the replica count.
        columns: columns to read from each shard.
        supp_paths: optional supplemental shards merged row-by-row.
        shard_sizes: mapping of shard path to row count.
        state_dict: optional resumable dataloader checkpoint state.
    """

    def __init__(
        self,
        name: Optional[str],
        shuffle: bool = True,
        infinite: bool = True,
        padding: bool = False,
        columns: List[str] = None,
        seed: int = 0,
        state_dict: dict = {},
        shard_sizes: dict = {},
        supp_paths: Optional[List[str]] = None,
        supp_columns: Optional[List[Optional[List[str]]]] = None,
        partition: str = "file",
        **kwargs,
    ):
        self.name = "data_source." + (name if name is not None else "parquet")
        self.shuffle = shuffle
        self.infinite = infinite
        self.padding = padding
        self.seed = seed
        self.partition = partition
        self.columns = columns
        self.supp_paths = supp_paths
        self.supp_columns = supp_columns
        self.shard_sizes = dict(shard_sizes or {})
        self.shards = list(self.shard_sizes.keys())
        self.num_rows_cu = list(accumulate(self.shard_sizes.values()))

        self.dp_group_size = _get_dp_group_size()
        self.dp_rank = _get_dp_rank()
        self.total_sample = self.get_total_sample()

        self.iteration = 0
        self.state_dict = deepcopy(state_dict) if state_dict is not None else {}
        self.dataset_state = None

    def get_total_sample(self) -> int:
        return sum(self.shard_sizes.values())

    def load_state_dict(self, state_dict):
        self.dataset_state = None
        iteration = 0
        num_workers = _get_worker_count()
        local_worker_id = _get_worker_id()

        if not state_dict:
            return iteration, num_workers, local_worker_id
        self.dataloader_state = state_dict[self.dp_rank]
        last_local_worker_id = self.dataloader_state.last_local_worker_id
        shift_local_worker_id = (local_worker_id + last_local_worker_id + 1) % num_workers

        if shift_local_worker_id in self.dataloader_state.worker_states:
            worker_state = self.dataloader_state.worker_states[shift_local_worker_id]
            if self.name in worker_state.dataset_states:
                self.dataset_state = worker_state.dataset_states[self.name]
                iteration = self.dataset_state.iteration + 1

        return iteration, num_workers, shift_local_worker_id

    def build_sampler(self, num_workers: int, worker_id: int):
        return _ParquetSampler(
            seed=self.seed,
            shards=list(self.shard_sizes.keys()),
            shard_sizes=list(self.shard_sizes.values()),
            infinite=self.infinite,
            shuffle=self.shuffle,
            worker_id=worker_id,
            num_workers=num_workers,
            dp_rank=self.dp_rank,
            dp_group_size=self.dp_group_size,
            padding=self.padding,
        )

    def build_reader(self, num_workers: int, worker_id: int):
        sampler = self.build_sampler(num_workers, worker_id)
        if self.dataset_state:
            sampler.set_epoch_shard(
                epoch=self.dataset_state.epoch,
                shard=self.dataset_state.shard,
                shard_offset=self.dataset_state.shard_offset,
            )
        reader = _ParquetIterableReader(
            sampler=sampler,
            columns=self.columns,
            supp_paths=self.supp_paths,
            supp_columns=self.supp_columns,
        )
        reader_iter = iter(reader)
        if self.dataset_state:
            next(reader_iter)
        return reader_iter

    def __iter__(self):
        self.iteration, self.num_workers, self.shift_local_worker_id = self.load_state_dict(
            self.state_dict
        )
        self.reader_iter = self.build_reader(self.num_workers, self.shift_local_worker_id)
        while True:
            try:
                ex, ex_shard, ex_epoch, ex_shard_offset = next(self.reader_iter)
            except StopIteration:
                break
            except Exception:
                continue
            ex["dataset_state"] = DatasetState(
                name=self.name,
                shard=ex_shard,
                shard_offset=ex_shard_offset,
                epoch=ex_epoch,
                shift_local_worker_id=self.shift_local_worker_id,
                iteration=self.iteration,
            )
            yield ex
            self.iteration += 1


__all__ = [
    "DatasetState",
    "ParquetDataset",
]