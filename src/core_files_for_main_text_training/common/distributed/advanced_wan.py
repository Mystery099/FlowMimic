"""
Advanced distributed functions for sequence parallel.
"""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import ShardingStrategy
from .basic import get_global_rank, get_world_size
from .dataclass import ParallelConfig
from typing import Any, List, Optional, Tuple, Union
from torch import Tensor

_DATA_PARALLEL_CPU_GROUP = None
_MODEL_SHARD_CPU_INTRA_GROUP = None
_LOAD_BALANCE_CPU_GROUP = None
_LOAD_BALANCE_GPU_GROUP = None
_DATA_PARALLEL_GROUP = None
_SEQUENCE_PARALLEL_GROUP = None
_SEQUENCE_PARALLEL_CPU_GROUP = None
_CFG_PARALLEL_GROUP = None
_CFG_PARALLEL_CPU_GROUP = None

def init_data_paralle_group(data_parallel_size: int):
    """
    Initialize process group of data parallel.
    """
    global _DATA_PARALLEL_GROUP
    global _DATA_PARALLEL_CPU_GROUP

    assert dist.is_initialized()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    num_group = world_size // data_parallel_size
    for i in range(num_group):
        start_rank = i * data_parallel_size
        end_rank = (i + 1) * data_parallel_size
        ranks = range(start_rank, end_rank)
        group = dist.new_group(ranks)
        cpu_group = dist.new_group(ranks, backend="gloo")
        if rank in ranks:
            _DATA_PARALLEL_GROUP = group
            _DATA_PARALLEL_CPU_GROUP = cpu_group

def init_model_shard_group(
    *,
    sharding_strategy: ShardingStrategy,
    device_mesh: Optional[DeviceMesh] = None,
):
    """
    Initialize process group of model sharding.
    """
    global _MODEL_SHARD_INTER_GROUP
    global _MODEL_SHARD_INTRA_GROUP
    global _MODEL_SHARD_CPU_INTER_GROUP
    global _MODEL_SHARD_CPU_INTRA_GROUP
    assert dist.is_initialized()
    world_size = dist.get_world_size()
    if device_mesh is not None:
        num_shards_per_group = device_mesh.shape[1]
    elif sharding_strategy == ShardingStrategy.NO_SHARD:
        num_shards_per_group = 1
    elif sharding_strategy in [
        ShardingStrategy.HYBRID_SHARD,
        ShardingStrategy._HYBRID_SHARD_ZERO2,
    ]:
        num_shards_per_group = torch.cuda.device_count()
    else:
        num_shards_per_group = world_size
    num_groups = world_size // num_shards_per_group
    device_mesh = torch.arange(get_world_size()).view(num_groups, num_shards_per_group)

    for ranks in device_mesh.tolist():
        gpu_group = dist.new_group(ranks, backend="nccl")
        cpu_group = dist.new_group(ranks, backend="gloo")
        if get_global_rank() in ranks:
            _MODEL_SHARD_INTRA_GROUP = gpu_group
            _MODEL_SHARD_CPU_INTRA_GROUP = cpu_group

    for ranks in device_mesh.t().tolist():
        gpu_group = dist.new_group(ranks, backend="nccl")
        cpu_group = dist.new_group(ranks, backend="gloo")
        if get_global_rank() in ranks:
            _MODEL_SHARD_INTER_GROUP = gpu_group
            _MODEL_SHARD_CPU_INTER_GROUP = cpu_group

def get_fsdp_sharding_config(sharding_strategy, device_mesh_config):
    device_mesh = None
    fsdp_strategy = ShardingStrategy[sharding_strategy]
    if (
        fsdp_strategy in [ShardingStrategy._HYBRID_SHARD_ZERO2, ShardingStrategy.HYBRID_SHARD]
        and device_mesh_config is not None
    ):
        device_mesh = init_device_mesh("cuda", tuple(device_mesh_config))
    return device_mesh, fsdp_strategy

def get_data_parallel_group() -> Optional[dist.ProcessGroup]:
    """
    Get data parallel process group.
    """
    return _DATA_PARALLEL_GROUP

def get_cfg_parallel_group() -> Optional[dist.ProcessGroup]:
    """
    Get CFG parallel process group.
    """
    return _CFG_PARALLEL_GROUP


def get_cfg_cpu_group() -> Optional[dist.ProcessGroup]:
    """
    Get CFG parallel CPU process group.
    """
    return _CFG_PARALLEL_CPU_GROUP

def get_sequence_parallel_group() -> Optional[dist.ProcessGroup]:
    """
    Get sequence parallel process group.
    """
    return _SEQUENCE_PARALLEL_GROUP


def get_sequence_parallel_cpu_group() -> Optional[dist.ProcessGroup]:
    """
    Get sequence parallel CPU process group.
    """
    return _SEQUENCE_PARALLEL_CPU_GROUP


def get_data_parallel_rank() -> int:
    """
    Get data parallel rank.
    """
    group = get_data_parallel_group()
    return dist.get_rank(group) if group else get_global_rank()


def get_data_parallel_world_size() -> int:
    """
    Get data parallel world size.
    """
    group = get_data_parallel_group()
    return dist.get_world_size(group) if group else get_world_size()


def get_sequence_parallel_rank() -> int:
    """
    Get sequence parallel rank.
    """
    group = get_sequence_parallel_group()
    return dist.get_rank(group) if group else 0


def get_sequence_parallel_world_size() -> int:
    """
    Get sequence parallel world size.
    """
    group = get_sequence_parallel_group()
    return dist.get_world_size(group) if group else 1


def get_cfg_parallel_rank() -> int:
    """
    Get CFG parallel rank.
    """
    group = get_cfg_parallel_group()
    return dist.get_rank(group) if group else 0


def get_cfg_parallel_world_size() -> int:
    """
    Get CFG parallel world size.
    """
    group = get_cfg_parallel_group()
    return dist.get_world_size(group) if group else 1


def get_model_shard_cpu_group() -> Optional[dist.ProcessGroup]:
    """
    Get the CPU process group of model sharding.
    """
    return _MODEL_SHARD_CPU_GROUP


def init_unified_parallel(unified_parallel_size):
    global _SEQUENCE_PARALLEL_GROUP
    global _SEQUENCE_PARALLEL_CPU_GROUP

    if unified_parallel_size == 1:
        return

    assert dist.is_initialized()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    assert world_size % unified_parallel_size == 0
    data_parallel_size = world_size // unified_parallel_size

    for i in range(data_parallel_size):
        # build unified parallel group
        start_rank = i * unified_parallel_size
        end_rank = start_rank + unified_parallel_size
        unified_parallel_ranks = range(start_rank, end_rank)
        unified_parallel_group = dist.new_group(unified_parallel_ranks)
        unified_parallel_cpu_group = dist.new_group(unified_parallel_ranks, backend="gloo")
        if rank in unified_parallel_ranks:
            _SEQUENCE_PARALLEL_GROUP = unified_parallel_group
            _SEQUENCE_PARALLEL_CPU_GROUP = unified_parallel_cpu_group


def get_unified_parallel_group():
    global _SEQUENCE_PARALLEL_GROUP
    return _SEQUENCE_PARALLEL_GROUP


def get_unified_parallel_cpu_group():
    global _SEQUENCE_PARALLEL_CPU_GROUP
    return _SEQUENCE_PARALLEL_CPU_GROUP


def get_unified_parallel_rank():
    group = get_unified_parallel_group()
    return dist.get_rank(group) if group else 0


def get_unified_parallel_world_size():
    group = get_unified_parallel_group()
    return dist.get_world_size(group) if group else 1


def is_unified_parallel_initialized():
    group = get_unified_parallel_group()
    return group is not None


def init_sequence_parallel(sequence_parallel_size: int):
    """
    Initialize sequence parallel.
    """
    global _DATA_PARALLEL_GROUP
    global _SEQUENCE_PARALLEL_GROUP
    global _SEQUENCE_PARALLEL_CPU_GROUP
    assert dist.is_initialized()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    data_parallel_size = world_size // sequence_parallel_size
    for i in range(data_parallel_size):
        start_rank = i * sequence_parallel_size
        end_rank = (i + 1) * sequence_parallel_size
        ranks = range(start_rank, end_rank)
        group = dist.new_group(ranks)
        cpu_group = dist.new_group(ranks, backend="gloo")
        if rank in ranks:
            _SEQUENCE_PARALLEL_GROUP = group
            _SEQUENCE_PARALLEL_CPU_GROUP = cpu_group


def pad_tensor(x: Tensor, dim: int, padding_size: int):
    shape = list(x.shape)
    shape[dim] = padding_size
    pad = torch.zeros(shape, dtype=x.dtype, device=x.device)
    return torch.cat([x, pad], dim=dim)


class Slice(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, group: dist.ProcessGroup, local_input: Tensor, dim: int, scale_grad: bool) -> Tensor:
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        seq_world_size = dist.get_world_size(group)
        ctx.seq_world_size = seq_world_size
        ctx.dim = dim
        ctx.scale_grad = scale_grad
        dim_size = local_input.shape[dim]
        if not ctx.group:
            return local_input
        return local_input.split(dim_size // seq_world_size, dim=dim)[ctx.rank].contiguous()

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[None, Tensor, None]:
        if not ctx.group:
            return None, grad_output, None, None
        dim_size = list(grad_output.size())
        split_size = dim_size[0]
        dim_size[0] = dim_size[0] * ctx.seq_world_size
        output = torch.empty(dim_size, dtype=grad_output.dtype, device=torch.cuda.current_device())
        dist.all_gather_into_tensor(output, grad_output, group=ctx.group)
        if ctx.scale_grad:
            output = output / ctx.seq_world_size
        return (None, torch.cat(output.split(split_size), dim=ctx.dim), None, None)


def gather_outputs(
    x: Tensor,
    gather_dim: int,
    padding_dim: Optional[int] = None,
    unpad_dim_size: Optional[int] = None,
    scale_grad=True,
):
    """
    A func to gather the outputs for the model result in sequence parallel
    """
    group = get_unified_parallel_group()
    if not group:
        return x
    x = Gather.apply(group, x, gather_dim, scale_grad)
    if padding_dim is not None:
        x = unpadding_tensor_for_seqeunce_parallel(x, padding_dim, unpad_dim_size)
    return x


def unpadding_tensor_for_seqeunce_parallel(x: Tensor, dim: int, unpadded_dim_size: int):
    """
    A func to remove the padding part of the tensor based on its original shape
    """
    group = get_unified_parallel_group()
    if group is None:
        return x
    sp_world = get_unified_parallel_world_size()
    if unpadded_dim_size % sp_world == 0:
        return x
    padding_size = sp_world - (unpadded_dim_size % sp_world)
    assert (padding_size + unpadded_dim_size) % sp_world == 0
    return unpad_tensor(x, dim=dim, padding_size=padding_size)


def gather_seq_scatter_heads_qkv(
    qkv_tensor: Tensor,
    seq_dim: int,
    unpadded_dim_size: Optional[int] = None,
    restore_shape: bool = True,
    async_op: bool = False,
):
    """
    A func to sync splited qkv tensor
    qkv_tensor: the tensor we want to do alltoall with. The last dim must
        be the projection_idx, which we will split into 3 part. After
        spliting, the gather idx will be projecttion_idx + 1
    seq_dim: gather_dim for all2all comm
    restore_shape: if True, output will has the same shape length as input
    """
    group = get_unified_parallel_group()
    if not group:
        return qkv_tensor
    world = get_unified_parallel_world_size()
    orig_shape = qkv_tensor.shape
    scatter_dim = qkv_tensor.dim()
    bef_all2all_shape = list(orig_shape)
    qkv_proj_dim = bef_all2all_shape[-1]
    bef_all2all_shape = bef_all2all_shape[:-1] + [3, qkv_proj_dim // 3]
    qkv_tensor = qkv_tensor.view(bef_all2all_shape)
    if async_op:
        return SeqAllToAll.apply(group, qkv_tensor, scatter_dim, seq_dim, async_op)
    else:
        qkv_tensor = SeqAllToAll.apply(group, qkv_tensor, scatter_dim, seq_dim, async_op)

        if restore_shape:
            out_shape = list(orig_shape)
            out_shape[seq_dim] *= world
            out_shape[-1] = qkv_proj_dim // world
            qkv_tensor = qkv_tensor.view(out_shape)

        # remove padding
        if unpadded_dim_size and unpadded_dim_size % world != 0:
            padding_size = qkv_tensor.size(seq_dim) - unpadded_dim_size
            qkv_tensor = unpad_tensor(qkv_tensor, seq_dim, padding_size)

        return qkv_tensor


class SeqAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        local_input: Tensor,
        scatter_dim: int,
        gather_dim: int,
        async_op: bool,
    ) -> Tensor:
        ctx.group = group
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.async_op = async_op
        return all_to_all_tensor(local_input, scatter_dim, gather_dim, group, async_op)

    @staticmethod
    def backward(ctx: Any, *grad_output: Tensor) -> Tuple[None, Tensor, None, None]:
        if ctx.async_op:
            input_t = torch.cat(grad_output[1:], dim=ctx.gather_dim).contiguous()
        else:
            input_t = grad_output[0]
        return (
            None,
            all_to_all_tensor(input_t, ctx.gather_dim, ctx.scatter_dim, ctx.group, False),
            None,
            None,
            None,
            None,
        )


def all_to_all_tensor(
    x: Tensor,
    scatter_dim: int,
    gather_dim: int,
    group: dist.ProcessGroup,
    async_op: bool = False,
):
    if scatter_dim <= 1 and gather_dim <= 1:
        return _all_to_all_single(x, scatter_dim, gather_dim, group, async_op)
    else:
        return _all_to_all(x, scatter_dim, gather_dim, group, async_op)


def _all_to_all(
    local_input: Tensor,
    scatter_dim: int,
    gather_dim: int,
    group: dist.ProcessGroup,
    async_op: bool = False,
):
    seq_world_size = dist.get_world_size(group)
    input_list = [t.contiguous() for t in torch.tensor_split(local_input, seq_world_size, scatter_dim)]
    output_list = [torch.empty_like(input_list[0]) for _ in range(seq_world_size)]
    comm = dist.all_to_all(output_list, input_list, group=group, async_op=async_op)
    if async_op:

        def wait():
            comm.wait()
            return torch.cat(output_list, dim=gather_dim).contiguous()

        return wait
    return torch.cat(output_list, dim=gather_dim).contiguous()


def _all_to_all_single(x: Tensor, scatter_dim: int, gather_dim: int, group: dist.ProcessGroup, async_op: bool = False):
    """
    A function to do all-to-all on the first two dim
    """
    sp_world_size = dist.get_world_size(group)
    assert scatter_dim <= 1, "scatter_dim must be 0 or 1 when using all_to_all_single!"
    assert gather_dim <= 1, "gather_dim must be 0 or 1 when using all_to_all_single!"
    if scatter_dim != 0:
        gather_dim_bef = x.shape[gather_dim]
        scatter_dim_bef = x.shape[scatter_dim]
        x = (
            x.reshape([gather_dim_bef, sp_world_size, scatter_dim_bef // sp_world_size] + list(x.shape[2:]))
            .transpose(0, 1)
            .reshape([gather_dim_bef * sp_world_size, scatter_dim_bef // sp_world_size] + list(x.shape[2:]))
            .contiguous()
        )

    output = torch.empty_like(x)
    comm = dist.all_to_all_single(output, x.contiguous(), group=group, async_op=async_op)

    if async_op:

        def wait():
            comm.wait()
            if scatter_dim == 0:
                return torch.cat(output.split(x.size(0) // sp_world_size), dim=gather_dim)
            else:
                return output

        return wait

    if scatter_dim == 0:
        output = torch.cat(output.split(x.size(0) // sp_world_size), dim=gather_dim)
    return output


def gather_heads_scatter_seq(x: Tensor, head_dim: int, seq_dim: int) -> Tensor:
    """
    A func to sync attention result with alltoall in sequence parallel
    """
    group = get_unified_parallel_group()
    if not group:
        return x
    dim_size = x.size(seq_dim)
    sp_world = get_unified_parallel_world_size()
    if dim_size % sp_world != 0:
        padding_size = sp_world - (dim_size % sp_world)
        x = pad_tensor(x, seq_dim, padding_size)
    return SeqAllToAll.apply(group, x, seq_dim, head_dim, False)


def unpad_tensor(x: Tensor, dim: int, padding_size: int):
    slc = [slice(None)] * len(x.shape)
    slc[dim] = slice(0, -padding_size)
    return x[slc]


class Gather(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        group: dist.ProcessGroup,
        local_input: Tensor,
        dim: int,
        grad_scale: Optional[bool] = False,
    ) -> Tensor:
        ctx.group = group
        ctx.rank = dist.get_rank(group)
        ctx.dim = dim
        ctx.grad_scale = grad_scale
        seq_world_size = dist.get_world_size(group)
        ctx.seq_world_size = seq_world_size
        dim_size = list(local_input.size())
        split_size = dim_size[0]
        ctx.part_size = dim_size[dim]
        dim_size[0] = dim_size[0] * seq_world_size
        output = torch.empty(dim_size, dtype=local_input.dtype, device=torch.cuda.current_device())
        dist.all_gather_into_tensor(output, local_input.contiguous(), group=ctx.group)
        return torch.cat(output.split(split_size), dim=dim)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> Tuple[None, Tensor]:
        if ctx.grad_scale:
            grad_output = grad_output * ctx.seq_world_size
        return (
            None,
            grad_output.split(ctx.part_size, dim=ctx.dim)[ctx.rank].contiguous(),
            None,
            None,
        )


def _conv_gather(input_, dim, frame_length):
    cp_size = get_unified_parallel_world_size()

    # Bypass the function if context parallel is 1
    if cp_size == 1:
        return input_

    cpu_group = get_unified_parallel_cpu_group()
    gpu_group = get_unified_parallel_group()
    cp_rank = get_unified_parallel_rank()

    split_size = [None for _ in range(cp_size)]
    dist.all_gather_object(split_size, input_.size(dim), group=cpu_group)

    max_input_size = list(input_.shape[:dim]) + [max(split_size)] + list(input_.shape[dim + 1 :])
    tensor_list = [torch.empty(size=max_input_size, dtype=input_.dtype, device=input_.device)
                   for _ in range(cp_size)]

    slc = [[slice(None)] * dim + [slice(0, size)] + \
           [slice(None)] * (len(input_.shape) - dim - 1) for size in split_size]
    tensor_list[cp_rank][slc[cp_rank]] = input_.contiguous()
    dist.all_gather(tensor_list, tensor_list[cp_rank], group=gpu_group)
    for rank in range(cp_size):
        tensor_list[rank] = tensor_list[rank][slc[rank]]

    output = torch.cat(tensor_list, dim=dim)
    output = slice_tensor(output, dim, 0, frame_length)

    # output = output.contiguous()
    return output


def _conv_split(input_, dim):
    cp_size = get_unified_parallel_world_size()
    # assert cp_world_size <= input_.size(dim)

    # Bypass the function if context parallel is 1
    if cp_size == 1:
        return input_

    cp_rank = get_unified_parallel_rank()

    padding_size = input_.size(dim) % cp_size
    split_size = [(input_.size(dim) // cp_size) + (rank < padding_size) for rank in range(cp_size)]
    idxs = [sum(split_size[:i]) for i in range(cp_size + 1)]

    if split_size[cp_rank] > 0: # padding required
        output = slice_tensor(input_, dim, idxs[cp_rank], idxs[cp_rank + 1])
    else:
        output = slice_tensor(input_, dim, 0, 1)

    # output = output.contiguous()
    return output


class _ConvolutionGatherFromContextParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, dim, frame_length, scale_grad):
        ctx.dim = dim
        ctx.scale_grad = scale_grad
        return _conv_gather(input_, dim, frame_length)

    @staticmethod
    def backward(ctx, grad_output):
        cp_size = get_unified_parallel_world_size()
        if ctx.scale_grad:
            grad_output = grad_output * cp_size
        return _conv_split(grad_output, ctx.dim), None, None, None


class _ConvolutionScatterToContextParallelRegion(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, dim, scale_grad):
        ctx.dim = dim
        ctx.frame_length = input_.size(dim)
        ctx.scale_grad = scale_grad
        return _conv_split(input_, dim)

    @staticmethod
    def backward(ctx, grad_output):
        cp_size = get_unified_parallel_world_size()
        if ctx.scale_grad:
            grad_output = grad_output / cp_size
        return _conv_gather(grad_output, ctx.dim, ctx.frame_length), None, None


def conv_gather_from_context_parallel_region(input_, dim, frame_length, scale_grad=True):
    return _ConvolutionGatherFromContextParallelRegion.apply(input_, dim, frame_length, scale_grad)


def conv_scatter_to_context_parallel_region(input_, dim, scale_grad=True):
    return _ConvolutionScatterToContextParallelRegion.apply(input_, dim, scale_grad)


def get_neighbor_rank(offset):
    cp_size = get_unified_parallel_world_size()
    global_rank = dist.get_rank()
    group_index = global_rank // cp_size
    cp_rank = get_unified_parallel_rank()
    return group_index * cp_size + (cp_rank + offset) % cp_size


def slice_tensor(tensor, dim, start, end):
    indices = slice(start, end)
    return tensor[(slice(None),) * dim + (indices,)]


def _pass_from_previous_rank(input_, dim, kernel_size):
    # Bypass the function if kernel size is 1
    if kernel_size == 1:
        return input_

    cp_size = get_unified_parallel_world_size()
    cp_rank = get_unified_parallel_rank()
    gpu_group = get_unified_parallel_group()

    if cp_size == 1:
        return torch.cat([slice_tensor(input_, dim, 0, 1).clone()] * (kernel_size - 1) + [input_], dim=dim)

    send_dst = get_neighbor_rank(1)
    recv_src = get_neighbor_rank(-1)

    frame_length = input_.shape[dim]
    memory_list = [input_.new_empty((*input_.shape[:dim], 1, *input_.shape[dim + 1:]))
                   for i in range(kernel_size - 1)]

    if cp_rank == 0:
        for i in range(1, kernel_size):
            send_tensor = slice_tensor(input_, dim, frame_length - i, frame_length - i + 1).clone() \
                if (i <= frame_length) else slice_tensor(input_, dim, 0, 1).clone()
            recv_tensor = memory_list[kernel_size - 1 - i]

            send_op = dist.P2POp(dist.isend, send_tensor, send_dst, group=gpu_group)
            recv_op = dist.P2POp(dist.irecv, recv_tensor, recv_src, group=gpu_group)
            reqs = dist.batch_isend_irecv([send_op, recv_op])
            for req in reqs:
                req.wait()

        input_ = torch.cat([slice_tensor(input_, dim, 0, 1)] * (kernel_size - 1) + [input_], dim=dim)
    else:
        for i in range(1, kernel_size):
            send_tensor = slice_tensor(input_, dim, frame_length - i, frame_length - i + 1).clone() \
                if (i <= frame_length) else memory_list[(kernel_size - 1) - (i - frame_length)].clone()
            recv_tensor = memory_list[kernel_size - 1 - i]

            send_op = dist.P2POp(dist.isend, send_tensor, send_dst, group=gpu_group)
            recv_op = dist.P2POp(dist.irecv, recv_tensor, recv_src, group=gpu_group)
            reqs = dist.batch_isend_irecv([send_op, recv_op])
            for req in reqs:
                req.wait()

        input_ = torch.cat([*memory_list, input_], dim=dim)

    return input_


def _drop_from_previous_rank(input_, dim, kernel_size):
    # Bypass the function if kernel size is 1
    if kernel_size == 1:
        return input_

    cp_size = get_unified_parallel_world_size()
    cp_rank = get_unified_parallel_rank()
    gpu_group = get_unified_parallel_group()

    frame_length = input_.shape[dim]
    if cp_size == 1:
        return slice_tensor(input_, dim, kernel_size - 1, frame_length)

    send_dst = get_neighbor_rank(-1)
    recv_src = get_neighbor_rank(1)

    for i in range(0, kernel_size - 1):
        send_tensor = slice_tensor(input_, dim, i, i + 1).clone()
        recv_tensor = input_.new_empty((*input_.shape[:dim], 1, *input_.shape[dim + 1:]))

        send_op = dist.P2POp(dist.isend, send_tensor, send_dst, group=gpu_group)
        recv_op = dist.P2POp(dist.irecv, recv_tensor, recv_src, group=gpu_group)
        reqs = dist.batch_isend_irecv([send_op, recv_op])
        for req in reqs:
            req.wait()

        if cp_rank != cp_size - 1:
            slice_tensor(input_, dim, frame_length - kernel_size + 1 + i,
                         frame_length - kernel_size + 1 + (i + 1)).add_(recv_tensor)

    input_ = slice_tensor(input_, dim, kernel_size - 1, frame_length)
    return input_


class _ConvolutionPassFromPreviousRank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_, dim, kernel_size):
        ctx.dim = dim
        ctx.kernel_size = kernel_size
        return _pass_from_previous_rank(input_, dim, kernel_size)

    @staticmethod
    def backward(ctx, grad_output):
        return _drop_from_previous_rank(grad_output, ctx.dim, ctx.kernel_size), None, None


def conv_pass_from_last_rank(input_, dim, kernel_size):
    return _ConvolutionPassFromPreviousRank.apply(input_, dim, kernel_size)


def init_model_shard_cpu_group(sharding_strategy: str, device_mesh: Optional[Tuple] = None):
    """
    Initialize CPU process group of model sharding.
    """
    global _MODEL_SHARD_CPU_GROUP
    assert dist.is_initialized()
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    if device_mesh is not None:
        num_shards_per_group = device_mesh[1]
    elif "HYBRID" in sharding_strategy:
        num_shards_per_group = min(8, world_size)
    else:
        num_shards_per_group = world_size
    num_groups = world_size // num_shards_per_group
    for i in range(num_groups):
        start_rank = i * num_shards_per_group
        end_rank = (i + 1) * num_shards_per_group
        ranks = range(start_rank, end_rank)
        cpu_group = dist.new_group(ranks, backend="gloo")
        if rank in ranks:
            _MODEL_SHARD_CPU_GROUP = cpu_group

def init_cfg_parallel(rank_generator):
    """
    Initialize classifier free guidance parallel.
    """
    global _DATA_PARALLEL_GROUP
    global _CFG_PARALLEL_GROUP
    global _CFG_PARALLEL_CPU_GROUP
    assert dist.is_initialized()

    group_ranks = rank_generator.get_ranks("cfg")
    rank = dist.get_rank()
    
    for ranks in group_ranks:
        group = dist.new_group(ranks)
        cpu_group = dist.new_group(ranks, backend="gloo")
        if rank in ranks:
            _CFG_PARALLEL_GROUP = group
            _CFG_PARALLEL_CPU_GROUP = cpu_group


def cfg_all_gather(
        world_size, input_: torch.Tensor, dim: int = 0, separate_tensors: bool = False
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        world_size = world_size
        # Bypass the function if we are using only 1 GPU.
        if world_size == 1:
            return input_
        assert (
            -input_.dim() <= dim < input_.dim()
        ), f"Invalid dim ({dim}) for input tensor with shape {input_.size()}"
        if dim < 0:
            # Convert negative dim to positive.
            dim += input_.dim()
        # Allocate output tensor.
        input_size = input_.size()
        output_tensor = torch.empty(
            (world_size,) + input_size, dtype=input_.dtype, device=input_.device
        )
        # All-gather.
        torch.distributed.all_gather_into_tensor(
            output_tensor, input_, group=get_cfg_parallel_group()
        )
        if dim != 0:
            output_tensor = output_tensor.movedim(0, dim)

        if separate_tensors:
            tensor_list = [
                output_tensor.view(-1)
                .narrow(0, input_.numel() * i, input_.numel())
                .view_as(input_)
                for i in range(world_size)
            ]
            return tensor_list
        else:
            input_size = list(input_.size())
            input_size[dim] = input_size[dim] * world_size
            # Reshape
            output_tensor = output_tensor.reshape(input_size)
            return output_tensor

def get_data_parallel_cpu_group() -> dist.ProcessGroup:
    """
    Get data parallel cpu process group.
    """
    assert _DATA_PARALLEL_CPU_GROUP is not None
    return _DATA_PARALLEL_CPU_GROUP

def get_model_shard_cpu_intra_group() -> Optional[dist.ProcessGroup]:
    """
    Get the CPU intra process group of model sharding.
    """
    return _MODEL_SHARD_CPU_INTRA_GROUP


def init_process_groups(parallel_config: ParallelConfig):
    # Init data parallel.
    if parallel_config.data_parallel_size and parallel_config.data_parallel_size >= 1:
        init_data_paralle_group(
            data_parallel_size=parallel_config.data_parallel_size,
        )

    # Init model sharding process group for FSDP.
    if parallel_config.fsdp_sharding_strategy:
        device_mesh, fsdp_strategy = get_fsdp_sharding_config(
            sharding_strategy=parallel_config.fsdp_sharding_strategy,
            device_mesh_config=parallel_config.fsdp_device_mesh,
        )
        init_model_shard_group(sharding_strategy=fsdp_strategy, device_mesh=device_mesh)

    # Init process group for sequence parallel.
    if parallel_config.sequence_parallel_size and parallel_config.sequence_parallel_size > 1:
        init_sequence_parallel(sequence_parallel_size=parallel_config.sequence_parallel_size)

def get_model_shard_cpu_inter_group() -> Optional[dist.ProcessGroup]:
    """
    Get the CPU inter process group of model sharding.
    """
    return _MODEL_SHARD_CPU_INTER_GROUP


def get_load_balance_cpu_group() -> Optional[dist.ProcessGroup]:
    """
    Get the CPU process group for load_balance.
    """
    return _LOAD_BALANCE_CPU_GROUP

def get_load_balance_gpu_group() -> Optional[dist.ProcessGroup]:
    """
    Get the GPU process group for load_balance.
    """
    return _LOAD_BALANCE_GPU_GROUP


def init_load_balance_process_group(
    balance_group_size: int = 8,
):
    """
    Initialize process group for load_balance.
    """
    global _LOAD_BALANCE_CPU_GROUP
    global _LOAD_BALANCE_GPU_GROUP
    assert dist.is_initialized()

    dp_group_size = get_data_parallel_world_size()
    dp_group = get_data_parallel_group()
    num_group = dp_group_size // balance_group_size
    data_parallel_ranks = dist.get_process_group_ranks(dp_group)
    rank = get_global_rank()
    for i in range(num_group):
        start_rank = i * balance_group_size
        end_rank = (i + 1) * balance_group_size
        ranks = data_parallel_ranks[start_rank:end_rank]
        group = dist.new_group(ranks)
        cpu_group = dist.new_group(ranks, backend="gloo")
        if rank in ranks:
            _LOAD_BALANCE_GPU_GROUP = group
            _LOAD_BALANCE_CPU_GROUP = cpu_group