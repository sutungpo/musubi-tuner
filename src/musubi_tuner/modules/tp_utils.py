"""Minimal Tensor Parallelism (TP) primitives using torch.distributed (NCCL).

Provides the four core operations:
1. broadcast
2. all_reduce
3. all_gather_sequence
4. reduce_scatter_sequence

Plus autograd Function wrappers for Column/Row-Parallel and optional
Sequence-Parallel boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.distributed as dist


@dataclass
class _TPState:
    size: int = 1
    rank: int = 0
    group: dist.ProcessGroup | None = None


_TP_STATE = _TPState()


def init_tp(tp_size: int = 1, group: dist.ProcessGroup | None = None) -> _TPState:
    """Initialize TP state. Call after torch.distributed is initialized (or via torchrun)."""
    global _TP_STATE
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    if tp_size == 1:
        _TP_STATE = _TPState(size=1, rank=0, group=None)
        return _TP_STATE

    if not dist.is_available():
        raise RuntimeError("torch.distributed is required for tp_size > 1")

    if not dist.is_initialized():
        if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
            raise RuntimeError(
                "tp_size > 1 requires torch.distributed to be initialized "
                "(launch with accelerate launch --num_processes 2 or torchrun --nproc_per_node 2)"
            )
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)

    if group is None:
        world_size = dist.get_world_size()
        if world_size != tp_size:
            raise ValueError(f"Pure TP requires world_size == tp_size, got world_size={world_size}, tp_size={tp_size}")
        rank = dist.get_rank()
    else:
        group_size = dist.get_world_size(group=group)
        if group_size != tp_size:
            raise ValueError(f"TP group size ({group_size}) does not match tp_size ({tp_size})")
        rank = dist.get_rank(group=group)

    _TP_STATE = _TPState(size=tp_size, rank=rank, group=group)
    return _TP_STATE


def get_tp_size() -> int:
    return _TP_STATE.size


def get_tp_rank() -> int:
    return _TP_STATE.rank


def get_tp_group() -> dist.ProcessGroup | None:
    return _TP_STATE.group


def is_tp_enabled() -> bool:
    return _TP_STATE.size > 1


# ---------------------------------------------------------------------------
# 4 core distributed operations
# ---------------------------------------------------------------------------


def broadcast(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """Broadcast ``tensor`` from ``src`` (group rank) to all TP ranks."""
    if _TP_STATE.size == 1:
        return tensor
    group = _TP_STATE.group
    src_global = dist.get_global_rank(group, src) if group is not None else src
    buf = tensor if tensor.is_contiguous() else tensor.contiguous()
    dist.broadcast(buf, src=src_global, group=group)
    if buf is not tensor:
        tensor.copy_(buf)
    return tensor


def all_reduce(tensor: torch.Tensor, op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM) -> torch.Tensor:
    """All-reduce ``tensor`` across TP ranks in-place (returns ``tensor``)."""
    if _TP_STATE.size == 1:
        return tensor
    buf = tensor if tensor.is_contiguous() else tensor.contiguous()
    dist.all_reduce(buf, op=op, group=_TP_STATE.group)
    if buf is not tensor:
        tensor.copy_(buf)
    return tensor


def all_gather_sequence(
    tensor: torch.Tensor,
    seq_dim: int = 1,
    unpad_len: int | None = None,
) -> torch.Tensor:
    """Gather a sequence-sharded tensor along ``seq_dim`` across TP ranks."""
    tp_size = _TP_STATE.size
    if tp_size == 1:
        return tensor.narrow(seq_dim, 0, unpad_len) if unpad_len is not None else tensor

    seq_dim = seq_dim % tensor.ndim
    x = tensor.movedim(seq_dim, 0).contiguous()
    out = torch.empty((x.shape[0] * tp_size, *x.shape[1:]), dtype=x.dtype, device=x.device)
    dist.all_gather_into_tensor(out, x, group=_TP_STATE.group)
    out = out.movedim(0, seq_dim)
    if unpad_len is not None:
        out = out.narrow(seq_dim, 0, unpad_len)
    return out.contiguous()


def reduce_scatter_sequence(
    tensor: torch.Tensor,
    seq_dim: int = 1,
    op: dist.ReduceOp.RedOpType = dist.ReduceOp.SUM,
) -> torch.Tensor:
    """Reduce and scatter ``tensor`` along ``seq_dim`` across TP ranks.

    If ``tensor.shape[seq_dim]`` is not divisible by ``tp_size``, zero-pads the
    tail so odd multimodal H3 sequence lengths scatter cleanly.
    """
    tp_size = _TP_STATE.size
    if tp_size == 1:
        return tensor

    seq_dim = seq_dim % tensor.ndim
    x = tensor.movedim(seq_dim, 0)
    seq_len = x.shape[0]
    rem = seq_len % tp_size
    if rem != 0:
        pad_len = tp_size - rem
        pad = torch.zeros((pad_len, *x.shape[1:]), dtype=x.dtype, device=x.device)
        x = torch.cat((x, pad), dim=0)
    x = x.contiguous()

    chunk_len = x.shape[0] // tp_size
    group = _TP_STATE.group
    if dist.get_backend(group) == "nccl":
        out = torch.empty((chunk_len, *x.shape[1:]), dtype=x.dtype, device=x.device)
        dist.reduce_scatter_tensor(out, x, op=op, group=group)
    else:
        # Gloo CPU fallback if tested without GPUs
        dist.all_reduce(x, op=op, group=group)
        start = _TP_STATE.rank * chunk_len
        out = x.narrow(0, start, chunk_len).clone()

    return out.movedim(0, seq_dim).contiguous()


# ---------------------------------------------------------------------------
# Differentiable autograd wrappers
# ---------------------------------------------------------------------------


class _CopyToTPRegion(torch.autograd.Function):
    """Forward: identity. Backward: all_reduce(SUM)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        return x

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        if _TP_STATE.size == 1:
            return grad_output
        return all_reduce(grad_output.clone(), op=dist.ReduceOp.SUM)


class _ReduceFromTPRegion(torch.autograd.Function):
    """Forward: all_reduce(SUM). Backward: identity."""

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if _TP_STATE.size == 1:
            return x
        return all_reduce(x.clone(), op=dist.ReduceOp.SUM)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output


class _GatherFromSPRegion(torch.autograd.Function):
    """Forward: all_gather_sequence. Backward: reduce_scatter_sequence."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, seq_dim: int, unpad_len: int | None) -> torch.Tensor:
        ctx.seq_dim = seq_dim
        return all_gather_sequence(x, seq_dim=seq_dim, unpad_len=unpad_len)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if _TP_STATE.size == 1:
            return grad_output, None, None
        return reduce_scatter_sequence(grad_output, seq_dim=ctx.seq_dim), None, None


class _ReduceScatterToSPRegion(torch.autograd.Function):
    """Forward: reduce_scatter_sequence. Backward: all_gather_sequence."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, seq_dim: int) -> torch.Tensor:
        ctx.seq_dim = seq_dim
        ctx.unpad_len = x.shape[seq_dim]
        return reduce_scatter_sequence(x, seq_dim=seq_dim)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if _TP_STATE.size == 1:
            return grad_output, None
        return all_gather_sequence(grad_output, seq_dim=ctx.seq_dim, unpad_len=ctx.unpad_len), None


def copy_to_tp_region(x: torch.Tensor) -> torch.Tensor:
    return _CopyToTPRegion.apply(x) if _TP_STATE.size > 1 else x


def reduce_from_tp_region(x: torch.Tensor) -> torch.Tensor:
    return _ReduceFromTPRegion.apply(x) if _TP_STATE.size > 1 else x


def gather_from_sp_region(x: torch.Tensor, seq_dim: int = 1, unpad_len: int | None = None) -> torch.Tensor:
    return _GatherFromSPRegion.apply(x, seq_dim, unpad_len) if _TP_STATE.size > 1 else x


def reduce_scatter_to_sp_region(x: torch.Tensor, seq_dim: int = 1) -> torch.Tensor:
    return _ReduceScatterToSPRegion.apply(x, seq_dim) if _TP_STATE.size > 1 else x

def _slice_sp_chunk(tensor: torch.Tensor, seq_dim: int) -> tuple[torch.Tensor, int]:
    tp_size = _TP_STATE.size
    tp_rank = _TP_STATE.rank
    seq_dim = seq_dim % tensor.ndim
    orig_len = tensor.shape[seq_dim]
    rem = orig_len % tp_size
    if rem != 0:
        pad_shape = list(tensor.shape)
        pad_shape[seq_dim] = tp_size - rem
        pad = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
        tensor = torch.cat((tensor, pad), dim=seq_dim)
    chunk_len = tensor.shape[seq_dim] // tp_size
    # .clone() detaches from the full [B, S, D] storage so it can be freed immediately
    return tensor.narrow(seq_dim, tp_rank * chunk_len, chunk_len).clone(), orig_len


class _ScatterToSPRegion(torch.autograd.Function):
    """Forward: slice local SP chunk (padded if needed). Backward: all_gather_sequence."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, seq_dim: int) -> torch.Tensor:
        ctx.seq_dim = seq_dim
        chunk, orig_len = _slice_sp_chunk(x, seq_dim)
        ctx.orig_len = orig_len
        return chunk

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if _TP_STATE.size == 1:
            return grad_output, None
        return all_gather_sequence(grad_output, seq_dim=ctx.seq_dim, unpad_len=ctx.orig_len), None


class _GatherFromSPToReplicated(torch.autograd.Function):
    """Forward: all_gather_sequence. Backward: slice local SP chunk (1x grad for replicated consumers)."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, seq_dim: int, unpad_len: int | None) -> torch.Tensor:
        ctx.seq_dim = seq_dim
        return all_gather_sequence(x, seq_dim=seq_dim, unpad_len=unpad_len)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if _TP_STATE.size == 1:
            return grad_output, None, None
        chunk, _ = _slice_sp_chunk(grad_output, ctx.seq_dim)
        return chunk, None, None


def scatter_to_sp_region(x: torch.Tensor, seq_dim: int = 1) -> torch.Tensor:
    return _ScatterToSPRegion.apply(x, seq_dim) if _TP_STATE.size > 1 else x


def gather_sp_to_replicated(x: torch.Tensor, seq_dim: int = 1, unpad_len: int | None = None) -> torch.Tensor:
    return _GatherFromSPToReplicated.apply(x, seq_dim, unpad_len) if _TP_STATE.size > 1 else x