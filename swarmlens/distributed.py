"""Synchronous *round* collectives. A rank hosts many logical agents."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class Worker:
    rank: int = 0
    world: int = 1
    device: str = "cpu"
    backend: str = "local"

    def barrier(self):
        if self.backend == "mpi":
            from mpi4py import MPI

            MPI.COMM_WORLD.Barrier()
        elif self.world > 1:
            dist.barrier()

    def sum_in_place(self, x):
        if self.backend == "mpi":
            from mpi4py import MPI

            MPI.COMM_WORLD.Allreduce(MPI.IN_PLACE, x.numpy(), op=MPI.SUM)
        else:
            dist.all_reduce(x, op=dist.ReduceOp.SUM)

    def reduce_scatter(self, shard, full):
        if self.backend == "mpi":
            from mpi4py import MPI

            MPI.COMM_WORLD.Reduce_scatter_block(full.numpy(), shard.numpy(), op=MPI.SUM)
        else:
            dist.reduce_scatter_tensor(shard, full, op=dist.ReduceOp.SUM)

    def gather(self, x):
        if self.backend == "mpi":
            from mpi4py import MPI

            result = x.new_empty((self.world, len(x)))
            MPI.COMM_WORLD.Allgather(x.numpy(), result.numpy())
            return list(result.unbind())
        buffers = [torch.empty_like(x) for _ in range(self.world)]
        dist.all_gather(buffers, x)
        return buffers

    def ids(self, n):
        return torch.arange(self.rank, n, self.world, device=self.device, dtype=torch.long)


@contextmanager
def workers(backend="auto", device="auto"):
    if backend == "mpi":
        if device == "cuda":
            raise ValueError("The mpi4py adapter is CPU-only")
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        if comm.size < 2:
            raise RuntimeError("Use mpirun -np 2 or more for the MPI backend")
        yield Worker(comm.rank, comm.size, "cpu", "mpi")
        return
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if backend not in {"gloo", "nccl", "auto"} or device not in {"cpu", "cuda", "auto"}:
        raise ValueError("unknown backend or device")
    if backend == "nccl" and device == "cpu" or backend == "gloo" and device == "cuda":
        raise ValueError("Use CPU with Gloo or CUDA with NCCL")
    use_cuda = (
        device == "cuda"
        or backend == "nccl"
        or (device == "auto" and backend == "auto" and torch.cuda.is_available())
    )
    if use_cuda and (not torch.cuda.is_available() or local >= torch.cuda.device_count()):
        raise RuntimeError(
            "CUDA unavailable for this worker. NCCL needs one visible GPU per local rank."
        )
    if world == 1 and backend != "auto":
        raise RuntimeError("Explicit distributed backend needs torchrun --nproc-per-node=2 or more")
    if use_cuda:
        torch.cuda.set_device(local)
    device = f"cuda:{local}" if use_cuda else "cpu"
    backend = ("nccl" if use_cuda else "gloo") if world > 1 else "local"
    if backend == "nccl" and not dist.is_nccl_available():
        raise RuntimeError("The installed torch build does not include NCCL")
    if world > 1:
        dist.init_process_group(backend, timeout=timedelta(seconds=180))
    try:
        yield Worker(rank, world, device, backend)
    finally:
        if world > 1:
            dist.destroy_process_group()


def aggregate(local, worker=None):
    """Return population moments for [local agents, ...] on the input device.

    All workers use the same feature layout. A two-pass variance avoids E[x²]-E[x]².
    Only reduced moments leave a rank, never full caches.
    """
    x = torch.as_tensor(local, dtype=torch.float64)
    if x.ndim < 2 or not all(x.shape[1:]):
        raise ValueError("Expected [agents, ...features]")
    worker = worker or Worker()
    world = worker.world
    total = torch.cat((x.new_tensor([len(x)]), x.sum(0).flatten()))
    if world > 1:
        worker.sum_in_place(total)
    if not total[0].item() or not torch.isfinite(total).all():
        raise ValueError("Empty or non-finite activation population")
    avg = total[1:].view(x.shape[1:]) / total[0]
    m2 = ((x - avg) ** 2).sum(0).flatten()
    if world > 1:
        padded = torch.nn.functional.pad(m2, (0, (-m2.numel()) % world)).contiguous()
        shard = padded.new_empty(padded.numel() // world)
        worker.reduce_scatter(shard, padded)
        # Each rank owns a disjoint block of the final standard deviations.
        shard.div_(total[0]).sqrt_()
        parts = worker.gather(shard)
        sd = torch.cat(parts)[: m2.numel()]
    else:
        sd = (m2 / total[0]).sqrt()
    return int(total[0].item()), avg, sd.view_as(avg)


def exchange(local_tokens, n, worker=None):
    """Reconstruct outputs in agent order from strided assignment, including ragged tails."""
    worker = worker or Worker()
    world = worker.world
    rank = worker.rank
    if local_tokens.ndim != 1 or len(local_tokens) != len(range(rank, n, world)):
        raise ValueError("Token count does not match strided agent assignment")
    if world == 1:
        return local_tokens
    size = (n + world - 1) // world
    packet = torch.nn.functional.pad(local_tokens, (0, size - len(local_tokens)), value=-1).contiguous()
    buffers = worker.gather(packet)
    return torch.stack(buffers, dim=1).flatten()[:n]
