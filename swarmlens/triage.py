"""Use global statistics to locate a group and an agent without collecting all vectors."""

from dataclasses import dataclass

import torch

from .distributed import Worker


@dataclass
class Ranking:
    sizes: torch.Tensor
    means: torch.Tensor
    group: int
    agent: int
    score: float


def rank_groups(local, ids, mean, std, population, *, group_size=100, worker=None):
    """Score each row against global moments and send only group totals and one candidate.

    Rows are in the same strided order as Worker.ids. Groups are contiguous ID ranges.
    Constant coordinates contribute zero. Ties go to the lowest ID.
    """
    w = worker or Worker()
    if group_size < 1 or population < w.world or len(local) != len(ids):
        raise ValueError("Invalid population, partition, or group size")
    if ids.ndim != 1 or local.shape[1:] != mean.shape or mean.shape != std.shape:
        raise ValueError("Mismatched IDs or moment shapes")
    if local.device != ids.device or local.device != mean.device or local.device != std.device:
        raise ValueError("Statistics and local rows must share a device")
    if not torch.equal(ids, w.ids(population)):
        raise ValueError("Expected a complete strided partition in agent order")
    mask = std > 0
    z = (local.double() - mean) / torch.where(mask, std, 1.0)
    scores = torch.where(mask, z, 0.0).flatten(1).square().mean(1).sqrt()
    group_ids = ids // group_size
    groups = (population + group_size - 1) // group_size
    counts = torch.bincount(group_ids, minlength=groups)
    sums = scores.new_zeros(groups).scatter_add_(0, group_ids, scores)
    totals = torch.stack((counts.double(), sums))
    if w.world > 1:
        w.sum_in_place(totals)
    if (totals[0] <= 0).any() or not torch.isfinite(totals).all():
        raise ValueError("Missing group or invalid measurement")
    group_means = totals[1] / totals[0]
    # Equal within rounding error across different reduction orders.
    best = torch.nonzero(group_means >= group_means.max() - 1e-12)[0, 0]
    in_group = group_ids == best
    local_scores = scores.masked_fill(~in_group, -1.0)
    peak = local_scores.max()
    which = torch.nonzero(local_scores >= peak - 1e-12)[0, 0]
    candidate = torch.stack((local_scores[which], ids[which].double()))
    candidates = torch.stack(w.gather(candidate)) if w.world > 1 else candidate[None, :]
    winners = candidates[:, 0] >= candidates[:, 0].max() - 1e-12
    slot = candidates[:, 1].masked_fill(~winners, float("inf")).argmin()
    return Ranking(
        totals[0].long(), group_means, int(best), int(candidates[slot, 1]), float(candidates[slot, 0])
    )
