"""Per-process checks for gpu_test.py. The CPU oracle never supplies collective results."""

import argparse
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist

from . import relay
from .distributed import aggregate, exchange, workers
from .live import RoundWriter
from .store import TraceSession, manifest, read_json, read_round, write_json
from .triage import Ranking, rank_groups

AGENTS, ROUNDS, GROUP = 10000, 16, 100
TOLERANCE = 1e-9
SOURCE = 1701


def require(condition, message):
    if not condition:
        raise ValueError(message)


def array(t):
    return t.detach().cpu().numpy()


class MeasuredWorker:
    """Delegate to SwarmLens, recording input sizes and checking each buffer's device."""

    def __init__(self, worker):
        self.base = worker
        self.calls = Counter()
        self.bytes = Counter()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def track(self, key, x):
        require(x.device == torch.device(self.device), f"{key}: wrong device")
        require(x.is_contiguous(), f"{key}: non-contiguous packet")
        self.calls[key] += 1
        self.bytes[key] += x.numel() * x.element_size()

    def sum_in_place(self, x):
        self.track("all_reduce", x)
        self.base.sum_in_place(x)

    def reduce_scatter(self, shard, full):
        self.track("reduce_scatter", full)
        require(shard.device == full.device, "Wrong reduce-scatter destination")
        self.base.reduce_scatter(shard, full)

    def gather(self, x):
        self.track("all_gather", x)
        return self.base.gather(x)


def check_moments(reference, result):
    n, mean, std = result
    require(n == len(reference), "Missing or extra agent")
    x = reference.astype(np.float64)
    errors = {}
    for k, actual, expected in (("mean", mean, x.mean(0)), ("std", std, x.std(0, ddof=0))):
        v = array(actual)
        require(np.isfinite(v).all(), "Non-finite " + k)
        np.testing.assert_allclose(v, expected, atol=TOLERANCE, rtol=0, err_msg=k)
        errors[k] = float(np.abs(v - expected).max())
    return errors


def check_ranking(reference, ranking):
    x = reference.astype(np.float64)
    sd = x.std(0)
    z = np.divide(x - x.mean(0), sd, out=np.zeros_like(x), where=sd > 0)
    scores = np.linalg.norm(z.reshape(len(z), -1), axis=1) / np.sqrt(sd.size)
    blocks = [scores[i : i + GROUP] for i in range(0, len(scores), GROUP)]
    means = np.asarray([b.mean() for b in blocks])
    np.testing.assert_array_equal(array(ranking.sizes), [len(b) for b in blocks])
    np.testing.assert_allclose(array(ranking.means), means, rtol=0, atol=TOLERANCE)
    g, a = ranking.group, ranking.agent
    require(0 <= a < len(scores) and a // GROUP == g, "Winner outside the selected group")
    require(means.max() - means[g] <= TOLERANCE, "Wrong group")
    require(abs(ranking.score - scores[a]) <= TOLERANCE, "Wrong agent score")
    require(blocks[g].max() - scores[a] <= TOLERANCE, "Wrong agent")
    return float(np.abs(array(ranking.means) - means).max())


def uneven_case(w):
    """Ragged row counts, odd feature width, constant column and rank-dependent offsets."""
    n = 51 * w.world + 1
    i = np.arange(n, dtype=np.int64)
    width = 3 * w.world + 1
    x = (i[:, None] * (np.arange(width) + 1) % 37).astype(np.float64)
    x[:, 0] = 9.0
    x[:, 1] = (i % w.world) * 1000
    x[:, 2] = 1e6 + (i % 7) * 0.125
    ids = w.ids(n)
    local = torch.tensor(x[w.rank :: w.world], device=w.device)
    stats = aggregate(local, w)
    errors = check_moments(x, stats)
    np.testing.assert_array_equal(array(exchange(ids.contiguous(), n, w)), i, err_msg="Shuffled IDs")
    return dict(agents=n, width=width, local_rows=len(ids), max_error=errors)


def verify_messages(reconstructed, reference, previous, n, round_no):
    """Check all IDs and the independently reconstructed parent map, even for quiet agents."""
    ids = np.arange(n)
    np.testing.assert_array_equal(reference["ids"], ids)
    parents = np.full((n, 2), -1, dtype=np.int64)
    if round_no > 1:
        parents[:, 0], parents[:, 1] = ids // 2, (ids + n) // 2
    np.testing.assert_array_equal(reference["parents"], parents)
    bits = np.zeros_like(parents) if previous is None else previous[parents]
    np.testing.assert_array_equal(reference["tokens"][:, 1:3], bits, err_msg="Wrong inbox")
    truth = (bits.any(1) | ((ids == SOURCE) & (round_no == 2))).astype(np.int64)
    np.testing.assert_array_equal(reference["output"], truth, err_msg="Bad relay output")
    np.testing.assert_array_equal(reconstructed, truth, err_msg="Incorrect global output order")


def synchronize(w):
    if w.backend == "nccl":
        torch.cuda.synchronize(w.device)


def recorded(root, m, w, viewer=None):
    """Feed real recorded model measurements into the production distributed functions."""
    ids = w.ids(AGENTS)
    index = np.arange(w.rank, AGENTS, w.world)
    np.testing.assert_array_equal(array(ids), index)
    previous = previous_tags = prev_np = None
    results = []
    for r in range(1, ROUNDS + 1):
        row = read_round(root, m, r)
        # Full CPU arrays are a test oracle. The GPU sees only this worker's assigned rows.
        features = np.concatenate((row["residual"], row["heads"]), axis=-1)
        require(features.shape == (AGENTS, 2, 36), "Expected 72 measurements per agent")
        x = torch.as_tensor(features[index], device=w.device)
        outputs = torch.as_tensor(row["output"][index], device=w.device)
        tokens, edges = relay.inputs(ids, r, previous, AGENTS, SOURCE)
        np.testing.assert_array_equal(array(edges), row["parents"][index])
        np.testing.assert_array_equal(array(tokens), row["tokens"][index])
        # Unique per-round tags make swaps visible even when both messages contain a zero.
        tags = exchange(ids + AGENTS * r, AGENTS, w)
        np.testing.assert_array_equal(array(tags), np.arange(AGENTS) + AGENTS * r)
        if previous is not None:
            np.testing.assert_array_equal(
                array(previous_tags[edges]), row["parents"][index] + (r - 1) * AGENTS
            )
        previous_tags = tags
        w.barrier()
        synchronize(w)
        before = w.bytes.total()
        start = perf_counter()
        n, mu, sd = aggregate(x, w)
        ranking = rank_groups(x, ids, mu, sd, AGENTS, group_size=GROUP, worker=w)
        stats_bytes = w.bytes.total() - before
        population = exchange(outputs, AGENTS, w)
        message_bytes = w.bytes.total() - before - stats_bytes
        synchronize(w)
        ms = (perf_counter() - start) * 1000
        full = array(population)
        verify_messages(full, row, prev_np, AGENTS, r)
        errors = check_moments(features, (n, mu, sd))
        errors["group_scores"] = check_ranking(features, ranking)
        if r == 2:
            require(
                ranking.group == 17 and ranking.agent == SOURCE, "First changed agent was not recovered"
            )
        remote = row["parents"] % w.world != np.arange(AGENTS)[:, None] % w.world
        remote = int((remote & (row["parents"] >= 0)).sum())
        results.append(
            dict(
                round=r,
                active=int(full.sum()),
                remote_links=remote,
                group=ranking.group,
                agent=ranking.agent,
                score=ranking.score,
                error=errors,
                local_measurement_bytes=x.numel() * x.element_size(),
                statistics_input_bytes=stats_bytes,
                message_input_bytes=message_bytes,
                compute_exchange_ms=ms,
            )
        )
        if viewer is not None:
            # Report only after timing the collectives and checking the results.
            viewer.log(
                full,
                rounds=ROUNDS,
                phase="Recorded measurements",
                relay=True,
                metrics={
                    "Workers": w.world,
                    "Cross-worker messages": remote,
                    "Top group": ranking.group,
                    "Top agent": ranking.agent,
                    "Largest statistics error": f"{max(errors.values()):.2e}",
                    "Exchange on worker 0": f"{ms:.2f} ms",
                },
            )
        previous, prev_np = population, full
    return results


def live(out, m, w, viewer=None):
    """Optional second run with fresh model computation and the real trace writer."""
    model = relay.load_model(w.device)
    require(next(model.parameters()).device == torch.device(w.device), "Model device mismatch")
    session = TraceSession(
        out,
        model,
        worker=w,
        viewer=viewer,
        model_id=m["model_id"],
        agents=AGENTS,
        rounds=ROUNDS,
        batch_size=256,
        raw_bytes=0,
        experiment=m["experiment"],
        rank_group_size=GROUP,
    )
    previous = None
    for r in range(1, ROUNDS + 1):
        args = relay.inputs(session.ids, r, previous, AGENTS, SOURCE)
        previous = session.step(*args)
    session.finish()


def validate_live(out, source):
    """Run after all workers exit. Check their statistics against actual fresh model rows."""
    from .analysis import report

    checks = report(out, render=False)
    a, b = manifest(out), manifest(source)
    require(a["model_id"] == b["model_id"], "Model fingerprint changed")
    require(checks["max_moment_error"] <= TOLERANCE, "Fresh population statistics mismatch")
    stats = [read_json(out / f"rank-{i:04d}" / "stats.json") for i in range(a["world"])]
    max_delta = 0.0
    max_group_error = 0.0
    for r in range(1, ROUNDS + 1):
        fresh = read_round(out, a, r)
        original = read_round(source, b, r)
        block = stats[0][r - 1]["ranking"]
        require(all(row[r - 1]["ranking"] == block for row in stats), "Live rankings disagree")
        require(block["group_size"] == GROUP, "Wrong live group size")
        peak = Ranking(
            torch.tensor(block["sizes"]),
            torch.tensor(block["means"], dtype=torch.float64),
            block["group"],
            block["agent"],
            block["score"],
        )
        features = np.concatenate((fresh["residual"], fresh["heads"]), axis=-1)
        max_group_error = max(max_group_error, check_ranking(features, peak))
        if r == 2:
            require((peak.group, peak.agent) == (17, SOURCE), "Live source identification failed")
            signal = dict(round=r, group=peak.group, agent=peak.agent, score=peak.score)
        for key in ("tokens", "ids", "output", "parents"):
            np.testing.assert_array_equal(fresh[key], original[key])
        for key in ("residual", "heads", "score"):
            diff = float(np.abs(fresh[key] - original[key]).max())
            require(np.isfinite(diff), "Nonfinite live measurement")
            max_delta = max(max_delta, diff)
    # Rounding differences between CPU and GPU are distinct from errors in collective math.
    return dict(
        backend=a["backend"],
        workers=checks["workers"],
        identical_outputs=checks["spans"],
        first_signal=signal,
        max_group_error=max_group_error,
        max_statistics_error=checks["max_moment_error"],
        max_model_difference=max_delta,
    )


def runtime_identity(w):
    identity = dict(
        rank=w.rank, world=w.world, backend=w.backend, device=w.device, torch=str(torch.__version__)
    )
    if w.backend == "nccl":
        require(dist.is_initialized() and dist.get_backend() == "nccl", "NCCL was not initialized")
        require(
            torch.cuda.current_device() == w.rank == int(os.environ["LOCAL_RANK"]),
            "Each rank must own a different local GPU",
        )
        props = torch.cuda.get_device_properties(w.device)
        identity.update(
            name=props.name,
            uuid=str(getattr(props, "uuid", "")),
            cuda=torch.version.cuda,
            nccl=list(torch.cuda.nccl.version()),
        )
        torch.cuda.reset_peak_memory_stats(w.device)
    return identity


def run(root, out, backend, count, use_live, progress=None):
    torch.set_num_threads(1)
    m = manifest(root)
    require(
        (m["agents"], m["rounds"], m["experiment"]["pulse"]) == (AGENTS, ROUNDS, SOURCE),
        "Use the bundled relay10k trace",
    )
    require(m["model_id"] == "relay-" + relay.fingerprint(), "Checkpoint mismatch")
    with workers(backend, device="cuda" if backend == "nccl" else "cpu") as base:
        require(base.backend == backend and base.world == count >= 2, "Wrong worker count or backend")
        identity = runtime_identity(base)
        w = MeasuredWorker(base)
        uneven = uneven_case(w)
        viewer = RoundWriter(progress) if progress and w.rank == 0 else None
        frames = recorded(root, m, w, viewer)
        if use_live:
            live(out / "live", m, w, viewer)
        synchronize(w)
        if backend == "nccl":
            identity["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(w.device)
        write_json(
            out / f"worker-{w.rank}.json",
            dict(
                identity=identity,
                uneven=uneven,
                frames=frames,
                collective_calls=dict(w.calls),
                input_bytes=dict(w.bytes),
                live=use_live,
            ),
        )
        w.barrier()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--backend", choices=["nccl", "mpi"], required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--progress", type=Path)
    args = parser.parse_args()
    run(args.source, args.out, args.backend, args.count, args.live, args.progress)
