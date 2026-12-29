"""Versioned trace format. One writer per rank. A completion marker is committed last."""

import json
import os
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from .backends import TransformerLensBackend, observe_batches
from .distributed import Worker, aggregate, exchange
from .triage import rank_groups

SCHEMA = 1


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def save_npz(path, items):
    tmp = path.with_name(path.name + ".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **{k: v.detach().cpu().numpy() for k, v in items.items()})
    os.replace(tmp, path)
    return path.stat().st_size


def shard_path(root, rank, r, raw=False):
    name = "raw" if raw else "events"
    return Path(root) / f"rank-{rank:04d}" / f"{name}-{r:04d}.npz"


def span(r, agent):
    return f"R{r:02d}-A{agent:05d}"


def manifest(root):
    m = read_json(Path(root) / "run.json")
    if m["schema"] != SCHEMA or not (Path(root) / "complete.json").exists():
        raise ValueError("Unsupported or incomplete run")
    return m


def read_round(root, m, r, include_raw=False):
    """Join strided shards by stable logical ID and check the population."""
    if not 1 <= r <= m["rounds"]:
        raise ValueError("Round outside this trace")
    chunks = []
    for rank in range(m["world"]):
        row = load_npz(shard_path(root, rank, r))
        if not np.array_equal(row["ids"], np.arange(rank, m["agents"], m["world"])):
            raise ValueError("Missing, misplaced or duplicate agent")
        if include_raw and row["kept"].any():
            raw = load_npz(shard_path(root, rank, r, True))
            if not np.array_equal(np.sort(raw["index"]), np.flatnonzero(row["kept"])):
                raise ValueError("Invalid raw index")
            i = raw["index"]
            np.testing.assert_allclose(raw["residual"][:, :, -1], row["residual"][i], atol=1e-5)
            np.testing.assert_allclose(
                np.linalg.norm(raw["z"][:, :, -1], axis=-1), row["heads"][i], atol=1e-5
            )
        chunks.append(row)
    joined = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    ix = joined["ids"].argsort()
    return {k: v[ix] for k, v in joined.items()}


class TraceSession:
    """Reusable synchronous adapter. One dense logical agent ID per row and round.

    Call step() on every rank with local tokens and parent IDs from the prior round.
    The result is the global vector of greedy output IDs for your orchestrator.
    """

    def __init__(
        self,
        root,
        model,
        *,
        model_id,
        agents,
        rounds,
        worker=None,
        layers=None,
        batch_size=256,
        raw_bytes=8 * 1024**2,
        probe_heads=False,
        experiment=None,
        rank_group_size=None,
        viewer=None,
    ):
        worker = worker or Worker()
        if agents < worker.world or rounds < 1 or raw_bytes < 0 or batch_size < 1 or not model_id:
            raise ValueError("Invalid session settings. Every rank needs at least one agent.")
        self.viewer = viewer if worker.rank == 0 else None
        self.worker = worker
        self.adapter = TransformerLensBackend(model, layers)
        self.root = Path(root)
        self.ids = worker.ids(agents)
        self.step_no = 0
        self.remaining = raw_bytes
        self.rank_group_size = rank_group_size
        self.meta = dict(
            schema=SCHEMA,
            model_id=model_id,
            agents=agents,
            rounds=rounds,
            world=worker.world,
            backend=worker.backend,
            device=worker.device.split(":")[0],
            layers=list(self.adapter.layers),
            heads=self.adapter.heads,
            width=self.adapter.width,
            head_width=model.cfg.d_head,
            probe_heads=probe_heads,
            batch_size=batch_size,
            raw_byte_limit_per_rank=raw_bytes,
            experiment=experiment or {"kind": "custom"},
            versions={k: version(k) for k in ("torch", "transformer-lens", "numpy", "transformers")},
        )
        if worker.rank == 0:
            self.root.mkdir(parents=True, exist_ok=False)
            write_json(self.root / "run.json", self.meta)
        worker.barrier()
        shard_path(self.root, worker.rank, 1).parent.mkdir()
        self.started = time.perf_counter()
        self.stats = []

    def step(self, tokens, parents):
        """parents[local_row,slot] is a prior sender ID, or -1 for an empty slot."""
        t = time.perf_counter()
        r = self.step_no + 1
        m = self.meta
        w = self.worker
        if r > m["rounds"]:
            raise ValueError("Too many rounds")
        tokens = torch.as_tensor(tokens, dtype=torch.long, device=w.device)
        parents = torch.as_tensor(parents, dtype=torch.long, device=w.device)
        if (
            tokens.ndim != 2
            or parents.ndim != 2
            or len(tokens) != len(self.ids)
            or len(parents) != len(self.ids)
        ):
            raise ValueError("Expected two matrices with one row per local agent")
        if torch.any((parents < -1) | (parents >= (0 if r == 1 else m["agents"]))):
            raise ValueError("Invalid parent for this round")
        # Leave space for NPZ headers. Enforce the actual on-disk cap after encoding.
        bytes_per = (
            8 + len(m["layers"]) * tokens.shape[1] * (m["width"] + m["heads"] * m["head_width"]) * 4
        )
        remaining_rounds = m["rounds"] - r + 1
        raw_rows = min(len(tokens), max(0, self.remaining // remaining_rounds - 2048) // bytes_per)
        data, raw = observe_batches(self.adapter, tokens, m["batch_size"], raw_rows, m["probe_heads"])
        x = torch.cat((data["residual"], data["heads"]), dim=-1)
        count, mu, sd = aggregate(x, w)
        extra = {}
        if self.rank_group_size is not None:
            winner = rank_groups(
                x, self.ids, mu, sd, m["agents"], group_size=self.rank_group_size, worker=w
            )
            extra["ranking"] = dict(
                group_size=self.rank_group_size,
                sizes=winner.sizes.tolist(),
                means=winner.means.tolist(),
                group=winner.group,
                agent=winner.agent,
                score=winner.score,
            )
        outputs = exchange(data["output"], m["agents"], w)
        if count != m["agents"]:
            raise RuntimeError("Distributed population mismatch")
        kept = torch.zeros_like(self.ids, dtype=torch.bool)
        stored = 0
        if raw:
            raw_path = shard_path(self.root, w.rank, r, True)
            stored = save_npz(raw_path, raw)
            if stored <= self.remaining:
                self.remaining -= stored
                kept[raw["index"]] = True
            else:
                raw_path.unlink()
                stored = 0
        data.update(ids=self.ids, parents=parents, tokens=tokens, kept=kept)
        save_npz(shard_path(self.root, w.rank, r), data)
        self.stats.append(
            dict(
                round=r,
                agents=count,
                mean=mu.tolist(),
                std=sd.tolist(),
                local_raw_bytes=stored,
                elapsed_seconds=time.perf_counter() - t,
                **extra,
            )
        )
        self.step_no = r
        if self.viewer is not None:
            metrics = {
                "Workers": w.world,
                "Layers traced": len(m["layers"]),
                "Round time on worker 0": f"{self.stats[-1]['elapsed_seconds'] * 1000:.1f} ms",
            }
            if "ranking" in extra:
                metrics.update({"Top group": winner.group, "Top agent": winner.agent})
            self.viewer.log(
                outputs.detach().cpu().numpy(),
                rounds=m["rounds"],
                phase="Model run",
                relay=m["experiment"]["kind"] == "relay",
                metrics=metrics,
            )
        return outputs

    def finish(self):
        if self.step_no != self.meta["rounds"]:
            raise ValueError("Missing rounds. Cannot finalize.")
        w = self.worker
        write_json(self.root / f"rank-{w.rank:04d}" / "stats.json", self.stats)
        w.barrier()
        if w.rank == 0:
            write_json(
                self.root / "complete.json",
                dict(
                    record_seconds=time.perf_counter() - self.started,
                    spans=self.step_no * self.meta["agents"],
                ),
            )
        w.barrier()
