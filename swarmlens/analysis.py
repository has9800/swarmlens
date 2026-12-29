"""Independent CPU validation and export. Work one round at a time."""

import json
from pathlib import Path

import numpy as np

from .store import manifest, read_json, read_round, span, write_json


def distances(x):
    """Within-layer L2 distance from coordinate-wise median across the same round."""
    x = x.astype(np.float64)
    return np.linalg.norm(x - np.median(x, axis=0, keepdims=True), axis=-1)


def _pack(data, d, mu, sd):
    """Lossless row dictionary, useful when many agents see the same short input."""
    columns = {k: v for k, v in data.items() if k not in ("ids", "parents", "kept")}
    columns["distance"] = d
    n = len(d)
    keys = np.concatenate(
        [np.ascontiguousarray(v).view(np.uint8).reshape(n, -1) for v in columns.values()], axis=1
    )
    _, first, ids = np.unique(
        keys.view(np.dtype((np.void, keys.shape[1]))).ravel(), return_index=True, return_inverse=True
    )
    rows = [{k: v[i].tolist() for k, v in columns.items()} for i in first]
    return dict(
        rows=rows,
        ix=ids.ravel().tolist(),
        parents=data["parents"].tolist(),
        kept=data["kept"].astype(int).tolist(),
        mean=mu.tolist(),
        std=sd.tolist(),
    )


def _check_relay(data, m, r, previous):
    """Independent wiring and truth-table oracle. Never used to generate an output."""
    n = m["agents"]
    ids = np.arange(n)
    if r == 1:
        expected = np.full((n, 2), -1)
        inbox = np.zeros((n, 2), dtype=int)
    else:
        expected = np.column_stack((ids // 2, (ids + n) // 2))
        inbox = previous[expected]
    np.testing.assert_array_equal(data["parents"], expected, err_msg="Incorrect route")
    local = (ids == m["experiment"]["pulse"]) & (r == 2)
    tokens = np.column_stack((4 + (ids * 5 + 1) % 8, inbox, local.astype(int), np.full(n, 2)))
    np.testing.assert_array_equal(data["tokens"], tokens, err_msg="Message mismatch")
    truth = np.logical_or(inbox.any(axis=1), local).astype(int)
    np.testing.assert_array_equal(data["output"], truth, err_msg="Relay decision mismatch")


def _validate(data, m, r):
    n = m["agents"]
    layers = len(m["layers"])
    shapes = {
        "residual": (n, layers, m["width"]),
        "heads": (n, layers, m["heads"]),
        "score": (n,),
        "output": (n,),
        "kept": (n,),
    }
    if m["probe_heads"]:
        shapes.update(delta=shapes["heads"], alternative=shapes["heads"])
    for key, shape in shapes.items():
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"Invalid shape or nonfinite {key} in round {r}")
    parents = data["parents"]
    if (
        parents.ndim != 2
        or len(parents) != n
        or (parents < -1).any()
        or (parents >= (0 if r == 1 else n)).any()
    ):
        raise ValueError("Invalid parent in trace")
    if data["tokens"].ndim != 2 or len(data["tokens"]) != n:
        raise ValueError("Invalid token batch")


def report(root, render=True):
    root = Path(root)
    m = manifest(root)
    complete = read_json(root / "complete.json")
    stats = [read_json(root / f"rank-{i:04d}" / "stats.json") for i in range(m["world"])]
    for i, rank in enumerate(stats):
        actual = sum(p.stat().st_size for p in (root / f"rank-{i:04d}").glob("raw-*.npz"))
        if actual > m["raw_byte_limit_per_rank"] or actual != sum(
            row["local_raw_bytes"] for row in rank
        ):
            raise ValueError("Raw retention accounting mismatch")
    previous = None
    is_relay = m["experiment"]["kind"] == "relay"
    data_for_html = []
    summary = []
    max_error = 0.0
    tmp = root / "trace.jsonl.part"
    with tmp.open("w", encoding="utf-8") as f:
        for r in range(1, m["rounds"] + 1):
            data = read_round(root, m, r, include_raw=True)
            _validate(data, m, r)
            if is_relay:
                _check_relay(data, m, r, previous)
            x = np.concatenate([data["residual"], data["heads"]], axis=-1).astype(np.float64)
            mu = x.mean(0)
            sd = x.std(0)
            for rank in stats:
                s = rank[r - 1]
                if s["agents"] != len(x) or s["round"] != r:
                    raise ValueError("Distributed count mismatch")
                for name, a in (("mean", mu), ("std", sd)):
                    np.testing.assert_allclose(
                        s[name], a, rtol=1e-7, atol=1e-9, err_msg=f"Distributed {name} mismatch"
                    )
                    max_error = max(max_error, float(np.abs(a - s[name]).max()))
            d = distances(data["residual"])
            row = dict(
                round=r,
                links=int((data["parents"] >= 0).sum()),
                retained=int(data["kept"].sum()),
                mean=mu.tolist(),
                std=sd.tolist(),
                peak_distances=d.max(0).tolist(),
                furthest_agents=d.argmax(0).tolist(),
            )
            if is_relay:
                row["signals"] = int(data["output"].sum())
            summary.append(row)
            if render:
                data_for_html.append(_pack(data, d, mu, sd))
            for i in range(m["agents"]):
                line = dict(
                    id=span(r, i),
                    round=r,
                    agent=i,
                    rank=i % m["world"],
                    tokens=data["tokens"][i].tolist(),
                    parents=[span(r - 1, p) for p in data["parents"][i] if p >= 0],
                    output=int(data["output"][i]),
                    logit=float(data["score"][i]),
                    distance=d[i].tolist(),
                    raw=bool(data["kept"][i]),
                )
                f.write(json.dumps(line, separators=(",", ":"), allow_nan=False) + "\n")
            previous = data["output"]
    if complete["spans"] != m["rounds"] * m["agents"]:
        raise ValueError("Incorrect completion marker")
    tmp.replace(root / "trace.jsonl")
    counts = dict(
        agents=m["agents"],
        rounds=m["rounds"],
        spans=complete["spans"],
        links=sum(s["links"] for s in summary),
        retained=sum(s["retained"] for s in summary),
        record_seconds=complete["record_seconds"],
        max_moment_error=max_error,
        workers=m["world"],
        backend=m["backend"],
        relay_checked=is_relay,
        probe_runs=m["heads"] * len(m["layers"]) * complete["spans"] if m["probe_heads"] else 0,
    )
    write_json(root / "summary.json", dict(checks=counts, rounds=summary))
    if render:
        import re

        from .dashboard import render_explorer

        # Avoid absolute paths and shell metacharacters in exported commands.
        display = root.as_posix()
        if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_./-]*", display) or ".." in root.parts:
            display = "RUN_PATH"
        render_explorer(
            dict(meta=m, checks=counts, steps=data_for_html, runPath=display), root / "explorer.html"
        )
    print(json.dumps(counts, indent=2))
    return counts
