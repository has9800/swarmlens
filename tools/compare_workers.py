"""Compare a single-process capture to an independently recorded distributed one."""

import argparse
import json
from pathlib import Path

import numpy as np

from swarmlens.analysis import report
from swarmlens.store import manifest, read_round


def compare(left, right):
    roots = [left, right]
    meta = [manifest(p) for p in roots]
    for key in ("agents", "rounds", "model_id", "experiment", "layers"):
        if meta[0][key] != meta[1][key]:
            raise ValueError(f"Cannot compare different {key}")
    if meta[0]["world"] != 1 or meta[1]["world"] < 2:
        raise ValueError("Provide a single-worker run followed by a parallel run")
    checks = [report(p, render=False) for p in roots]
    fields = ["tokens", "ids", "output", "parents"]
    errors = {name: 0.0 for name in ("residual", "heads", "score")}
    for r in range(1, meta[0]["rounds"] + 1):
        a, b = [read_round(p, m, r) for p, m in zip(roots, meta)]
        for name in fields:
            np.testing.assert_array_equal(a[name], b[name])
        for name in errors:
            error = float(np.max(np.abs(a[name] - b[name])))
            if not np.isfinite(error) or error > 3e-5:
                raise ValueError(f"{name} disagrees in round {r} by {error}")
            errors[name] = max(error, errors[name])
    return {
        "rounds": meta[0]["rounds"],
        "spans": checks[0]["spans"],
        "max_error": errors,
        "identical_fields": fields,
        "runs": checks,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("local", type=Path)
    p.add_argument("parallel", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    data = json.dumps(compare(args.local, args.parallel), indent=2) + "\n"
    if args.out:
        args.out.write_text(data, encoding="utf-8")
    print(data)
