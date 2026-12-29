"""Locate the first activation shift, intervene on its sender, then replay its descendants.

Use `python -m swarmlens.trial --out RUN` to record a fresh relay experiment
or `--trace RUN` to analyze an existing complete relay recording.
"""

import argparse
import base64
import math
import os
from pathlib import Path

import numpy as np
import torch

from . import relay
from .analysis import report
from .backends import TransformerLensBackend
from .dashboard import inline_json, relay_template
from .intervention import replay_branch, screen
from .live import viewer_for, viewer_options
from .replay import replay
from .store import TraceSession, manifest, read_round, span, write_json

TOL = 3e-5


def locate(root, meta, group_size):
    """Rank cohorts without using tokens, output labels or the configured pulse ID.

    The reference for each agent is its own first round, which removes its fixed
    marker. The threshold only suppresses numerical noise in this calibrated task.
    """
    n = meta["agents"]
    if not 1 <= group_size <= n:
        raise ValueError("A group needs between one and N agents")
    reference = read_round(root, meta, 1)["residual"].astype(np.float64)
    for r in range(2, meta["rounds"] + 1):
        x = read_round(root, meta, r)["residual"]
        shifts = np.linalg.norm(x - reference, axis=(1, 2))
        if shifts.max() <= TOL:
            continue
        means = [float(shifts[i : i + group_size].mean()) for i in range(0, n, group_size)]
        group = int(np.argmax(means))
        first = group * group_size
        selected = first + int(np.argmax(shifts[first : first + group_size]))
        return dict(
            round=r,
            agent=selected,
            span=span(r, selected),
            group=group,
            group_size=group_size,
            group_mean=means[group],
            distance=float(shifts[selected]),
            count_above_noise=int((shifts > TOL).sum()),
        )
    return None


def encode(x):
    return base64.b64encode(np.asarray(x, dtype=np.uint8).tobytes()).decode("ascii")


@torch.inference_mode()
def profiles(model):
    """Recompute the relay's finite input alphabet. Never use this table for generating the trace."""
    tokens, _ = relay.cases()
    adapter = TransformerLensBackend(model)
    summary, _ = adapter.capture(tokens)
    logits, cache = model.run_with_cache(tokens, names_filter=lambda s: s.endswith(".hook_pattern"))
    attention = torch.stack([cache["pattern", l][:, :, -1, :] for l in adapter.layers], dim=1)
    margin = logits[:, -1, 1] - logits[:, -1, 0]
    values = dict(tokens=tokens, margin=margin, attention=attention, **summary)
    return {k: v.cpu().numpy() for k, v in values.items()}


def compact(root, meta, table):
    """Encode spans by exact input ID only after checking all corresponding measurements."""
    observed, codes, kept = [], [], []
    error = 0.0
    for r in range(1, meta["rounds"] + 1):
        row = read_round(root, meta, r)
        tokens = row["tokens"]
        index = (tokens[:, 0] - 4) * 8 + tokens[:, 1:4] @ np.array([4, 2, 1])
        np.testing.assert_array_equal(table["tokens"][index], tokens)
        np.testing.assert_array_equal(table["output"][index], row["output"])
        for k in ("residual", "heads", "score"):
            diff = np.abs(row[k] - table[k][index]).max()
            error = max(error, float(diff))
            if not np.isfinite(diff) or diff > TOL:
                raise ValueError(f"Profile mismatch at round {r}, {k}: {diff}")
        observed.append(row["output"].astype(np.uint8))
        codes.append(index.astype(np.uint8))
        kept.append(row["kept"])
    return np.stack(observed), np.stack(codes), np.stack(kept), error


def write_html(path, data):
    template = relay_template("trial")
    blob = inline_json(data)
    if template.count("__PAYLOAD__") != 1:
        raise RuntimeError("Invalid explorer template")
    temp = path.with_suffix(".part")
    temp.write_text(template.replace("__PAYLOAD__", blob), encoding="utf8")
    os.replace(temp, path)


def analyze(root, group_size=100, layer=1, head=1, export=True):
    m = manifest(root)
    if (
        m["experiment"]["kind"] != "relay"
        or m["model_id"] != "relay-" + relay.fingerprint()
        or m["layers"] != [0, 1]
    ):
        raise ValueError("This paired experiment needs the supplied relay checkpoint and both layers")
    checks = report(root, render=False)
    n, steps = m["agents"], m["rounds"]
    event = locate(root, m, min(group_size, n))
    if event is None:
        raise ValueError("No activation change above tolerance. Nothing to intervene on.")
    source, t = event["agent"], event["round"]
    if source != m["experiment"]["pulse"] or t != 2:
        raise ValueError("The activation-only source estimate did not match the injected event")
    model = relay.load_model()
    check = replay(root, t, source, model=model, model_id=m["model_id"])
    table = profiles(model)
    obs, codes, kept, err = compact(root, m, table)
    case = table["tokens"][codes[t - 1, source]].tolist()
    patch = screen(model, case, layer, head)
    alt = replay_branch(model, patch, n, steps, t, source, obs, m["batch_size"])
    trajectory = [
        dict(
            round=i + 1,
            observed=int(obs[i].sum()),
            patched=int(alt[i].sum()),
            different=int((obs[i] != alt[i]).sum()),
        )
        for i in range(steps)
    ]
    children = [(2 * source + d) % n for d in (0, 1)]
    changed = obs != alt
    result = dict(
        schema=1,
        model_id=m["model_id"],
        versions=m["versions"],
        checks=checks,
        detected=event,
        source_replay=check,
        max_profile_error=err,
        patch=patch,
        first_receivers=children if t < steps else [],
        trajectory=trajectory,
        downstream_changed_events=int(changed[t:].sum()),
        downstream_distinct_agents=int(changed[t:].any(axis=0).sum()),
        downstream_forwards=n * (steps - t),
        observed_forward_count=n * steps,
    )
    write_json(root / "trial.json", result)
    if export:
        payload = dict(
            result=result,
            meta=m,
            profiles={k: v.tolist() for k, v in table.items()},
            codes=encode(codes),
            retained=encode(np.packbits(kept, bitorder="little")),
            alternate=encode(np.packbits(alt, bitorder="little")),
        )
        write_html(root / "trial.html", payload)
    return result


def record(root, n, steps, pulse, batch_size, raw_mb, *, viewer=None):
    if (
        n < 2
        or steps < 3
        or not 0 <= pulse < n
        or batch_size < 1
        or not math.isfinite(raw_mb)
        or raw_mb < 0
    ):
        raise ValueError(
            "Require N>=2, rounds>=3, valid source, positive batch size and nonnegative budget"
        )
    model = relay.load_model()
    session = TraceSession(
        root,
        model,
        model_id="relay-" + relay.fingerprint(),
        viewer=viewer,
        agents=n,
        rounds=steps,
        batch_size=batch_size,
        raw_bytes=int(raw_mb * 1024**2),
        experiment=dict(kind="relay", pulse=pulse, pulse_round=2),
    )
    previous = None
    for r in range(1, steps + 1):
        ids, edges = relay.inputs(session.ids, r, previous, n, pulse)
        previous = session.step(ids, edges)
    session.finish()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="Create a fresh trace here")
    target.add_argument(
        "--trace", type=Path, help="Analyze a complete relay trace and refresh its exports"
    )
    parser.add_argument("--agents", type=int, default=10000)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument(
        "--pulse", type=int, help="Signal source, default 1701 or the last ID if smaller"
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--raw-mb", type=float, default=1)
    parser.add_argument("--group-size", type=int, default=100)
    parser.add_argument("--layer", type=int, choices=range(2), default=1)
    parser.add_argument("--head", type=int, choices=range(4), default=1)
    viewer_options(parser)
    args = parser.parse_args(argv)
    root = args.trace or args.out
    torch.set_num_threads(1)
    try:
        if args.group_size < 1:
            raise ValueError("Group size must be positive")
        with viewer_for(args, "Signal propagation") as view:
            if args.out:
                source = min(args.agents - 1, 1701) if args.pulse is None else args.pulse
                record(
                    root, args.agents, args.rounds, source, args.batch_size, args.raw_mb, viewer=view
                )
            if view:
                view.status = "Checking the trace and replaying the intervention"
            r = analyze(root, args.group_size, args.layer, args.head)
            if view:
                view.show_report(root / "trial.html")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(r["detected"]["span"], "→", r["trajectory"][-1])
    print(root / "trial.html")


if __name__ == "__main__":
    main()
