"""Command line for recording, verifying, browsing and replaying a trace."""

import argparse
import json
import sys
from pathlib import Path

from .live import viewer_for, viewer_options


def run(args):
    import torch

    from .distributed import workers
    from .relay import fingerprint, inputs, load_model
    from .store import TraceSession

    torch.set_num_threads(args.threads)
    n = args.agents
    pulse = min(11, n - 1) if args.pulse is None else args.pulse
    if n < 2 or args.rounds < 2 or not -1 <= pulse < n or args.raw_mb < 0:
        raise ValueError(
            "Need >=2 agents and rounds, a valid pulse ID (-1 disables), nonnegative raw budget"
        )
    if args.out.exists():
        raise ValueError(f"Choose a fresh output directory. {args.out} already exists")
    with (
        workers(args.backend, args.device) as w,
        viewer_for(args, "Signal propagation", primary=w.rank == 0) as view,
    ):
        model = load_model(w.device)
        session = TraceSession(
            args.out,
            model,
            model_id="relay-" + fingerprint(),
            agents=n,
            rounds=args.rounds,
            worker=w,
            viewer=view,
            layers=args.layers,
            batch_size=args.batch_size,
            raw_bytes=int(args.raw_mb * 1024**2),
            probe_heads=args.probe_heads,
            experiment=dict(kind="relay", pulse=pulse, pulse_round=2),
        )
        prev = None
        for r in range(1, args.rounds + 1):
            tokens, parents = inputs(session.ids, r, prev, n, pulse)
            prev = session.step(tokens, parents)
            if w.rank == 0:
                print(f"round {r}: {int(prev.sum().item())}/{n} active", flush=True)
        session.finish()
        if w.rank == 0:
            from .analysis import report

            if view:
                view.status = "Checking the trace"
            report(args.out, render=not args.no_html)
            if view and not args.no_html:
                view.show_report(args.out / "explorer.html")


def doctor():
    from importlib.metadata import version

    import torch

    print(
        json.dumps(
            dict(
                python=sys.version.split()[0],
                torch=torch.__version__,
                transformer_lens=version("transformer-lens"),
                cuda=torch.cuda.is_available(),
                devices=torch.cuda.device_count(),
                nccl=torch.distributed.is_nccl_available(),
                gloo=torch.distributed.is_gloo_available(),
            ),
            indent=2,
        )
    )


def main(argv=None):
    p = argparse.ArgumentParser(prog="swarmlens", description="Record and inspect a transformer swarm")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("doctor")
    r = sub.add_parser("run", help="Run the bundled relay task, record and verify")
    r.add_argument("--out", required=True, type=Path)
    r.add_argument("--agents", type=int, default=128)
    r.add_argument("--rounds", type=int, default=7)
    r.add_argument("--pulse", type=int, help="Agent ID receiving the round 2 signal. -1 disables.")
    r.add_argument("--layers", type=int, nargs="+", help="Zero-based layer IDs, default both")
    r.add_argument("--batch-size", type=int, default=256)
    r.add_argument(
        "--raw-mb", type=float, default=8, help="MiB limit on optional raw tensor files per rank"
    )
    r.add_argument("--probe-heads", action="store_true", help="Run each single-head ablation per batch")
    r.add_argument("--backend", choices=("auto", "nccl", "gloo", "mpi"), default="auto")
    r.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    r.add_argument("--no-html", action="store_true", help="Skip HTML export for large runs")
    viewer_options(r)
    r.add_argument("--threads", type=int, default=1)
    for name in ("inspect", "replay", "verify", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("root", type=Path)
        if name in {"inspect", "replay"}:
            cmd.add_argument("--round", type=int, required=True)
            cmd.add_argument("--agent", type=int, required=True)
        if name == "inspect":
            cmd.add_argument(
                "--save-raw", type=Path, help="Extract retained full tensors to a new NPZ file"
            )
        if name == "replay":
            cmd.add_argument("--layer", type=int)
            patch = cmd.add_mutually_exclusive_group()
            patch.add_argument("--head", type=int, help="Ablate this head at all token positions")
            patch.add_argument("--feature", type=int, help="Set a last-position residual coordinate")
            cmd.add_argument("--value", type=float, default=0)
    args = p.parse_args(argv)
    try:
        if args.cmd == "run":
            run(args)
        elif args.cmd == "doctor":
            doctor()
        elif args.cmd in {"report", "verify"}:
            from .analysis import report

            report(args.root, render=args.cmd == "report")
        elif args.cmd == "inspect":
            from .replay import raw_trace, resolve

            if args.save_raw:
                import numpy as np

                raw = raw_trace(args.root, args.round, args.agent)
                with args.save_raw.open("xb") as f:
                    np.savez_compressed(f, **raw)
            print(json.dumps(resolve(args.root, args.round, args.agent), indent=2))
        else:
            from .replay import replay

            if args.value and args.feature is None:
                raise ValueError("--value requires --feature")
            print(
                json.dumps(
                    replay(
                        args.root,
                        args.round,
                        args.agent,
                        args.layer,
                        args.head,
                        args.feature,
                        args.value,
                    ),
                    indent=2,
                )
            )
    except (ValueError, RuntimeError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
