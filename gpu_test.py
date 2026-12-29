"""One-host SwarmLens communication test. Run with Python from the extracted project."""

import argparse
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic

from swarmlens.live import viewer_for, viewer_options

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "examples" / "relay10k"


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def preflight(backend, count, live):
    ensure(sys.platform.startswith("linux"), "Use Linux for this single-host check.")
    ensure(2 <= count <= 100, "Select between 2 and 100 workers.")
    ensure((SOURCE / "complete.json").is_file(), "Extract the full SwarmLens archive before running.")
    try:
        import numpy
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        raise RuntimeError("Use an image with PyTorch and NumPy installed.") from exc
    info = dict(backend=backend, workers=count, torch=str(torch.__version__), numpy=numpy.__version__)
    if backend == "nccl":
        visible = torch.cuda.device_count()
        ensure(
            torch.cuda.is_available() and visible >= count,
            f"Need {count} visible NVIDIA GPUs on one machine. PyTorch sees {visible}. No CPU fallback.",
        )
        ensure(
            dist.is_available() and dist.is_nccl_available(),
            "This PyTorch build needs CUDA and NCCL support.",
        )
        info.update(
            cuda=torch.version.cuda,
            nccl=list(torch.cuda.nccl.version()),
            devices=[torch.cuda.get_device_name(i) for i in range(count)],
        )
    else:
        ensure(
            backend == "mpi" and shutil.which("mpiexec") and importlib.util.find_spec("mpi4py"),
            "The optional CPU rehearsal needs MPI and mpi4py.",
        )
    if live:
        ensure(
            importlib.util.find_spec("transformer_lens") and importlib.util.find_spec("safetensors"),
            "The optional live run needs the full project dependencies. See GPU_TEST.md.",
        )
    return info


def command(backend, count, out, live):
    if backend == "mpi":
        cmd = ["mpiexec", "-n", str(count), sys.executable, "-m"]
    else:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            f"--nproc-per-node={count}",
            "--max-restarts=0",
            "--module",
        ]
    cmd += [
        "swarmlens.gpu_check",
        "--source",
        str(SOURCE),
        "--backend",
        backend,
        "--count",
        str(count),
        "--out",
        str(out),
    ]
    if live:
        cmd += ["--live"]
    return cmd


def launch(cmd, timeout, log):
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        OMP_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
    )
    with log.open("x", encoding="utf-8") as f:
        job = subprocess.Popen(
            cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, start_new_session=True, env=env
        )
        try:
            code = job.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            try:
                os.killpg(job.pid, signal.SIGTERM)
                job.wait(timeout=4)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
            finally:
                try:
                    os.killpg(job.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                job.wait()
            raise RuntimeError(
                "Worker launch timed out or was interrupted. Check workers.log."
            ) from exc
    ensure(code == 0, f"Worker process exited with code {code}. Check workers.log.")


def summarize(reports, backend, count, live):
    """Only the parent can declare a pass, after every rank exits and agrees."""
    from swarmlens.gpu_check import AGENTS, ROUNDS, TOLERANCE
    from swarmlens.gpu_check import SOURCE as agent

    ensure(len(reports) == count >= 2, "Missing workers")
    ensure(backend in {"mpi", "nccl"}, "Unknown backend")
    identities = [d["identity"] for d in reports]
    frames = reports[0]["frames"]
    expected = {
        "all_reduce": 1 + ROUNDS * (2 + 2 * int(live)),
        "reduce_scatter": 1 + ROUNDS * (1 + int(live)),
        "all_gather": 2 + ROUNDS * (4 + 3 * int(live)),
    }
    # Count the collective inputs separately from the logical message deliveries.
    chunk = (72 + count - 1) // count
    stats_bytes = (73 + chunk * count + chunk + 200 + 2) * 8
    message_bytes = ((AGENTS + count - 1) // count) * 8
    errors = []
    for rank, doc in enumerate(reports):
        info = doc["identity"]
        ensure(
            (info["rank"], info["backend"], info["world"]) == (rank, backend, count),
            "Wrong worker, backend or world size",
        )
        if backend == "nccl":
            ensure(
                info["device"] == f"cuda:{rank}"
                and info.get("nccl")
                and info.get("cuda")
                and info.get("peak_allocated_bytes", 0) > 0,
                "Missing evidence of CUDA and NCCL",
            )
        ensure(
            doc["live"] == live and doc["collective_calls"] == expected,
            "Missing collective or wrong mode",
        )
        ensure(len(doc["frames"]) == ROUNDS, "Incomplete round count")
        ensure(doc["uneven"]["local_rows"] == 51 + int(rank == 0), "Unexpected uneven partition")
        errors.extend(doc["uneven"]["max_error"].values())
        for r, f in enumerate(doc["frames"]):
            ensure(f["round"] == r + 1, "Round order mismatch")
            ensure(
                f["statistics_input_bytes"] == stats_bytes
                and f["message_input_bytes"] == message_bytes
                and f["local_measurement_bytes"] == len(range(rank, AGENTS, count)) * 72 * 4,
                "Unexpected summary, message or measurement size",
            )
            ensure(
                all(f[k] == frames[r][k] for k in ["active", "remote_links", "agent", "group"]),
                "Workers disagree on messages or ranking",
            )
            ensure(abs(f["score"] - frames[r]["score"]) <= TOLERANCE, "Workers disagree on score")
            errors.extend(f["error"].values())
    ids = [i.get("uuid") for i in identities if i.get("uuid")]
    ensure(len(set(ids)) == len(ids), "Two processes used the same GPU")
    ensure(all(0 <= e <= TOLERANCE for e in errors), "Reference statistics mismatch")
    ensure(frames[1]["agent"] == agent and frames[1]["group"] == 17, "Source identification failed")
    ensure(
        [f["active"] for f in frames] == [0] + [min(AGENTS, 2**i) for i in range(ROUNDS - 1)],
        "Signal counts differ from the relay rule",
    )
    remote = sum(f["remote_links"] for f in frames)
    ensure(remote > 0, "No cross-worker messages were exercised")
    return dict(
        identities=identities,
        calls_per_worker=expected,
        bytes_per_worker_per_round=dict(
            local_measurements=[d["frames"][0]["local_measurement_bytes"] for d in reports],
            statistics_and_ranking_input=stats_bytes,
            message_input=message_bytes,
        ),
        uneven_split=[r["uneven"]["local_rows"] for r in reports],
        measurements_per_agent=72,
        agents=AGENTS,
        rounds=ROUNDS,
        decisions_checked=AGENTS * ROUNDS,
        messages_checked=2 * (ROUNDS - 1) * AGENTS,
        cross_worker_messages=remote,
        first_signal=dict(
            round=2, group=frames[1]["group"], agent=frames[1]["agent"], score=frames[1]["score"]
        ),
        active_by_round=[f["active"] for f in frames],
        max_absolute_error=max(errors),
        tolerance=TOLERANCE,
        max_worker_ms_by_round=[
            max(d["frames"][i]["compute_exchange_ms"] for d in reports) for i in range(ROUNDS)
        ],
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--check", action="store_true", help="Only check installed software and visible hardware"
    )
    p.add_argument(
        "--live",
        action="store_true",
        help="Also regenerate decisions with TransformerLens on each worker",
    )
    p.add_argument(
        "--cpu-rehearsal", action="store_true", help="Use MPI for a separately labelled rehearsal"
    )
    p.add_argument("--workers", type=int, default=2, help="One worker per GPU, default 2")
    p.add_argument("--timeout", type=int, default=300, help="Seconds allowed for the worker job")
    p.add_argument("--out", type=Path, help="New output folder, default runs/<backend>-<time>")
    viewer_options(p)
    args = p.parse_args(argv)
    if args.viewer and args.check:
        p.error("--check only checks prerequisites. Use --viewer with a test run.")
    if args.timeout <= 0:
        p.error("Timeout must be positive")
    backend = "mpi" if args.cpu_rehearsal else "nccl"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = (args.out or Path.cwd() / "runs" / f"{backend}-{stamp}").resolve()
    if not args.check:
        try:
            out.mkdir(parents=True, exist_ok=False)
        except OSError as e:
            p.error(f"Choose a fresh, writable output directory. {e}")
    result = dict(
        schema=1,
        backend=backend,
        workers=args.workers,
        live_requested=args.live,
        nccl_verified=False,
        status="BLOCKED",
        started_utc=stamp,
    )
    start = monotonic()
    code = 2
    try:
        result["environment"] = preflight(backend, args.workers, args.live)
        if args.check:
            print("READY for a run. No collective operations tested.", result["environment"])
            return 0
        print(f"Starting {backend.upper()} on {args.workers} workers. Output: {out}", flush=True)
        result["status"] = "FAILED"
        code = 1
        title = "CPU rehearsal · MPI" if backend == "mpi" else "GPU communication · NCCL"
        with viewer_for(args, title, save=out / "viewer.html") as view:
            cmd = command(backend, args.workers, out, args.live)
            if view:
                cmd.extend(["--progress", str(view.writer.directory)])
            launch(cmd, args.timeout, out / "workers.log")
            if view:
                view.status = "Checking all workers"
            reports = [json.loads((out / f"worker-{i}.json").read_text()) for i in range(args.workers)]
            result.update(summarize(reports, backend, args.workers, args.live))
            if args.live:
                from swarmlens.gpu_check import validate_live

                check = validate_live(out / "live", SOURCE)
                ensure(
                    check["backend"] == backend
                    and check["workers"] == args.workers
                    and check["identical_outputs"] == result["decisions_checked"],
                    "Live verification incomplete",
                )
                result["live_check"] = check
            if view:
                view.success = "CPU rehearsal passed" if backend == "mpi" else "NCCL passed"
        result.update(
            status="NCCL_PASS" if backend == "nccl" else "CPU_REHEARSAL_PASS",
            nccl_verified=backend == "nccl",
        )
        code = 0
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["status"], result["error"], file=sys.stderr)
    if not args.check:
        result["elapsed_seconds"] = monotonic() - start
        tmp = out / "result.json.part"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(out / "result.json")
        print("Result:", out / "result.json")
        if code == 0:
            print(
                result["status"],
                "— Group 17, agent 1701. Checked 160,000 decisions and 300,000 messages.",
            )
            print(
                "Cross-worker messages:",
                result["cross_worker_messages"],
                "Largest statistics error:",
                result["max_absolute_error"],
            )
            if backend == "mpi":
                print("CPU rehearsal only. NCCL has not been verified.")
        print("This script does not shut down rented hardware.")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
