"""Independent negative controls, worker validation and optional hardware integration."""

import json
import os
import sys

import numpy as np
import pytest
import torch

import gpu_test as launcher
from swarmlens import gpu_check as check
from swarmlens.distributed import aggregate
from swarmlens.store import manifest, read_round
from swarmlens.triage import rank_groups


def test_launch_targets_nccl_only(tmp_path):
    command = launcher.command("nccl", 2, tmp_path, True)
    assert command[2] == "torch.distributed.run"
    assert "--nproc-per-node=2" in command and "--max-restarts=0" in command
    assert "nccl" in command and "mpi" not in command and "--live" in command


@pytest.mark.parametrize("visible", [0, 1])
def test_hardware_guard(monkeypatch, tmp_path, visible):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(visible))
    monkeypatch.setattr(launcher, "launch", lambda *args: pytest.fail("Launched on too few GPUs"))
    out = tmp_path / "test"
    assert launcher.main(["--out", str(out)]) == 2
    report = json.loads((out / "result.json").read_text())
    assert report["status"] == "BLOCKED" and not report["nccl_verified"]
    assert str(visible) in report["error"]


def test_without_nccl_cannot_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_nccl_available", lambda: False)
    with pytest.raises(RuntimeError, match="NCCL support"):
        launcher.preflight("nccl", 2, False)


def test_readiness_only_cannot_pass(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(launcher, "preflight", lambda *args: {})
    monkeypatch.setattr(launcher, "launch", lambda *args: pytest.fail("Unexpected launch"))
    folder = tmp_path / "no-run"
    assert launcher.main(["--check", "--out", str(folder)]) == 0
    message = capsys.readouterr().out
    assert "READY" in message and "NCCL_PASS" not in message and not folder.exists()


def test_timeout_stops_workers(tmp_path):
    with pytest.raises(RuntimeError, match="timed out"):
        launcher.launch(
            [sys.executable, "-c", "import time; time.sleep(20)"], 0.15, tmp_path / "timeout.log"
        )


def test_cannot_overwrite_preexisting_output(tmp_path):
    previous = tmp_path / "result.json"
    previous.write_text("old data")
    with pytest.raises(SystemExit):
        launcher.main(["--out", str(tmp_path)])
    assert previous.read_text() == "old data"


def test_bad_message_and_swap_rejected():
    m = manifest(launcher.SOURCE)
    prev = read_round(launcher.SOURCE, m, 2)["output"]
    ref = read_round(launcher.SOURCE, m, 3)
    out = ref["output"].copy()
    check.verify_messages(out, ref, prev, 10000, 3)
    out[[0, 3402]] = out[[3402, 0]]
    assert out.sum() == ref["output"].sum()
    with pytest.raises(AssertionError, match="global output"):
        check.verify_messages(out, ref, prev, 10000, 3)
    ref["tokens"][3402, 1] = 0
    with pytest.raises(AssertionError, match="inbox"):
        check.verify_messages(ref["output"], ref, prev, 10000, 3)


def test_corrupt_moments_and_missing_rows_rejected():
    v = torch.tensor([[1.0, 3.0], [1.0, 3.0], [100.0, 3.0]], dtype=torch.float64)
    n, mu, sd = aggregate(v)
    ref = v.numpy()
    check.check_moments(ref, (n, mu, sd))
    with pytest.raises(ValueError, match="Missing"):
        check.check_moments(ref, (n - 1, mu, sd))
    with pytest.raises(AssertionError):
        # Incorrectly averaging a two-row shard and a one-row shard with equal weight.
        check.check_moments(ref, (n, (v[:2].mean(0) + v[-1]) / 2, sd))
    with pytest.raises(AssertionError):
        check.check_moments(ref, (n, mu, sd + 0.01))


def test_signal_is_recovered_without_pulse_label_or_messages():
    recorded = read_round(launcher.SOURCE, manifest(launcher.SOURCE), 2)
    x = torch.from_numpy(np.concatenate((recorded["residual"], recorded["heads"]), axis=-1))
    n, mu, sd = aggregate(x)
    peak = rank_groups(x, torch.arange(n), mu, sd, n)
    assert (peak.group, peak.agent) == (17, 1701)
    check.check_ranking(x.numpy(), peak)
    peak.agent = 1702
    with pytest.raises(ValueError, match="Wrong agent"):
        check.check_ranking(x.numpy(), peak)


def test_constant_dimension_and_partial_group():
    x = torch.ones(203, 2, 5)
    n, mu, sd = aggregate(x)
    ranking = rank_groups(x, torch.arange(n), mu, sd, n)
    assert ranking.sizes.tolist() == [100, 100, 3]
    assert ranking.score == 0 and ranking.agent == 0
    check.check_ranking(x.numpy(), ranking)
    with pytest.raises(ValueError, match="partition"):
        rank_groups(x, torch.zeros(203, dtype=torch.long), mu, sd, n)


def test_empty_or_mislabeled_reports_fail():
    with pytest.raises(RuntimeError, match="Missing workers"):
        launcher.summarize([], "nccl", 2, False)
    records = [
        dict(identity=dict(rank=i, world=2, backend="mpi", device="cpu"), frames=[]) for i in range(2)
    ]
    with pytest.raises(RuntimeError, match="Wrong worker"):
        launcher.summarize(records, "nccl", 2, False)


def test_crash_does_not_pass(monkeypatch, tmp_path):
    monkeypatch.setattr(launcher, "preflight", lambda *a: {})
    monkeypatch.setattr(launcher, "launch", lambda *a: None)
    path = tmp_path / "no-results"
    assert launcher.main(["--out", str(path)]) == 1
    doc = json.loads((path / "result.json").read_text())
    assert doc["status"] == "FAILED" and not doc["nccl_verified"]


@pytest.mark.distributed
@pytest.mark.skipif(os.getenv("SWARMLENS_TEST_MPI") != "1", reason="Opt in to two local MPI workers")
def test_mpi_rehearsal_e2e(tmp_path):
    out = tmp_path / "cpu"
    assert launcher.main(["--cpu-rehearsal", "--out", str(out)]) == 0
    doc = json.loads((out / "result.json").read_text())
    assert doc["status"] == "CPU_REHEARSAL_PASS" and not doc["nccl_verified"]
    assert doc["cross_worker_messages"] == 150000
    assert doc["uneven_split"] == [52, 51]
    assert doc["bytes_per_worker_per_round"] == {
        "local_measurements": [1440000, 1440000],
        "statistics_and_ranking_input": 3064,
        "message_input": 40000,
    }
    reports = [json.loads((out / f"worker-{rank}.json").read_text()) for rank in range(2)]
    reports[1]["frames"][0]["statistics_input_bytes"] += 1440000
    with pytest.raises(RuntimeError, match="summary"):
        launcher.summarize(reports, "mpi", 2, False)


@pytest.mark.distributed
@pytest.mark.skipif(os.getenv("SWARMLENS_TEST_MPI") != "1", reason="Opt in to three local MPI workers")
def test_live_rehearsal_uneven_e2e(tmp_path):
    out = tmp_path / "live"
    args = [
        "--cpu-rehearsal",
        "--workers",
        "3",
        "--live",
        "--viewer",
        "--no-browser",
        "--out",
        str(out),
    ]
    assert launcher.main(args) == 0
    page = (out / "viewer.html").read_text(encoding="utf8")
    assert "CPU rehearsal passed" in page
    assert page.count('"phase":"Recorded measurements"') == 16
    assert page.count('"phase":"Model run"') == 16
    doc = json.loads((out / "result.json").read_text())
    assert doc["cross_worker_messages"] == 200010
    assert doc["live_check"]["identical_outputs"] == 160000
    assert doc["live_check"]["first_signal"]["agent"] == 1701
    assert doc["live_check"]["max_group_error"] <= doc["tolerance"]
    assert not doc["nccl_verified"]


@pytest.mark.gpu
@pytest.mark.skipif(
    torch.cuda.device_count() < 2 or not torch.distributed.is_nccl_available(),
    reason="Requires two visible NVIDIA GPUs with NCCL",
)
def test_real_nccl_e2e(tmp_path):
    out = tmp_path / "gpu"
    assert launcher.main(["--out", str(out)]) == 0
    doc = json.loads((out / "result.json").read_text())
    assert doc["nccl_verified"] and doc["status"] == "NCCL_PASS"
    assert doc["first_signal"]["agent"] == 1701
    assert doc["messages_checked"] == 300000 and doc["cross_worker_messages"] == 150000
    assert doc["max_absolute_error"] <= doc["tolerance"]
