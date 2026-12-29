import json

import numpy as np
import pytest
import torch

from swarmlens.analysis import distances, report
from swarmlens.backends import TransformerLensBackend, observe_batches
from swarmlens.cli import main
from swarmlens.distributed import Worker, aggregate, exchange, workers
from swarmlens.relay import cases, load_model
from swarmlens.replay import raw_trace, replay, resolve
from swarmlens.store import TraceSession, load_npz, manifest, read_json, read_round, shard_path


@pytest.fixture(scope="module")
def model():
    torch.set_num_threads(1)
    return load_model()


def run_case(root, n=9, r=5, *extra):
    main(
        [
            "run",
            "--out",
            str(root),
            "--agents",
            str(n),
            "--rounds",
            str(r),
            "--batch-size",
            "3",
            "--device",
            "cpu",
            *extra,
        ]
    )
    return root


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    return run_case(tmp_path_factory.mktemp("runs") / "tiny", 9, 5, "--pulse", "1", "--probe-heads")


def test_full_truth_table(model):
    x, y = cases()
    backend = TransformerLensBackend(model)
    rows, raw = observe_batches(backend, x, 17, 7, True)
    assert rows["output"].equal(y)
    assert raw["residual"].shape == (7, 2, 5, 32)
    assert raw["z"].shape == (7, 2, 5, 4, 8)
    assert rows["delta"].shape == (64, 2, 4)
    assert torch.isfinite(rows["delta"]).all()
    assert rows["delta"].abs().max() > 0.01
    assert torch.equal(rows["residual"][raw["index"]], raw["residual"][:, :, -1])


def test_selected_hooks_only(model):
    backend = TransformerLensBackend(model, layers=[1])
    x, _ = cases()
    summary, raw = backend.capture(x)
    assert not raw and "delta" not in summary
    assert summary["residual"].shape == (64, 1, 32)
    with pytest.raises(ValueError):
        backend.intervene(x, 0, head=0)
    with pytest.raises(ValueError):
        TransformerLensBackend(model, [2])


def test_no_hook_leak(model):
    backend = TransformerLensBackend(model)
    x, _ = cases()
    a = backend.capture(x)[0]
    backend.intervene(x, 1, feature=2, value=-8)
    b = backend.capture(x)[0]
    for k in a:
        torch.testing.assert_close(a[k], b[k])


def test_oracle_and_graph(recorded):
    summary = read_json(recorded / "summary.json")
    assert [x["signals"] for x in summary["rounds"]] == [0, 1, 2, 4, 8]
    counts = summary["checks"]
    assert (counts["spans"], counts["links"], counts["probe_runs"]) == (45, 72, 360)
    nodes = [json.loads(x) for x in (recorded / "trace.jsonl").read_text().splitlines()]
    table = {e["id"]: e for e in nodes}
    assert len(table) == 45
    for record in nodes:
        for slot, p in enumerate(record["parents"]):
            assert table[p]["round"] + 1 == record["round"]
            assert table[p]["output"] == record["tokens"][slot + 1]


def test_no_signal_control(tmp_path):
    root = run_case(tmp_path / "control", 11, 6, "--pulse", "-1", "--raw-mb", "0", "--layers", "0")
    assert all(s["signals"] == 0 for s in read_json(root / "summary.json")["rounds"])
    assert not list(root.glob("rank-*/raw-*.npz"))
    assert not replay(root, 2, 4, 0, head=0)["raw_verified"]
    with pytest.raises(ValueError, match="summary"):
        raw_trace(root, 2, 4)


def test_retention_budget(tmp_path):
    root = run_case(tmp_path / "capped", 33, 4, "--raw-mb", "0.025")
    m = manifest(root)
    size = sum(p.stat().st_size for p in root.glob("rank-*/raw-*.npz"))
    assert 0 < size <= m["raw_byte_limit_per_rank"]
    assert 0 < read_json(root / "summary.json")["checks"]["retained"] < 132


def test_replay(recorded):
    result = replay(recorded, 2, 1, 1, head=1)
    assert result["baseline_verified"] and result["raw_verified"] and result["probe_verified"]
    patch = replay(recorded, 2, 1, 0, feature=0, value=4)
    assert abs(patch["original_token_logit_delta"]) > 1e-6
    with pytest.raises(ValueError):
        replay(recorded, 2, 1, 1, head=9)
    with pytest.raises(ValueError):
        replay(recorded, 2, 1, 1, feature=-1)
    with pytest.raises(ValueError):
        resolve(recorded, 0, 0)


def test_trace_extraction(recorded, tmp_path):
    main(
        [
            "inspect",
            str(recorded),
            "--round",
            "3",
            "--agent",
            "2",
            "--save-raw",
            str(tmp_path / "out.npz"),
        ]
    )
    x = load_npz(tmp_path / "out.npz")
    e = resolve(recorded, 3, 2)
    assert e["upstream"] == ["R02-A00001", "R02-A00005"]
    np.testing.assert_allclose(x["residual"][:, -1], e["residual"])
    np.testing.assert_allclose(np.linalg.norm(x["z"][:, -1], axis=-1), e["heads"], rtol=1e-5)


def test_tampering_rejected(tmp_path):
    root = run_case(tmp_path / "bad", 6, 3)
    p = shard_path(root, 0, 2)
    data = load_npz(p)
    data["tokens"][0, 2] = 1
    np.savez(p, **data)
    with pytest.raises(AssertionError, match="Message mismatch"):
        report(root, False)
    with pytest.raises(ValueError, match="Replay mismatch"):
        replay(root, 2, 0, head=1)
    data["tokens"][0, 2] = 0
    data["ids"][1] = 0
    np.savez(p, **data)
    with pytest.raises(ValueError, match="duplicate"):
        report(root, False)


def test_wrong_checkpoint(tmp_path, model):
    root = run_case(tmp_path / "bad", 3, 2)
    with pytest.raises(ValueError, match="revision"):
        replay(root, 1, 2, model=model, model_id="different")


def test_overwrite_guard(recorded):
    with pytest.raises(SystemExit):
        run_case(recorded)
    assert manifest(recorded)["agents"] == 9


def test_browser_export_matches_events(recorded):
    html = (recorded / "explorer.html").read_text()
    assert html.count("<!doctype html>") == 1 and "@@" not in html
    assert "<style>:root" in html
    payload = json.loads(
        html.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    )
    for r, step in enumerate(payload["steps"], 1):
        expected = read_round(recorded, manifest(recorded), r)
        for i, j in enumerate(step["ix"]):
            for k in ("delta", "alternative", "residual", "output", "tokens", "heads", "score"):
                np.testing.assert_array_equal(step["rows"][j][k], expected[k][i])
            assert step["parents"][i] == expected["parents"][i].tolist()


def test_generic_orchestrator(tmp_path, model):
    root = tmp_path / "external"
    revision = "private-model</script><script>bad()</script>"
    t = TraceSession(root, model, model_id=revision, agents=4, rounds=2, layers=[1])
    x, _ = cases()
    y = t.step(x[:4], torch.full((4, 1), -1))
    assert len(y) == 4
    t.step(x[4:8], [[3], [0], [1], [2]])
    t.finish()
    assert not report(root)["relay_checked"]
    assert revision not in (root / "explorer.html").read_text()
    assert replay(root, 2, 0, 1, head=0, model=model, model_id=revision)["baseline_verified"]
    with pytest.raises(ValueError):
        replay(root, 2, 0)


def test_incomplete_run(tmp_path, model):
    t = TraceSession(tmp_path / "partial", model, model_id="local", agents=3, rounds=2)
    with pytest.raises(ValueError, match="parent"):
        t.step(cases()[0][:3], [[0], [1], [2]])
    with pytest.raises(ValueError, match="Missing"):
        t.finish()
    with pytest.raises(ValueError, match="incomplete"):
        manifest(t.root)


def test_stats_and_pooled_distance():
    x = torch.tensor([[[1.0e9, 3]], [[1.0e9 + 1, 3]], [[1.0e9 + 2, 3]]], dtype=torch.float64)
    count, mu, sd = aggregate(x)
    assert count == 3
    torch.testing.assert_close(mu, torch.mean(x, dim=0))
    torch.testing.assert_close(sd, x.std(dim=0, correction=0))
    np.testing.assert_allclose(distances(x.numpy()).ravel(), [1, 0, 1])
    with pytest.raises(ValueError):
        aggregate(torch.empty(0, 3))
    with pytest.raises(ValueError):
        aggregate([[1.0, float("inf")]])
    with pytest.raises(ValueError):
        exchange(torch.ones(4), 5)
    assert Worker(2, 3).ids(11).tolist() == [2, 5, 8]


def test_unavailable_gpu_never_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        with workers("nccl"):
            pass
    with pytest.raises(ValueError):
        with workers("gloo", "cuda"):
            pass


def test_no_output_change_on_controlled_intervention(model):
    adapter = TransformerLensBackend(model)
    tokens, _ = cases()
    base = adapter.capture(tokens)[0]
    value = base["residual"][0, 1, 5].item()
    alt = adapter.intervene(tokens[:1], 1, feature=5, value=value)
    assert int(alt.argmax(-1)) == int(base["output"][0])
    torch.testing.assert_close(alt.max(), base["score"][0], rtol=1e-5, atol=1e-5)
