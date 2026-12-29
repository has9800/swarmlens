"""End-to-end tests against the bundled small TransformerLens checkpoint."""

import base64
import json
import re
import shutil

import numpy as np
import pytest
import torch

from swarmlens import relay
from swarmlens.analysis import report
from swarmlens.backends import TransformerLensBackend
from swarmlens.intervention import screen
from swarmlens.replay import replay
from swarmlens.store import TraceSession, load_npz, manifest, read_round, shard_path
from swarmlens.trial import analyze, locate, record


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    torch.set_num_threads(1)
    path = tmp_path_factory.mktemp("trial") / "odd"
    # Ragged last microbatch, odd swarm size, singleton final cohort.
    record(path, 37, 8, 5, 9, 0.1)
    return path, analyze(path, group_size=6)


def test_isolated_origin_and_branch(run):
    root, res = run
    assert res["detected"]["span"] == "R02-A00005"
    assert res["detected"]["count_above_noise"] == 1
    assert res["trajectory"][0]["different"] == 0
    assert res["first_receivers"] == [10, 11]
    assert [x["observed"] for x in res["trajectory"]] == [0, 1, 2, 4, 8, 16, 32, 37]
    assert all(x["patched"] == 0 for x in res["trajectory"])
    assert res["patch"]["sham_verified"] and res["source_replay"]["baseline_verified"]
    assert res["patch"]["marker"] == 6 and res["patch"]["zero"] == 1
    assert res["downstream_distinct_agents"] == 37
    assert res["checks"]["links"] == 37 * 2 * 7
    assert res["max_profile_error"] < 3e-5
    assert sum(p.stat().st_size for p in root.glob("rank-*/raw*.npz")) <= int(0.1 * 1024**2)


def test_all_head_controls(run):
    _, res = run
    cases = res["patch"]["cases"]
    assert len(cases) == 8
    assert cases[5]["donor_bits"] == [1, 0, 0, 0, 0, 0, 0, 1]
    assert all(row["zero_flips"] == 0 for row in cases)
    assert res["patch"]["calibration_correct"] == 64


def test_every_marker_is_replayed(tmp_path):
    # Exercise the two markers on which the patch fails as well as all six successes.
    torch.set_num_threads(1)
    outcomes = {}
    for s in range(8):
        root = tmp_path / str(s)
        record(root, 8, 5, s, 8, 0)
        result = analyze(root, group_size=3, export=False)
        assert result["detected"]["agent"] == s
        assert result["checks"]["retained"] == 0
        outcomes[result["patch"]["marker"]] = result["trajectory"][-1]["patched"]
    assert outcomes == {m: 8 if m in (4, 11) else 0 for m in range(4, 12)}


def test_compact_view_decodes_every_row(run):
    root, _ = run
    html = (root / "trial.html").read_text()
    blob = re.search(r'<script type="application/json" id="record">(.*?)</script>', html, re.S)
    data = json.loads(blob.group(1))
    ix = np.frombuffer(base64.b64decode(data["codes"]), dtype=np.uint8).reshape(8, 37)
    raw = np.unpackbits(
        np.frombuffer(base64.b64decode(data["retained"]), dtype=np.uint8), bitorder="little"
    )[: 8 * 37].reshape(8, 37)
    for r in range(1, 9):
        events = read_round(root, manifest(root), r)
        np.testing.assert_array_equal(events["kept"], raw[r - 1])
        for name in ("tokens", "residual", "heads", "score", "output"):
            expected = np.array(data["profiles"][name])[ix[r - 1]]
            np.testing.assert_allclose(events[name], expected, atol=3e-5, rtol=0)
    np.testing.assert_allclose(np.asarray(data["profiles"]["attention"]).sum(-1), 1.0, atol=1e-5)


def test_no_pulse_is_quiet(tmp_path):
    torch.set_num_threads(1)
    model = relay.load_model()
    root = tmp_path / "quiet"
    writer = TraceSession(
        root,
        model,
        model_id="relay-" + relay.fingerprint(),
        agents=22,
        rounds=3,
        raw_bytes=0,
        experiment={"kind": "relay", "pulse": -1, "pulse_round": 2},
    )
    observed = None
    for r in range(1, 4):
        x, edges = relay.inputs(writer.ids, r, observed, 22, -1)
        observed = writer.step(x, edges)
    writer.finish()
    assert locate(root, manifest(root), 8) is None
    with pytest.raises(ValueError, match="No activation change"):
        analyze(root)


@pytest.mark.parametrize("field", ["parents", "tokens", "output", "residual", "heads"])
def test_tampering_is_rejected(run, tmp_path, field):
    root = shutil.copytree(run[0], tmp_path / "session")
    path = shard_path(root, 0, 3)
    data = load_npz(path)
    data[field].flat[0] += 1
    np.savez_compressed(path, **data)
    with pytest.raises((AssertionError, ValueError)):
        report(root, render=False)


def test_partial_run_and_wrong_model(run, tmp_path):
    root = shutil.copytree(run[0], tmp_path / "session")
    cfg = json.loads((root / "run.json").read_text())
    cfg["model_id"] = "different"
    (root / "run.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="checkpoint"):
        analyze(root)
    (root / "complete.json").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        manifest(root)


def test_feature_and_head_controls(run):
    root, _ = run
    assert replay(root, 2, 5, layer=1, head=1)["new_output"] == 1
    assert abs(replay(root, 2, 5, layer=0, feature=3, value=25)["original_token_logit_delta"]) > 1e-5
    with pytest.raises(ValueError):
        replay(root, 2, 5, layer=0, feature=32, value=1)
    with pytest.raises(ValueError):
        screen(relay.load_model(), [4, 0, 0, 0, 2])


def test_external_model_adapter_and_generic_report(tmp_path):
    torch.set_num_threads(1)
    model = relay.make_model().eval()
    root = tmp_path / "custom"
    writer = TraceSession(
        root,
        model,
        model_id="example-untrained-v1",
        agents=5,
        rounds=2,
        layers=[0],
        batch_size=3,
        raw_bytes=0,
        probe_heads=True,
    )
    x = relay.cases()[0][:5]
    writer.step(x, torch.full((5, 2), -1))
    writer.step(x, torch.tensor([[3, 2], [1, 0], [1, 4], [4, 2], [0, 2]]))
    writer.finish()
    result = report(root)
    assert result["spans"] == 10 and result["probe_runs"] == 40
    assert (root / "explorer.html").is_file()
    assert replay(root, 2, 1, layer=0, head=2, model=model, model_id="example-untrained-v1")[
        "probe_verified"
    ]
    with pytest.raises(ValueError):
        TransformerLensBackend(model, layers=[0, 0])
    with pytest.raises(ValueError, match="parent"):
        TraceSession(tmp_path / "bad", model, model_id="x", agents=1, rounds=1).step(x[:1], [[0]])
