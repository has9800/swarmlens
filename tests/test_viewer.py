"""The viewer must be optional, local, bounded to the run and safe to open offline."""

import base64
import json
import re
import threading
from http.client import HTTPConnection
from pathlib import Path

import numpy as np
import pytest

from swarmlens import LiveViewer
from swarmlens.live import RoundWriter
from swarmlens.trial import record


def get(view, path):
    host, port = view.server.server_address
    assert host == "127.0.0.1"
    conn = HTTPConnection(host, port, timeout=3)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        return response.status, response.read()
    finally:
        conn.close()


def test_watch_counts_a_choice_as_the_test_runs(tmp_path):
    path = tmp_path / "choices.html"
    viewer = LiveViewer(rounds=3, track_output=7, save=path, open_browser=False)

    def run_test():
        yield [4, 4, 7]
        # The first round must reach the viewer before we calculate the second.
        state = json.loads(get(viewer, viewer.prefix + "updates/0")[1])
        assert state["frames"][0]["observed"] == 1 and not state["done"]
        yield [7, 4, 7]
        yield [7, 7, 7]

    viewer.watch(run_test())
    saved = path.read_text(encoding="utf8")
    frames = json.loads(re.search(r'id="record">(.*?)</script>', saved, re.DOTALL)[1])["frames"]
    assert [frame["observed"] for frame in frames] == [1, 2, 3]
    assert all(frame["tracked_output"] == 7 and frame["rounds"] == 3 for frame in frames)
    assert frames[1]["values"] == [7, 4, 7]


def test_record_round_tracks_zero_and_accepts_metrics():
    with LiveViewer(rounds=2, track_output=0, open_browser=False) as viewer:
        viewer.record_round([7, 7])
        viewer.record_round([0, 7], metrics={"Time": "5 ms"})
        frames = viewer.snapshot(0, False)["frames"]
        assert [frame["observed"] for frame in frames] == [0, 1]
        assert frames[1]["metrics"] == {"Time": "5 ms"}


@pytest.mark.parametrize("count", [1, 3])
def test_watch_reports_wrong_number_of_rounds(count, tmp_path):
    path = tmp_path / "choices.html"
    viewer = LiveViewer(rounds=2, open_browser=False, save=path)
    with pytest.raises(ValueError, match="Expected 2 rounds"):
        viewer.watch([[4, 7]] * count)
    assert not path.exists()


def test_viewer_explains_invalid_setup():
    with pytest.raises(ValueError, match="rounds"):
        LiveViewer(rounds=0)
    with pytest.raises(ValueError, match="track_output"):
        LiveViewer(track_output="7")
    with pytest.raises(RuntimeError, match="with LiveViewer"):
        LiveViewer(rounds=3).record_round([4, 4, 7])
    viewer = LiveViewer(rounds=3, open_browser=False)
    with viewer, pytest.raises(ValueError, match="expects 3 rounds"):
        viewer.log([4, 4, 7], rounds=2)


def test_tab_and_report_lifetime(tmp_path, monkeypatch):
    opened = []
    ready = threading.Event()

    def launch(url):
        opened.append(url)
        ready.set()

    monkeypatch.setattr("webbrowser.open_new_tab", launch)
    report = tmp_path / "report.html"
    report.write_bytes(b"<!doctype html><title>Finished</title>")
    observed = []

    def collect_final():
        assert view.finished.wait(timeout=3)
        observed.append(get(view, view.prefix + "updates/1"))

    with LiveViewer() as view:
        assert ready.wait(timeout=2)
        assert opened == [view.url]
        assert get(view, "/")[0] == 404
        assert get(view, view.prefix + "run.json")[0] == 404
        assert get(view, view.prefix + "updates/../0")[0] == 404
        status, page = get(view, view.prefix)
        assert status == 200 and b"data:font/woff2" in page
        view.log([1, 0, 1], rounds=1, relay=True)
        state = json.loads(get(view, view.prefix + "updates/0")[1])
        assert not state["done"]
        assert state["frames"][0]["observed"] == 2
        assert json.loads(get(view, view.prefix + "updates/1")[1])["frames"] == []
        view.show_report(report)
        reader = threading.Thread(target=collect_final)
        reader.start()
    reader.join(timeout=3)
    assert observed == [(200, report.read_bytes())]
    assert not view.thread.is_alive()
    assert not view.writer.directory.exists()
    with pytest.raises(OSError):
        get(view, view.prefix)


def test_portable_viewer_and_custom_outputs(monkeypatch, tmp_path):
    monkeypatch.setattr("webbrowser.open_new_tab", lambda _: pytest.fail("Unexpected browser launch"))
    path = tmp_path / "viewer.html"
    with LiveViewer(open_browser=False, title="</script><img>", save=path) as view:
        view.log([4, 4, 10], rounds=2, metrics={"Accuracy": 0.5})
        view.log([5, 5, 5], rounds=2)
    doc = path.read_text(encoding="utf8")
    assert view.prefix not in doc and "</script><img>" not in doc
    data = json.loads(re.search(r'id="record">(.*?)</script>', doc, re.DOTALL)[1])
    assert data["done"] and data["status"] == "Complete"
    assert data["frames"][0]["values"] == [4, 4, 10]
    assert [frame["observed"] for frame in data["frames"]] == [2, 1]
    with pytest.raises(FileExistsError), LiveViewer(open_browser=False, save=path):
        pytest.fail("Overwriting an existing report")


def test_abort_cleans_up_without_claiming_success(tmp_path):
    view = LiveViewer(open_browser=False, save=tmp_path / "viewer.html")
    with pytest.raises(RuntimeError, match="model failed"), view:
        raise RuntimeError("model failed")
    assert not view.save.exists()
    assert "stopped" in view.status
    assert not view.thread.is_alive() and not view.writer.directory.exists()


def test_writer_checks_phase_boundaries(tmp_path):
    writer = RoundWriter(tmp_path)
    with pytest.raises(ValueError):
        writer.log([0, 2], rounds=1, relay=True)
    writer.log([3, 7], rounds=2)
    with pytest.raises(ValueError):
        writer.log([1], rounds=2)
    writer.log([3, 8], rounds=2)
    with pytest.raises(ValueError):
        writer.log([3, 8], rounds=2)
    writer.log([1, 0], rounds=1, phase="Second run", relay=True)
    assert writer.count == 3 and not list(tmp_path.glob("*.part"))


def test_trace_session_sends_actual_model_outputs(tmp_path):
    root = tmp_path / "run"
    with LiveViewer(open_browser=False) as view:
        record(root, 37, 4, 11, 8, 0, viewer=view)
        frames = view.snapshot(0, False)["frames"]
    assert len(frames) == 4
    for r, frame in enumerate(frames, 1):
        bits = np.frombuffer(base64.b64decode(frame["bits"]), dtype=np.uint8)
        values = np.unpackbits(bits, bitorder="little", count=37)
        path = Path(root, "rank-0000", f"events-{r:04d}.npz")
        with np.load(path, allow_pickle=False) as row:
            np.testing.assert_array_equal(values, row["output"])
