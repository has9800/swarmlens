"""An opt-in, loopback-only viewer. Only the coordinating process starts a server."""

import base64
import json
import secrets
import sys
import threading
import webbrowser
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from .dashboard import inline_json, relay_template


class RoundWriter:
    """Publish finished rounds atomically, including from a separate rank-zero process."""

    def __init__(self, directory, *, track_output=None):
        self.directory = Path(directory)
        self.track_output = track_output
        self.count = 0
        self.phases = {}

    def log(self, outputs, *, rounds, phase="Recording", relay=False, metrics=None):
        """Record the global vector of output IDs in agent order, once per round."""
        import numpy as np

        values = np.asarray(outputs)
        if values.ndim != 1 or not values.size or values.dtype.kind not in "biu":
            raise ValueError("Each round needs a list of integer output IDs, one per agent")
        if type(rounds) is not int or rounds < 1 or not isinstance(phase, str) or not phase:
            raise ValueError("Use a named phase and a positive integer round count")
        shape = (len(values), rounds, relay)
        expected, seen = self.phases.get(phase, (shape, 0))
        if shape != expected:
            raise ValueError("Keep the same agents, round count and routing rule within each phase")
        if seen >= rounds:
            raise ValueError(f"Expected {rounds} rounds but received round {seen + 1}")
        frame = {"phase": phase, "agents": len(values), "rounds": rounds, "metrics": metrics or {}}
        if relay:
            if self.track_output not in (None, 1):
                raise ValueError("The relay map always tracks output 1")
            if not ((values == 0) | (values == 1)).all():
                raise ValueError("Relay outputs must be binary")
            bits = np.packbits(values, bitorder="little")
            frame.update(bits=base64.b64encode(bits).decode("ascii"), observed=int(values.sum()))
        elif self.track_output is not None:
            frame.update(
                values=values.tolist(),
                tracked_output=self.track_output,
                observed=int(np.count_nonzero(values == self.track_output)),
            )
        else:
            frame.update(values=values.tolist(), observed=int(np.unique(values).size))
        target = self.directory / f"{self.count}.json"
        temp = target.with_suffix(".part")
        temp.write_text(inline_json(frame), encoding="utf8")
        temp.replace(target)
        self.phases[phase] = (shape, seen + 1)
        self.count += 1


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # The capability URL must not appear in an HTTP access log.

    def do_GET(self):
        view = self.server.view
        path = self.path
        if path == view.prefix:
            data, kind, final = view.page, "text/html", False
            view.connected.set()
        elif path.startswith(view.prefix + "updates/"):
            index = path.removeprefix(view.prefix + "updates/")
            if not index.isdecimal() or len(index) > 10:
                return self.send_error(404)
            final = view.finished.is_set()
            if final and view.report is not None:
                # A pinned tab still needs the last rounds before it can open the report.
                if int(index) < view.writer.count:
                    final = False
                    data, kind = (
                        inline_json(view.snapshot(int(index), False)).encode(),
                        "application/json",
                    )
                else:
                    data, kind = view.report, "text/plain"
            else:
                state = view.snapshot(int(index), final)
                data, kind = inline_json(state).encode(), "application/json"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", kind + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            return
        if final:
            view.delivered.set()


class LiveViewer:
    """Open one browser tab for a run. No account, network service or background daemon."""

    def __init__(
        self,
        *,
        rounds: int | None = None,
        track_output: int | None = None,
        save=None,
        title="Swarm activity",
        open_browser=True,
        port=0,
    ):
        """Set rounds once per experiment. track_output counts agents choosing that output ID."""
        if rounds is not None and (type(rounds) is not int or rounds < 1):
            raise ValueError("rounds must be a positive integer")
        if track_output is not None and type(track_output) is not int:
            raise ValueError("track_output must be an integer output ID")
        self.rounds = rounds
        self.track_output = track_output
        self.open_browser = open_browser
        self.port = port
        self.title = title
        self.save = Path(save) if save else None
        self.status = "Starting"
        self.success = "Complete"
        self.report = None
        self.connected = threading.Event()
        self.finished = threading.Event()
        self.delivered = threading.Event()

    def __enter__(self):
        if self.finished.is_set() or hasattr(self, "server"):
            raise RuntimeError("Create a new viewer for each run")
        if self.save and self.save.exists():
            raise FileExistsError(self.save)
        self.template = relay_template("live")
        self.prefix = "/" + secrets.token_urlsafe(24) + "/"
        self.page = self._html(
            {"title": self.title, "frames": [], "done": False, "status": self.status}
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        self.server.view = self
        self.url = f"http://127.0.0.1:{self.server.server_port}{self.prefix}"
        self.temp = TemporaryDirectory(prefix="swarmlens-view-")
        self.writer = RoundWriter(self.temp.name, track_output=self.track_output)
        self.thread = threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()
        print(f"SwarmLens viewer: {self.url}", file=sys.stderr, flush=True)
        if self.open_browser:
            # A text browser or slow desktop launcher should never stall the workers.
            threading.Thread(target=webbrowser.open_new_tab, args=(self.url,), daemon=True).start()
        return self

    def watch(self, outputs_by_round):
        """Open the viewer and read one round at a time from a list or a running test."""
        if self.rounds is None:
            raise ValueError("Set the total first, for example LiveViewer(rounds=3)")
        with self:
            for outputs in outputs_by_round:
                self.record_round(outputs)
            if self.writer.count != self.rounds:
                raise ValueError(f"Expected {self.rounds} rounds but received {self.writer.count}")

    def record_round(self, outputs, *, metrics=None):
        """Record one output per agent in the same order as the previous round."""
        self.log(outputs, metrics=metrics)

    def log(self, outputs, *, rounds=None, phase="Recording", relay=False, metrics=None):
        """Log a round with optional phase and routing settings for multi-stage tests."""
        if not hasattr(self, "writer") or self.finished.is_set():
            raise RuntimeError(
                "Use 'with LiveViewer(...) as viewer:' or call viewer.watch(outputs_by_round)"
            )
        if rounds is not None and self.rounds is not None and rounds != self.rounds:
            raise ValueError(f"This viewer expects {self.rounds} rounds, got rounds={rounds}")
        total = self.rounds if rounds is None else rounds
        if total is None:
            raise ValueError("Set the total first, for example LiveViewer(rounds=3)")
        self.writer.log(outputs, rounds=total, phase=phase, relay=relay, metrics=metrics)

    def _html(self, data):
        return self.template.replace("__PAYLOAD__", inline_json(data)).encode()

    def snapshot(self, index, done):
        frames = []
        while (path := self.writer.directory / f"{index}.json").exists():
            frames.append(json.loads(path.read_text(encoding="utf8")))
            index += 1
        return {"title": self.title, "frames": frames, "done": done, "status": self.status}

    def show_report(self, path):
        """Hand the generated, self-contained explorer to the tab on successful completion."""
        self.report = Path(path).read_bytes()

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is not None:
                self.report = None
                self.status = "Run stopped. See the terminal for details."
            else:
                self.status = self.success
                if self.report is None and self.save is not None:
                    self.save.parent.mkdir(parents=True, exist_ok=True)
                    with self.save.open("xb") as output:
                        output.write(self._html(self.snapshot(0, True)))
                    print(f"Saved viewer: {self.save}", file=sys.stderr)
            self.finished.set()
            # Bound the wait even if a user closed their tab or no browser is installed.
            if self.connected.is_set() or self.open_browser:
                self.delivered.wait(2)
        finally:
            self.server.shutdown()
            self.server.server_close()
            self.thread.join()
            self.temp.cleanup()


def viewer_options(parser):
    group = parser.add_argument_group("local viewer")
    group.add_argument(
        "--viewer", action="store_true", help="Open the interactive viewer during the run"
    )
    group.add_argument(
        "--no-browser", action="store_true", help="Print the viewer URL without opening it"
    )
    group.add_argument("--viewer-port", type=int, default=0, help="Loopback port, default automatic")


def viewer_for(args, title, *, save=None, primary=True):
    if not args.viewer or not primary:
        return nullcontext()
    if not 0 <= args.viewer_port <= 65535:
        raise ValueError("Choose a viewer port from 0 to 65535")
    return LiveViewer(open_browser=not args.no_browser, port=args.viewer_port, title=title, save=save)
