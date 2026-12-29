"""Create a portable, offline report from a verified trace. No external services."""

import json
from pathlib import Path


def render_explorer(data, path):
    assets = Path(__file__).parent / "assets"
    template = (assets / "explorer.html").read_text(encoding="utf8")
    for src in ("style.css", "viewer.js"):
        template = template.replace("@@" + src + "@@", (assets / src).read_text(encoding="utf8"))
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    Path(path).write_text(template.replace("@@data@@", payload), encoding="utf8")
