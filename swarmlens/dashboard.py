"""Self-contained HTML reports. Fonts and scripts work offline."""

import base64
import json
from functools import lru_cache
from pathlib import Path

ASSETS = Path(__file__).parent / "assets"


@lru_cache
def stylesheet(name):
    css = (ASSETS / name).read_text(encoding="utf8")
    font = (ASSETS / "source-sans-3-latin-wght-normal.woff2").read_bytes()
    license_text = (ASSETS / "OFL.txt").read_text(encoding="utf8")
    return (
        css
        + f"""
/* Source Sans 3, Latin variable font via Fontsource.
{license_text} */
@font-face {{
  font-family: "Source Sans 3";
  font-weight: 200 900;
  font-style: normal;
  font-display: swap;
  src: url(data:font/woff2;base64,{base64.b64encode(font).decode("ascii")}) format("woff2");
}}
"""
    )


def relay_template(name):
    template = (ASSETS / f"{name}.html").read_text(encoding="utf8")
    template = template.replace(
        "__RELAY_NOTE__",
        "<strong>In this demo,</strong> each sender passes the 1 to two agents. "
        "That’s why the number of senders doubles at first. "
        "In real swarms, a message can spread unevenly or die out.",
    )
    script = "\n".join((ASSETS / f"{stem}.js").read_text(encoding="utf8") for stem in ("flow", name))
    return template.replace("__TRIAL_STYLE__", stylesheet("trial.css")).replace(
        "__TRIAL_SCRIPT__", script
    )


def inline_json(data):
    return json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def render_explorer(data, path):
    template = (ASSETS / "explorer.html").read_text(encoding="utf8")
    template = template.replace("@@style.css@@", stylesheet("style.css"))
    template = template.replace("@@viewer.js@@", (ASSETS / "viewer.js").read_text(encoding="utf8"))
    Path(path).write_text(template.replace("@@data@@", inline_json(data)), encoding="utf8")
