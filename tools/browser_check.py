"""Offline UI smoke test for the supplied report. Requires Playwright and Chromium."""

import os
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

base = Path("runs/browser-check").resolve()
base.mkdir(parents=True, exist_ok=True)
url = (
    Path(sys.argv[1]).resolve().as_uri()
    if len(sys.argv) > 1
    else (Path(__file__).resolve().parents[1] / "examples/relay10k/trial.html").as_uri()
)
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
    for width in [1380, 390, 320, 820]:
        page = b.new_page(viewport={"width": width, "height": 900}, offline=True)
        page.set_default_timeout(3500)
        errors = []
        page.on("pageerror", lambda e, log=errors: log.append(str(e)))
        page.goto(url)
        assert page.evaluate("""async () => {
            await document.fonts.ready;
            return [...document.fonts].some(f => f.family.includes('Source Sans 3') && f.status === 'loaded');
        }""")
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert page.locator(".relay-note").is_visible()
        assert "real swarms" in page.locator(".relay-note").inner_text().lower()
        print(
            width,
            "Overflow",
            page.evaluate("document.documentElement.scrollWidth - window.innerWidth"),
            "errors",
            errors,
            flush=True,
        )
        page.screenshot(path=base / f"page{width}.png", full_page=True)
        if errors:
            raise ValueError(errors)
        assert page.locator("#active").inner_text() == "2,048"
        assert page.locator("#groups button").count() == 100
        page.locator("#source").click()
        assert page.locator("#traceId").inner_text() == "R02-A01701"
        assert page.locator("#active").inner_text() == "1"
        page.locator("#links .node").nth(2).click()
        assert page.locator("#traceId").inner_text() == "R03-A03402"
        page.locator("#links .node").first.click()
        assert page.locator("#traceId").inner_text() == "R02-A01701"
        page.locator("#agentId").fill("A09999")
        page.locator("#agentId").press("Enter")
        assert page.locator("#traceId").inner_text() == "R02-A09999"
        page.locator("#agentId").fill("10000")
        page.locator("#agentId").press("Enter")
        assert "Use ID" in page.locator("#error").inner_text()
        page.locator("#layers button").first.click()
        page.locator("#heads button").last.click()
        page.locator("#dims button").nth(31).click()
        assert "d31" in page.locator("#feature").inner_text()
        page.locator("#groups button").nth(18).click()
        assert page.locator("#selectedGroup").inner_text() == "Group 18"
        page.locator("#list button").nth(9).click()
        assert page.locator("#traceId").inner_text() == "R02-A01809"
        page.locator("#next").click()
        page.locator("#prev").click()
        page.locator("#play").click()
        page.wait_for_timeout(770)
        page.locator("#play").click()
        page.locator("#compare").click()
        page.screenshot(path=base / f"patch{width}.png", full_page=True)
        assert "6 of 8" in page.locator("#patchdetails").inner_text()
        page.locator("#patchheads button").first.click()
        assert "Layer 0 · Head 0" in page.locator("#patchdetails").inner_text()
        page.locator("#timebars button").last.click()
        assert page.locator("#active").inner_text() == "10,000"
        page.locator("#methods").click()
        assert page.locator("#params").is_visible()
        page.screenshot(path=base / f"notes{width}.png", full_page=True)
        assert page.evaluate("document.documentElement.scrollWidth === window.innerWidth")
        with page.expect_download() as dl:
            page.locator("#save").click()
        assert dl.value.suggested_filename == "SwarmLens-trial.json"
        assert not errors, errors
        page.close()
    b.close()
