"""Check the real live viewer with several rounds of the bundled trace, without a GPU."""

import os
import sys
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from swarmlens import LiveViewer

TRACE = ROOT / "examples" / "relay10k"


def publish(viewer, r):
    with np.load(TRACE / "rank-0000" / f"events-{r:04d}.npz", allow_pickle=False) as shard:
        viewer.log(shard["output"], rounds=16, relay=True)


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=os.environ.get("CHROMIUM"))
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        with LiveViewer(open_browser=False) as view:
            page.goto(view.url)
            expect(page.locator("#waiting")).to_be_visible()
            for r in range(1, 4):
                publish(view, r)
                expect(page.locator(".round:enabled")).to_have_count(r)
            page.locator(".round").nth(1).click()
            page.locator("#agentId").fill("1701")
            page.locator("#agentId").press("Enter")
            expect(page.locator("#agentTitle")).to_have_text("A01701 · Output 1")
            page.locator("#actions button").first.click()
            expect(page.locator("#agentTitle")).to_have_text("A03402 · Output 1")
            publish(view, 4)
            expect(page.locator(".round:enabled")).to_have_count(4)
            expect(page.locator("#roundTitle")).to_have_text("Round 03")
            page.locator("#follow").click()
            expect(page.locator("#roundTitle")).to_have_text("Round 04")
            for width in (320, 390, 820, 1380):
                page.set_viewport_size({"width": width, "height": 900})
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            for r in range(5, 17):
                publish(view, r)
            expect(page.locator("#active")).to_have_text("10,000")
            page.locator("#prev").click()
            view.show_report(TRACE / "trial.html")
        expect(page.locator("#report")).to_be_visible()
        page.locator("#report").click()
        page.locator("#source").click()
        expect(page.locator("#traceId")).to_have_text("R02-A01701")
        assert not errors, errors
        browser.close()
    print("Live updates, selection, follow, mobile layout and report handoff passed.")


if __name__ == "__main__":
    main()
