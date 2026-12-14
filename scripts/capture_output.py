"""Capture real assessment stdout and its screenshot for submission."""

from __future__ import annotations

import html
import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    completed = subprocess.run(
        [sys.executable, "assessment.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    (output / "execution.txt").write_text(completed.stdout)
    document = (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        "<title>AeroVantage X9 - execution output</title>"
        "<style>body{margin:0;padding:32px;background:#101820;color:#e8edf2;}"
        "h1{font:600 24px system-ui;margin:0 0 20px;}"
        "pre{font:15px/1.65 monospace;white-space:pre-wrap;overflow-wrap:anywhere;}"
        "</style><h1>Industrial Drone &amp; Hardware Technical Manual Assistant</h1>"
        "<pre>$ uv run python assessment.py\n\n"
        + html.escape(completed.stdout)
        + "</pre></html>"
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        try:
            page = browser.new_page(
                viewport={"width": 1440, "height": 1100}, device_scale_factor=1
            )
            page.set_content(document, wait_until="load")
            page.screenshot(path=str(output / "execution.png"), full_page=True)
        finally:
            browser.close()


if __name__ == "__main__":
    main()
