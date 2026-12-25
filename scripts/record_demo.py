"""Automated Playwright demo recorder & screenshot generator for NEXUS.

Run with:
    uv run --with playwright python scripts/record_demo.py

Outputs:
    docs/demo/nexus-demo.webm
    docs/demo/search-hybrid.png
    docs/demo/ask-citation.png
    docs/demo/ask-abstention.png
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path
from uuid import uuid4

from playwright.sync_api import Browser, Playwright, sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DOC = REPO_ROOT / "evaluation" / "corpus" / "incident-response-runbook.txt"
OUT_DIR = REPO_ROOT / "docs" / "demo"


def _launch_browser(p: Playwright, headless: bool) -> Browser:
    for channel in ("chrome", "msedge", None):
        try:
            if channel:
                return p.chromium.launch(headless=headless, channel=channel)
            return p.chromium.launch(headless=headless)
        except Exception:
            continue
    raise RuntimeError(
        "Unable to launch Chromium/Chrome/Edge. Run `uv run --with playwright playwright install chromium`."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Record NEXUS live UI demo and screenshots")
    parser.add_argument("--url", default=os.environ.get("NEXUS_DEMO_URL", "http://localhost:3000"))
    parser.add_argument("--headed", action="store_true", help="Show the browser window while recording")
    args = parser.parse_args()

    if not SAMPLE_DOC.exists():
        print(f"ERROR: Missing sample document {SAMPLE_DOC}", file=sys.stderr)
        return 1

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_video_dir = OUT_DIR / "_video_tmp"
    if tmp_video_dir.exists():
        shutil.rmtree(tmp_video_dir)
    tmp_video_dir.mkdir(parents=True, exist_ok=True)

    email = f"demo-{uuid4().hex[:8]}@example.com"
    password = "DemoPassword123!"
    console_errors: list[str] = []

    with sync_playwright() as p:
        browser = _launch_browser(p, headless=not args.headed)
        context = browser.new_context(
            viewport={"width": 1440, "height": 900},
            record_video_dir=str(tmp_video_dir),
            record_video_size={"width": 1440, "height": 900},
        )
        page = context.new_page()
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )

        # 1. Register a fresh owner-scoped account
        print(f"[1/6] Opening {args.url} and registering {email} ...")
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_timeout(800)
        page.get_by_role("tab", name="Create account").click()
        page.get_by_label("Email address").fill(email)
        page.get_by_label("Password").fill(password)
        page.get_by_role("button", name="Create account").click()
        page.get_by_role("button", name="Library").first.wait_for(state="visible", timeout=20_000)
        page.wait_for_timeout(800)

        # 2. Upload incident-response-runbook.txt & verify 3/3 embedded
        print("[2/6] Uploading incident-response-runbook.txt ...")
        page.get_by_role("button", name="Library").first.click()
        page.locator('input[type="file"]').set_input_files(str(SAMPLE_DOC))
        page.get_by_text("embedded 3/3").wait_for(state="visible", timeout=45_000)
        page.wait_for_timeout(1_200)

        # 3. Hybrid RRF Search + screenshot + SourceDrawer check
        print("[3/6] Running Hybrid RRF search ('Sev1 page') ...")
        page.get_by_role("button", name="Search").first.click()
        page.get_by_label("Search query").fill("Sev1 page")
        page.get_by_role("button", name="Search", exact=True).click()
        page.get_by_text("RRF:").first.wait_for(state="visible", timeout=20_000)
        page.wait_for_timeout(1_000)
        page.screenshot(path=str(OUT_DIR / "search-hybrid.png"))
        page.get_by_text("RRF:").first.click()
        page.get_by_role("dialog", name="Source excerpt preview").wait_for(state="visible", timeout=10_000)
        page.wait_for_timeout(1_200)
        page.keyboard.press("Escape")
        page.wait_for_timeout(500)

        # 4. Grounded Ask + clickable [S#] citation drawer + screenshot
        print("[4/6] Asking in-scope question and opening citation drawer ...")
        page.get_by_role("button", name="Ask").first.click()
        page.get_by_label("Ask a question").fill("Who must be paged immediately for a Sev1 incident?")
        page.get_by_role("button", name="Ask NEXUS").click()
        page.get_by_text("Grounded ·").first.wait_for(state="visible", timeout=180_000)
        page.wait_for_timeout(800)

        # Click inline [S#] citation chip if present, else first cited-source card
        chip = page.locator("article button", has_text="S1").first
        if chip.count() > 0:
            chip.click()
        else:
            page.get_by_text("incident-response-runbook.txt").first.click()
        page.get_by_role("dialog", name="Source excerpt preview").wait_for(state="visible", timeout=10_000)
        page.wait_for_timeout(1_200)
        page.screenshot(path=str(OUT_DIR / "ask-citation.png"))
        page.keyboard.press("Escape")
        page.wait_for_timeout(600)

        # 5. Fast amber Abstention + screenshot
        print("[5/6] Asking out-of-scope question (abstention check) ...")
        page.get_by_label("Ask a question").fill("Who won the 2018 FIFA World Cup?")
        page.get_by_role("button", name="Ask NEXUS").click()
        page.get_by_text("Insufficient evidence — NEXUS declined to answer").first.wait_for(
            state="visible", timeout=30_000
        )
        page.wait_for_timeout(1_200)
        page.screenshot(path=str(OUT_DIR / "ask-abstention.png"))

        # 6. Owner-scoped delete in Library
        print("[6/6] Deleting document in Library ...")
        page.get_by_role("button", name="Library").first.click()
        page.get_by_role("button", name="Delete incident-response-runbook.txt").click()
        page.get_by_role("button", name="Confirm delete").click()
        page.get_by_text("Your library is empty").wait_for(state="visible", timeout=15_000)
        page.wait_for_timeout(1_000)

        video = page.video
        context.close()
        browser.close()

        if video is not None:
            recorded_path = Path(video.path())
            target_video = OUT_DIR / "nexus-demo.webm"
            shutil.move(str(recorded_path), str(target_video))
            print(f"Saved video: {target_video} ({target_video.stat().st_size:,} bytes)")

    if tmp_video_dir.exists():
        shutil.rmtree(tmp_video_dir)

    for shot in ("search-hybrid.png", "ask-citation.png", "ask-abstention.png"):
        path = OUT_DIR / shot
        print(f"Saved screenshot: {path} ({path.stat().st_size:,} bytes)")

    if console_errors:
        print(f"Console errors observed ({len(console_errors)}):", console_errors, file=sys.stderr)
        return 1

    print("Demo recording completed with 0 console errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
