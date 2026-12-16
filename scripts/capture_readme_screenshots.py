"""Capture real screenshots of an already running local TraceGuard Streamlit app.

This script does not prepare a dataset, call Qwen, fabricate data, or upload anything.
Review all screenshots locally before committing them to a public repository.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "screenshots"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8501")
    parser.add_argument("--manual", action="store_true", help="Open the app and guide interactive viewport captures.")
    args = parser.parse_args()

    parsed = urlsplit(args.url)
    if parsed.scheme != "http" or parsed.hostname not in ("localhost", "127.0.0.1", "::1") or parsed.username or parsed.password:
        parser.error("Use an HTTP loopback URL, such as http://127.0.0.1:8501.")
    try:
        with urlopen(args.url, timeout=5) as response:
            if response.status != 200:
                raise RuntimeError(f"Unexpected status {response.status}")
    except (URLError, OSError, RuntimeError) as exc:
        print(f"Could not reach TraceGuard at {args.url}: {exc}", file=sys.stderr)
        print("Start the app in another terminal using start.bat, then run this script again.", file=sys.stderr)
        return 1

    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Install the optional Playwright package: python -m pip install playwright", file=sys.stderr)
        return 1

    OUTPUT.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = None
        errors = []
        # Windows normally has Microsoft Edge installed; no browser download is necessary.
        for channel in ("msedge", "chrome", None):
            try:
                kwargs = {"headless": not args.manual}
                if channel:
                    kwargs["channel"] = channel
                browser = p.chromium.launch(**kwargs)
                break
            except Exception as exc:
                errors.append(f"{channel or 'bundled Chromium'}: {exc}")
        if browser is None:
            print("No compatible browser was available. Install Edge/Chrome or run: python -m playwright install chromium", file=sys.stderr)
            return 1

        context = browser.new_context(viewport={"width": 1600, "height": 1080}, device_scale_factor=1, color_scheme="dark")
        page = context.new_page()
        page.set_default_timeout(120_000)

        def save(name: str, heading=None) -> None:
            if heading is not None:
                heading.wait_for(state="visible")
                heading.evaluate("(el) => el.scrollIntoView({block: 'start', behavior: 'instant'})")
            page.wait_for_timeout(1200)
            target = OUTPUT / name
            page.screenshot(path=str(target), animations="disabled", full_page=False)
            print(f"Captured {target.relative_to(ROOT)}", flush=True)

        def sidebar_mode(name: str):
            sidebar = page.locator('[data-testid="stSidebar"]')
            sidebar.get_by_text(name, exact=True).click()
            page.wait_for_timeout(1000)

        def top():
            title = page.get_by_role("heading", name="TraceGuard | Incident investigation", exact=True)
            title.wait_for(state="visible")
            title.evaluate("(el) => el.scrollIntoView({block: 'start', behavior: 'instant'})")

        try:
            page.goto(args.url, wait_until="domcontentloaded", timeout=60_000)
            page.get_by_role("heading", name="TraceGuard | Incident investigation", exact=True).wait_for(state="visible")

            if args.manual:
                stages = [
                    ("investigation.png", "In Investigate, select an incident with useful records and show the unusual-record scores (and optionally a cited investigation)."),
                    ("evidence.png", "Select Evidence explorer and scroll to the incident timeline and evidence section."),
                    ("vae.png", "In Investigate, expand How the trained VAE generates feature profiles and click Generate feature profiles. Scroll so the panel is visible."),
                    ("evaluation.png", "Select Evaluation, then Integrated evaluation, and scroll to the retrieval metrics or comparison chart."),
                ]
                for filename, instruction in stages:
                    print("\n" + instruction)
                    print("Review the visible data, then return to this terminal.")
                    answer = input(f"Press Enter to capture {filename}, or type 'skip' to skip: ").strip().lower()
                    if answer != "skip":
                        save(filename)
            else:
                # Capture the real records; no example log data or fake outputs are created.
                print("Capturing investigation workspace...", flush=True)
                page.get_by_role("heading", name="1. Review unusual records", exact=True).wait_for(state="visible")
                # The trained VAE should expose this panel; absence is a meaningful setup failure.
                page.get_by_text("How the trained VAE generates feature profiles", exact=True).wait_for(state="visible")
                top()
                save("investigation.png")

                print("Capturing evidence explorer...", flush=True)
                sidebar_mode("Evidence explorer")
                page.get_by_role("heading", name="1. Review unusual records", exact=True).wait_for(state="hidden")
                timeline = page.get_by_role("heading", name="3. Review original evidence and timeline", exact=True)
                timeline.wait_for(state="visible")
                page.locator('[data-testid="stPlotlyChart"]').first.wait_for(state="visible")
                save("evidence.png", timeline)

                print("Capturing generated feature profiles...", flush=True)
                sidebar_mode("Investigate")
                section = page.get_by_text("How the trained VAE generates feature profiles", exact=True)
                section.wait_for(state="visible")
                section.click()
                page.get_by_role("button", name="Generate feature profiles", exact=True).click()
                page.wait_for_timeout(2500)
                save("vae.png", section)

                print("Capturing integrated evaluation...", flush=True)
                sidebar_mode("Evaluation")
                table_title = page.get_by_text("Relevance, abstention and anomaly exposure", exact=True)
                table_title.wait_for(state="visible")
                save("evaluation.png", table_title)

            print("\nScreenshot capture completed. Review every image in docs/screenshots before publishing.")
            print("If a viewport needs adjustment, rerun with --manual or replace the image with a real screenshot.")
        except Exception as exc:
            print(f"Capture stopped: {exc}", file=sys.stderr)
            print("Some images may have been captured. Use --manual for interactive capture, or follow docs/SCREENSHOTS.md.", file=sys.stderr)
            return 1
        finally:
            context.close()
            browser.close()

    expected = ("investigation.png", "evidence.png", "vae.png", "evaluation.png")
    missing = [name for name in expected if not (OUTPUT / name).is_file()]
    if missing:
        print("Missing screenshots: " + ", ".join(missing), file=sys.stderr)
        print("Complete the missing screenshots before committing the README.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
