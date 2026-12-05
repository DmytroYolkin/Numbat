"""#50 browser test of the control page with Playwright: every command by button and by voice, CTL-04.

Needs the robot side (rosbridge + mock_coordinator.py) and the laptop side (run_laptop_side.py) running.
    python reports/assets/50/run_browser_test.py --url http://127.0.0.1:8080/ --out <dir>

Chrome (desktop, fake microphone): all commands by button, by voice (push-to-talk) and by text.
Chrome with iPhone 13 emulation (screen, touch, UA): phone layout, buttons, CTL-04, voice.
--webkit: also WebKit (Safari's engine) with iPhone 13 emulation; needs `playwright install webkit`.
Writes checks.json, screenshots and one video per browser to --out.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from playwright.sync_api import Page, sync_playwright

CODE = "numbat-demo"


class Recorder:
    """Screen recording without Playwright's ffmpeg download: JPEG frames at <= fps while the test
    waits, stitched into an mp4 by the system ffmpeg with the real frame times."""

    def __init__(self, page: Page, out: Path, name: str, fps: float = 5.0):
        self.page, self.dir, self.name, self.period = page, out / f"frames_{name}", name, 1.0 / fps
        self.dir.mkdir(parents=True, exist_ok=True)
        self.frames: list[tuple[float, Path]] = []
        self.last = 0.0

    def snap(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.period:
            return
        self.last = now
        path = self.dir / f"{len(self.frames):05d}.jpg"
        try:
            self.page.screenshot(path=str(path), type="jpeg", quality=70)
            self.frames.append((now, path))
        except Exception:  # noqa: BLE001  page navigating: skip the frame
            pass

    def wait(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.snap()
            time.sleep(0.03)

    def video(self, out: Path) -> Path | None:
        import shutil
        import subprocess

        if len(self.frames) < 2 or not shutil.which("ffmpeg"):
            return None
        lst = self.dir / "frames.txt"
        lines = []
        for (t, f), (t2, _) in zip(self.frames, self.frames[1:] + [(self.frames[-1][0] + 1.0, None)]):
            lines += [f"file '{f.name}'", f"duration {max(0.04, t2 - t):.3f}"]
        lst.write_text("\n".join(lines + [f"file '{self.frames[-1][1].name}'"]) + "\n")
        mp4 = out / f"recording_{self.name}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,fps=10", "-pix_fmt", "yuv420p", "-c:v", "libx264",
                        "-crf", "30", str(mp4)], check=True)
        return mp4


REC: Recorder | None = None
TOUCH = False


class Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, browser: str, name: str, ok: bool, detail: str = "") -> None:
        self.items.append({"browser": browser, "check": name, "ok": bool(ok), "detail": detail})
        print(f"[{browser}] {'PASS' if ok else 'FAIL'} {name} {detail}", flush=True)


def state(page: Page) -> str:
    if REC:
        REC.snap()
    return page.locator("#state").inner_text().strip()


def wait_state(page: Page, want: str, timeout_s: float = 10.0) -> float | None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if state(page) == want:
            return time.monotonic() - t0
        time.sleep(0.05)
    return None


def last_log(page: Page) -> str:
    page.wait_for_timeout(100)
    return page.locator("#log li").first.inner_text()


def command_and_wait(page: Page, click, expect_reply: str, timeout_s: float = 8.0) -> str:
    before = page.locator("#log li").count()
    click()
    end = time.monotonic() + timeout_s
    while page.locator("#log li").count() <= before:
        if time.monotonic() > end:
            raise TimeoutError(f"no command result within {timeout_s} s")
        REC.wait(0.05) if REC else time.sleep(0.05)
    text = last_log(page)
    return text if text.lower().startswith(expect_reply) else f"UNEXPECTED: {text}"


def login(page: Page, url: str) -> None:
    page.goto(url)
    page.locator("#codeInput").wait_for(state="visible", timeout=10000)   # first /api call → 401 → dialog
    page.fill("#codeInput", CODE)
    page.click("#codeForm button[type=submit]")
    page.locator("#collect button").first.wait_for(timeout=10000)
    page.wait_for_timeout(500)
    if state(page) not in ("Idle", "—"):   # a task left over from an earlier run: start clean
        page.get_by_role("button", name="Stop", exact=True).click()
    wait_state(page, "Idle", 15)


def stop_to_idle(page: Page, ck: Checks, b: str, how: str, click) -> None:
    res = command_and_wait(page, click, "accepted")
    ok = not res.startswith("UNEXPECTED")
    t_stopping = wait_state(page, "Stopping", 5)
    t_idle = wait_state(page, "Idle", 10)
    ck.add(b, f"stop by {how} → Stopping → Idle", ok and t_stopping is not None and t_idle is not None, res.splitlines()[0])


def ctl04(page: Page, ck: Checks, b: str, how: str, click) -> None:
    """Pause: the page must show Pausing… (or 'Pause sent') and never Paused before the robot confirms."""
    t0 = time.monotonic()
    seen, paused_at = set(), None
    click()
    while time.monotonic() - t0 < 8:
        s = state(page)
        note = page.locator("#pauseNote").inner_text() if page.locator("#pauseNote").is_visible() else ""
        seen.add(s if not note else f"{s} | {note}")
        if s == "Paused":
            paused_at = time.monotonic() - t0
            break
        time.sleep(0.05)
    shown_pausing = any(x.startswith("Pausing") for x in seen)
    ck.add(b, f"CTL-04 pause by {how}: Pausing… shown, Paused only after robot confirmation",
           shown_pausing and paused_at is not None and paused_at >= 2.3,
           f"Paused after {paused_at if paused_at is None else round(paused_at, 2)} s "
           f"(mock confirms after 2.5 s); states seen: {sorted(seen)}")


def hold_to_talk(page: Page, seconds: float = 1.5) -> None:
    if TOUCH:   # phones: tap to start, tap again to send (the page's tap mode)
        page.locator("#ptt").tap()
        REC.wait(seconds) if REC else page.wait_for_timeout(int(seconds * 1000))
        page.locator("#ptt").tap()
        return
    box = page.locator("#ptt").bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.down()
    REC.wait(seconds) if REC else page.wait_for_timeout(int(seconds * 1000))
    page.mouse.up()


def run(page: Page, url: str, out: Path, b: str, ck: Checks, voice: bool, full: bool) -> None:
    global REC, TOUCH
    REC = Recorder(page, out, b)
    TOUCH = "iphone" in b
    try:
        _run(page, url, out, b, ck, voice, full)
    finally:
        REC.snap(force=True)
        mp4 = REC.video(out)
        print(f"[{b}] recording: {mp4} ({len(REC.frames)} frames)", flush=True)
        REC = None


def _run(page: Page, url: str, out: Path, b: str, ck: Checks, voice: bool, full: bool) -> None:
    login(page, url)
    labels = [t.strip() for t in page.locator("#collect button").all_inner_texts()]
    controls = [t.strip() for t in page.locator(".controls button").all_inner_texts()]
    ck.add(b, "CTL-06 a button for every command", len(labels) >= 5 and "Sort everything" in labels
           and controls == ["Pause", "Continue", "Stop"], f"{labels} + {controls}")
    page.screenshot(path=str(out / f"{b}_01_idle.png"), full_page=not TOUCH)

    # ---- buttons
    classes = [l for l in labels if l.startswith("Collect all")] if full else labels[1:2]
    for i, label in enumerate(classes):
        res = command_and_wait(page, lambda: page.get_by_role("button", name=label, exact=True).click(), "accepted")
        ck.add(b, f"button '{label}' accepted, Running", not res.startswith("UNEXPECTED") and wait_state(page, "Running", 5) is not None, res.splitlines()[0])
        if i == 0:
            other = next(l for l in labels if l != label and l.startswith("Collect"))
            res = command_and_wait(page, lambda: page.get_by_role("button", name=other, exact=True).click(), "busy")
            ck.add(b, "collect while running → busy shown", not res.startswith("UNEXPECTED"), res.splitlines()[0])
            REC.wait(2.5)
            ctl04(page, ck, b, "button", lambda: page.get_by_role("button", name="Pause", exact=True).click())
            page.screenshot(path=str(out / f"{b}_02_paused.png"), full_page=not TOUCH)
            res = command_and_wait(page, lambda: page.get_by_role("button", name="Continue", exact=True).click(), "accepted")
            ck.add(b, "button Continue → Running", not res.startswith("UNEXPECTED") and wait_state(page, "Running", 5) is not None, res.splitlines()[0])
            REC.wait(5.0)   # let a place happen: objects per box and the report get numbers
            page.screenshot(path=str(out / f"{b}_03_running.png"), full_page=not TOUCH)
        stop_to_idle(page, ck, b, "button", lambda: page.get_by_role("button", name="Stop", exact=True).click())
    report = page.locator("#report").inner_text()
    ck.add(b, "TSK-02 task report shown after stop", "stopped by user" in report and "Box 1" in report, report.replace("\n", " ")[:160])
    page.screenshot(path=str(out / f"{b}_04_report.png"), full_page=not TOUCH)
    res = command_and_wait(page, lambda: page.get_by_role("button", name="Sort everything", exact=True).click(), "accepted")
    ck.add(b, "button 'Sort everything' accepted", not res.startswith("UNEXPECTED") and wait_state(page, "Running", 5) is not None, res.splitlines()[0])
    stop_to_idle(page, ck, b, "button", lambda: page.get_by_role("button", name="Stop", exact=True).click())

    # ---- voice (push-to-talk)
    if voice:
        disabled = page.locator("#ptt").is_disabled()
        if disabled:
            ck.add(b, "voice available", False, page.locator("#ptt").inner_text())
        else:
            phrases = (["collect all eraser", "pause", "continue", "stop", "sort everything", "stop", "don't stop"]
                       if full else ["collect all screwdriver", "stop"])
            for phrase in phrases:
                expect = "rejected" if phrase.startswith("don't") else "accepted"
                try:
                    if phrase == "pause":
                        REC.wait(1.5)
                        ctl04(page, ck, b, "voice", lambda: hold_to_talk(page))
                        continue
                    res = command_and_wait(page, lambda: hold_to_talk(page), expect if expect != "rejected" else "error", 15)
                except Exception as e:  # noqa: BLE001  e.g. no microphone in this browser
                    ck.add(b, f"voice '{phrase}' → {expect}", False,
                           f"{type(e).__name__}; page hint: {page.locator('#pttHint').inner_text()[:120]}")
                    break
                ok = not res.startswith("UNEXPECTED")
                ck.add(b, f"voice '{phrase}' → {expect}", ok, res.replace("\n", " ")[:140])
                if phrase == "stop":
                    wait_state(page, "Idle", 10)
                elif expect == "accepted" and phrase != "continue":
                    wait_state(page, "Running", 5)
            page.screenshot(path=str(out / f"{b}_05_voice.png"), full_page=not TOUCH)

    # ---- text box
    if full:
        page.fill("#textCmd", "collect all small block")
        res = command_and_wait(page, lambda: page.press("#textCmd", "Enter"), "accepted")
        ck.add(b, "text box 'collect all small block' accepted", not res.startswith("UNEXPECTED"), res.splitlines()[0])
        stop_to_idle(page, ck, b, "text", lambda: (page.fill("#textCmd", "cancel"), page.press("#textCmd", "Enter")))
        page.fill("#textCmd", "is the robot done?")
        res = command_and_wait(page, lambda: page.press("#textCmd", "Enter"), "error")
        ck.add(b, "question rejected with a message (CTL-03)", "Questions are not commands" in res, res.replace("\n", " ")[:140])
    page.screenshot(path=str(out / f"{b}_06_end.png"), full_page=not TOUCH)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", choices=["chromium", "mobile", "webkit"])
    ap.add_argument("--webkit", action="store_true", help="also run WebKit (needs `playwright install webkit`)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ck = Checks()
    with sync_playwright() as p:
        if a.only in (None, "chromium"):
            br = p.chromium.launch(channel="chrome", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
            ctx = br.new_context(viewport={"width": 1180, "height": 860}, permissions=["microphone"])
            run(ctx.new_page(), a.url, a.out, "chromium", ck, voice=True, full=True)
            ctx.close()
            br.close()
        if a.only in (None, "mobile"):
            # Phone layout and touch in Chrome (iPhone 13 screen, touch, mobile UA). Not Safari: see --webkit.
            br = p.chromium.launch(channel="chrome", args=["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"])
            phone = {k: v for k, v in p.devices["iPhone 13"].items() if k != "default_browser_type"}
            ctx = br.new_context(**phone, permissions=["microphone"])
            run(ctx.new_page(), a.url, a.out, "chrome-iphone13", ck, voice=True, full=False)
            ctx.close()
            br.close()
        if a.webkit or a.only == "webkit":
            br = p.webkit.launch()
            iphone = dict(p.devices["iPhone 13"])
            ctx = br.new_context(**iphone)
            try:
                ctx.grant_permissions(["microphone"])
            except Exception as e:  # noqa: BLE001
                ck.add("webkit-iphone13", "microphone permission", False, str(e)[:120])
            run(ctx.new_page(), a.url, a.out, "webkit-iphone13", ck, voice=True, full=False)
            ctx.close()
            br.close()
    (a.out / "checks.json").write_text(json.dumps(ck.items, indent=2) + "\n")
    failed = [c for c in ck.items if not c["ok"]]
    print(f"\n{len(ck.items) - len(failed)}/{len(ck.items)} checks passed")


if __name__ == "__main__":
    main()
