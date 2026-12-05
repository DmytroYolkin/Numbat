"""#126 browser test: the control page's safety heartbeat (SAF-03) against the real coordinator (#67).

Needs the robot side (rosbridge + robot_side.py, no mock_control_link) and the laptop control server:
    PYTHONPATH="laptop;config" python -m numbat_laptop.control_server --no-whisper --port 8765 \
        --access-code numbat-demo --rosbridge ws://127.0.0.1:9090
    python reports/assets/126/run_browser_test.py --url http://127.0.0.1:8765/ --out <dir>

Scenarios (Chrome via Playwright; the laptop server stays up the whole time, only the page side changes):
  S0  no page open: a command sent straight to the server → the robot pauses about 3 s later
  S1  page open: heartbeat on, a task keeps running
  S2  page offline (browser network cut) → robot pauses; back online → page link on, robot stays paused
      until Continue
  S3  page tab closed → robot pauses
  S4  two pages (desktop + phone): close one → task keeps running; close the other → pause
  S5  (--background-min N, --headed) page window minimized for N minutes while a task runs → heartbeat keeps
      going (Web Worker timer); a main-thread probe timer in the same page shows the browser's throttling
Times "→ paused" are measured on the laptop clock, from the event to the first /api/status that shows
state paused (status relayed by rosbridge, 5 Hz). Robot-side heartbeat gaps come from robot_side.py's log.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import BrowserContext, Page, sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "50"))
from run_browser_test import Checks, Recorder  # noqa: E402  (#50's recorder and check list)

CODE = "numbat-demo"
REAL_BACKGROUND = ["--disable-background-timer-throttling", "--disable-backgrounding-occluded-windows",
                   "--disable-renderer-backgrounding"]
URL = "http://127.0.0.1:8765/"
EVENTS: list[dict] = []


def mark(name: str, **kw) -> float:
    t = time.time()
    EVENTS.append({"t": t, "event": name, **kw})
    print(f"  {time.strftime('%H:%M:%S')} {name} {kw if kw else ''}", flush=True)
    return t


def api(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(URL.rstrip("/") + path, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"X-Access-Code": CODE, "Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        return json.loads(e.read())


def robot() -> dict:
    return api("/api/status")["status"]


def wait_robot(pred, timeout_s: float, rec: Recorder | None = None) -> float | None:
    """Seconds until pred(status) holds (laptop clock), polling every 50 ms; None on timeout."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if pred(robot()):
            return time.time() - t0
        rec.wait(0.05) if rec else time.sleep(0.05)
    return None


def paused(s: dict) -> bool:
    return s.get("state") == "paused" and s.get("paused") is True


def running(s: dict) -> bool:
    return s.get("state") == "running"


def to_idle() -> None:
    if robot().get("state") not in ("idle", ""):
        api("/api/command", {"text": "stop", "source": "button"})
    wait_robot(lambda s: s.get("state") == "idle", 30)


def open_page(ctx: BrowserContext) -> Page:
    page = ctx.new_page()
    page.goto(URL)
    page.wait_for_timeout(300)
    if page.locator("#codeDlg").is_visible():
        page.fill("#codeInput", CODE)
        page.click("#codeForm button[type=submit]")
    page.locator("#collect button").first.wait_for(timeout=10000)
    page.wait_for_function("document.getElementById('safety').textContent.startsWith('on')", timeout=5000)
    return page


def safety(page: Page) -> str:
    return page.locator("#safety").inner_text().strip()


def start_task(how: str = "server") -> None:
    r = api("/api/command", {"text": "collect all erasers", "source": "button"})
    assert r.get("reply") == "accepted", r
    mark("task started", how=how, task=robot().get("task_id"))


MAIN_PROBE = """window.__mt = []; setInterval(() => window.__mt.push(Date.now()), 500);"""


def s5(br, a, ck: Checks, b: str) -> None:
    """Page in a minimized window for N minutes while a task runs. A main-thread probe timer (same 500 ms,
    added by the test, not part of the page) shows what the browser does to ordinary timers meanwhile."""
    ctx = br.new_context(viewport={"width": 1180, "height": 860})
    page = open_page(ctx)
    start_task("server, page open")
    page.evaluate(MAIN_PROBE)
    cdp = ctx.new_cdp_session(page)
    win = cdp.send("Browser.getWindowForTarget")["windowId"]
    cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {"windowState": "minimized"}})
    time.sleep(1.0)
    vis = page.evaluate("document.visibilityState")
    t5 = mark("S5 page hidden", visibility=vis)
    end = t5 + a.background_min * 60
    while time.time() < end and running(robot()):
        time.sleep(1.0)
    dur = time.time() - t5
    st = robot()
    mark("S5 end", hidden_s=round(dur, 1), state=st.get("state"), last_error=st.get("last_error"))
    cdp.send("Browser.setWindowBounds", {"windowId": win, "bounds": {"windowState": "normal"}})
    ticks = [t / 1000 for t in page.evaluate("window.__mt") if t / 1000 >= t5]
    gaps = sorted(y - x for x, y in zip(ticks, ticks[1:]))
    late = [x for x in gaps if x > 5]
    probe = {"ticks": len(ticks), "expected": int(dur / 0.5), "max_gap_s": round(gaps[-1], 1) if gaps else None,
             "gaps_over_5_s": len(late)}
    mark("S5 main-thread probe", **probe)
    ck.add(b, "S5 page really hidden (window minimized)", vis == "hidden", f"visibilityState {vis}")
    ck.add(b, f"S5 page hidden {a.background_min:g} min → task still running (worker heartbeat kept)",
           running(st) and dur >= a.background_min * 60 - 2,
           f"state {st.get('state')} after {dur:.0f} s; last_error {st.get('last_error')!r}")
    ck.add(b, "S5 for comparison: a main-thread 500 ms timer in the same page", True,
           f"{probe['ticks']} ticks of {probe['expected']} expected, max gap {probe['max_gap_s']} s, "
           f"{probe['gaps_over_5_s']} gaps > 5 s (informational)")
    page.screenshot(path=str(a.out / "s5_after_hidden.png"))
    to_idle()
    ctx.close()


def main() -> None:
    global URL
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=URL)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--background-min", type=float, default=0.0, help="S5: minutes with the page in a hidden tab")
    ap.add_argument("--headed", action="store_true", help="real window (needed for background-tab throttling)")
    ap.add_argument("--only-s5", action="store_true", help="skip S0–S4")
    a = ap.parse_args()
    URL = a.url
    a.out.mkdir(parents=True, exist_ok=True)
    ck = Checks()
    b = "chrome"
    with sync_playwright() as p:
        # Playwright turns Chrome's background throttling off by default; S5 needs it on, as for a real user.
        br = p.chromium.launch(channel="chrome", headless=not a.headed, ignore_default_args=REAL_BACKGROUND)
        to_idle()
        if a.only_s5:
            s5(br, a, ck, b)
            br.close()
            return finish(a, ck)

        # ---- S0: no page open → no heartbeat → pause
        mark("S0 begin")
        start_task("server, no page open")
        dt = wait_robot(paused, 10)
        st = robot()
        mark("S0 robot paused", after_s=dt, last_error=st.get("last_error"))
        ck.add(b, "S0 no page open: task pauses ≈ 3 s after start (contact lost)",
               dt is not None and 2.5 <= dt <= 4.5 and "contact" in (st.get("last_error") or ""),
               f"paused {dt if dt is None else round(dt, 2)} s after the accepted command; last_error {st.get('last_error')!r}")
        to_idle()

        # ---- S1: page open → heartbeat → task keeps running
        ctx = br.new_context(viewport={"width": 1180, "height": 860})
        page = open_page(ctx)
        rec = Recorder(page, a.out, "chrome_heartbeat")
        mark("S1 page open", safety=safety(page))
        ck.add(b, "S1 page shows Safety link on", safety(page).startswith("on"), safety(page))
        page.get_by_role("button", name="Collect all erasers", exact=True).click()
        assert wait_robot(running, 5, rec) is not None
        mark("task started", how="page button", task=robot().get("task_id"))
        rec.wait(8.0)
        st = robot()
        ck.add(b, "S1 task keeps running 8 s with the page open", running(st), f"state {st.get('state')}, phase {st.get('phase')}")
        page.screenshot(path=str(a.out / "s1_running_safety_on.png"))

        # ---- S2: page offline → pause; online again → link on, robot stays paused until Continue
        mark("S2 page offline")
        ctx.set_offline(True)
        dt = wait_robot(paused, 10, rec)
        st = robot()
        mark("S2 robot paused", after_s=dt, last_error=st.get("last_error"))
        ck.add(b, "S2 page offline → robot paused within 3 s + 1 heartbeat period (≤ 4.0 s)",
               dt is not None and dt <= 4.0 and "contact" in (st.get("last_error") or ""),
               f"paused {dt if dt is None else round(dt, 2)} s after the cut; last_error {st.get('last_error')!r}")
        rec.wait(1.0)
        off_text = safety(page)
        ck.add(b, "S2 offline page shows Safety link off + warning",
               off_text.startswith("off") and page.locator("#safetyNote").is_visible(), off_text)
        page.screenshot(path=str(a.out / "s2_offline_safety_off.png"))
        ctx.set_offline(False)
        mark("S2 page online")
        page.wait_for_function("document.getElementById('safety').textContent.startsWith('on')", timeout=5000)
        rec.wait(4.0)
        st = robot()
        ck.add(b, "S2 back online: Safety link on, robot stays paused (no auto-resume)",
               safety(page).startswith("on") and paused(st), f"safety {safety(page)!r}, state {st.get('state')}")
        page.screenshot(path=str(a.out / "s2_online_still_paused.png"))
        page.get_by_role("button", name="Continue", exact=True).click()
        dt = wait_robot(running, 8, rec)
        mark("S2 continued", after_s=dt)
        ck.add(b, "S2 Continue → running again", dt is not None, f"{dt if dt is None else round(dt, 2)} s")
        rec.wait(4.0)

        # ---- S4: second page (phone); closing one page keeps the task running
        phone = br.new_context(**p.devices["iPhone 13"])
        ppage = open_page(phone)
        rec.wait(1.5)
        ck.add(b, "S4 two pages open: both counted", "2 pages" in safety(page) and "2 pages" in safety(ppage),
               f"desktop {safety(page)!r}, phone {safety(ppage)!r}")
        ppage.screenshot(path=str(a.out / "s4_phone_two_pages.png"))
        rec.snap(force=True)
        rec.video(a.out)
        mark("S4 desktop page closed, phone page still open")
        page.close()
        time.sleep(8.0)
        st = robot()
        ck.add(b, "S4 desktop tab closed, phone open → task keeps running (8 s)", running(st),
               f"state {st.get('state')}, last_error {st.get('last_error')!r}")

        # ---- S3: last page (phone) closed → pause
        mark("S3 last page closed")
        ppage.close()
        dt = wait_robot(paused, 10)
        st = robot()
        mark("S3 robot paused", after_s=dt, last_error=st.get("last_error"))
        ck.add(b, "S3 last page closed → robot paused within 4.0 s",
               dt is not None and dt <= 4.0 and "contact" in (st.get("last_error") or ""),
               f"paused {dt if dt is None else round(dt, 2)} s after the close; last_error {st.get('last_error')!r}")
        to_idle()

        # ---- S5: page hidden (window minimized) for N minutes
        if a.background_min > 0:
            s5(br, a, ck, b)
        br.close()

    finish(a, ck)


def finish(a, ck: Checks) -> None:
    (a.out / "checks.json").write_text(json.dumps(ck.items, indent=1), encoding="utf-8")
    (a.out / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in EVENTS), encoding="utf-8")
    n_ok = sum(c["ok"] for c in ck.items)
    print(f"{n_ok} / {len(ck.items)} checks pass")


if __name__ == "__main__":
    main()
