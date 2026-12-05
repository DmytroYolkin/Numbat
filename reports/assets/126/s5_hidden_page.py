"""#126 S5: the control page hidden (window minimized) for N minutes in a plain Chrome, while a task runs.

Playwright keeps its pages "visible" (focus emulation, no background throttling), so this test drives a
normally started Chrome over raw CDP instead. A main-thread probe timer (500 ms, added by the test, not part
of the page) shows what Chrome does to ordinary timers in the same hidden page; the page's own heartbeat
timer runs in a Web Worker.

    PYTHONPATH="laptop;config" python reports/assets/126/s5_hidden_page.py --chrome <chrome.exe> \
        --profile <empty dir> --minutes 6 --out <dir>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
import urllib.request
from pathlib import Path

from numbat_laptop.rosbridge import WebSocket

URL, CODE, PORT = "http://127.0.0.1:8765", "numbat-demo", 9335


def http(path: str, method: str = "GET", base: str = f"http://127.0.0.1:{PORT}"):
    return json.loads(urllib.request.urlopen(urllib.request.Request(base + path, method=method), timeout=10).read())


def api(path: str, body: dict | None = None) -> dict:
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode() if body else None, method="POST" if body else "GET",
                                 headers={"X-Access-Code": CODE, "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


class Cdp:
    def __init__(self, ws_url: str):
        self.ws, self.n = WebSocket(ws_url), 0

    def call(self, method: str, params: dict | None = None) -> dict:
        self.n += 1
        self.ws.send_text(json.dumps({"id": self.n, "method": method, "params": params or {}}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get("id") == self.n:
                return m.get("result", m)

    def js(self, expr: str):
        return self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})["result"].get("value")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--minutes", type=float, default=6.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []

    def mark(event: str, **kw):
        log.append({"t": time.time(), "event": event, **kw})
        print(time.strftime("%H:%M:%S"), event, kw, flush=True)

    proc = subprocess.Popen([a.chrome, f"--remote-debugging-port={PORT}", f"--user-data-dir={a.profile}",
                             "--no-first-run", "--no-default-browser-check", URL + "/"])
    try:
        time.sleep(4)
        target = next(t for t in http("/json") if t["type"] == "page" and "8765" in t["url"])
        page = Cdp(target["webSocketDebuggerUrl"])
        page.js(f"localStorage.setItem('numbat_code', '{CODE}'); location.reload()")
        time.sleep(3)
        if api("/api/status")["status"].get("state") not in ("idle", ""):
            api("/api/command", {"text": "stop", "source": "button"})
            time.sleep(20)
        safety = page.js("document.getElementById('safety').textContent")
        r = api("/api/command", {"text": "collect all erasers", "source": "button"})
        mark("task started", reply=r.get("reply"), safety=safety)
        page.js("window.__mt = []; setInterval(() => window.__mt.push(Date.now()), 500); 1")
        browser = Cdp(http("/json/version")["webSocketDebuggerUrl"])
        win = browser.call("Browser.getWindowForTarget", {"targetId": target["id"]})["windowId"]
        browser.call("Browser.setWindowBounds", {"windowId": win, "bounds": {"windowState": "minimized"}})
        time.sleep(1)
        t0 = time.time()
        mark("S5 page hidden", visibility=page.js("document.visibilityState"))
        while time.time() - t0 < a.minutes * 60:
            st = api("/api/status")["status"]
            if st.get("state") != "running":
                break
            time.sleep(1)
        st = api("/api/status")["status"]
        mark("S5 end", hidden_s=round(time.time() - t0, 1), state=st.get("state"), last_error=st.get("last_error"),
             visibility=page.js("document.visibilityState"))
        ticks = [t / 1000 for t in page.js("window.__mt") if t / 1000 >= t0]
        gaps = sorted(y - x for x, y in zip(ticks, ticks[1:]))
        mark("S5 main-thread probe", ticks=len(ticks), expected=int((time.time() - t0) / 0.5),
             max_gap_s=round(gaps[-1], 1) if gaps else None, gaps_over_5_s=sum(g > 5 for g in gaps))
        browser.call("Browser.setWindowBounds", {"windowId": win, "bounds": {"windowState": "normal"}})
        api("/api/command", {"text": "stop", "source": "button"})
    finally:
        proc.terminate()
        (a.out / "s5_events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log), encoding="utf-8")


if __name__ == "__main__":
    main()
