"""#126: heartbeat gaps and contact-loss pause times from robot_side.py's log (robot clock only).

    python analyze.py robot126.jsonl events.jsonl > summary.json

events.jsonl (laptop clock, from run_browser_test.py) only cuts the log into scenarios; the laptop and
robot clocks differ by a fraction of a second, so no number below mixes them.
"""
from __future__ import annotations

import json
import statistics
import sys


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def gaps(times: list[float]) -> dict:
    d = [b - a for a, b in zip(times, times[1:])]
    if not d:
        return {"n": len(times)}
    d.sort()
    return {"n": len(times), "rate_hz": round((len(times) - 1) / (times[-1] - times[0]), 2),
            "gap_median_s": round(statistics.median(d), 3), "gap_p95_s": round(d[int(0.95 * (len(d) - 1))], 3),
            "gap_max_s": round(d[-1], 3)}


def main() -> None:
    robot, events = load(sys.argv[1]), load(sys.argv[2])
    t_first = events[0]["t"] - 5
    robot = [r for r in robot if r["t"] >= t_first]
    hb = [r["t"] for r in robot if r["ev"] == "heartbeat"]
    ev = {e["event"]: e["t"] for e in events}
    out: dict = {}

    # Contact-loss pauses: time from the last heartbeat before the pause to the paused status (robot clock).
    # "pausing" = the watchdog fired; "paused" = base stopped, confirmed (CTL-04).
    pauses = []
    prev_running = pausing = None          # prev_running = first status of the current running stretch
    for r in robot:
        if r["ev"] != "status":
            continue
        if r["state"] == "running" and prev_running is None:
            prev_running, pausing = r, None
        if r["state"] not in ("running", "pausing", "paused"):
            prev_running = pausing = None
        if r["state"] == "pausing" and "contact" in r["last_error"] and prev_running:
            pausing = r
        if r["state"] == "paused" and r["paused"] and "contact" in r["last_error"] and prev_running:
            before = [t for t in hb if t <= (pausing or r)["t"]]
            last_hb = before[-1] if before and before[-1] > prev_running["t"] else None
            ref, ref_name = (last_hb, "last_heartbeat") if last_hb else (prev_running["t"], "task_start")
            pauses.append({"from": ref_name,
                           "to_pausing_s": round(pausing["t"] - ref, 3) if pausing else None,
                           "to_paused_s": round(r["t"] - ref, 3)})
            prev_running = pausing = None
    out["contact_loss_pauses"] = pauses

    def window(a: str, b: str) -> list[float]:
        if a not in ev or b not in ev:
            return []
        return [t for t in hb if ev[a] + 1.0 <= t <= ev[b] - 0.5]

    out["heartbeat_one_page_S1"] = gaps(window("S1 page open", "S2 page offline"))
    out["heartbeat_after_reconnect_S2"] = gaps(window("S2 page online", "S4 desktop page closed, phone page still open"))
    out["heartbeat_phone_only_S4"] = gaps(window("S4 desktop page closed, phone page still open", "S3 last page closed"))
    out["heartbeat_hidden_tab_S5"] = gaps(window("S5 page hidden", "S5 end"))
    for name, a, b in [("S0_no_page", "S0 begin", "S0 robot paused"), ("S2_offline", "S2 page offline", "S2 page online")]:
        if a in ev and b in ev:
            out[f"heartbeats_during_{name}"] = len([t for t in hb if ev[a] + 0.5 <= t <= ev[b]])
    out["heartbeats_total"] = len(hb)
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
