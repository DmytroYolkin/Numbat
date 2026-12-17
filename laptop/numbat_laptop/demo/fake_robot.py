"""Fake robot for tests and rehearsal: the same HTTP API as the navigation page (:8888),
the VLA page (:8892) and the robot agent (:8893), with a simulated arena.

Status texts copy the real pages so the mission runner judges results the same way.
``POST /fake/fail {"skill": "drive_to_box"}`` makes the next job of that kind fail.
"""
from __future__ import annotations

import io
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

BOXES = {0: ("home", -1.1, -1.1), 1: ("box_1", -0.95, 1.25), 2: ("box_2", -0.3, 1.27),
         3: ("box_3", 0.35, 1.29), 4: ("box_4", 1.0, 1.31)}


def _jpeg(kind: str, w: int = 640, h: int = 400, label: str = "") -> bytes:
    """A simple drawn camera frame (PIL). Returns b"" when Pillow is missing."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return b""
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    if kind == "depth":
        stops = [(26, 16, 66), (74, 16, 121), (155, 47, 127), (233, 84, 98), (253, 160, 111), (252, 233, 176)]
        top = int(h * 0.38)
        d.rectangle([0, 0, w, top], fill=(8, 6, 26))
        for y in range(top, h):
            f = (y - top) / max(1, h - top) * (len(stops) - 1)
            i = min(int(f), len(stops) - 2)
            a, b = stops[i], stops[i + 1]
            t = f - i
            d.line([(0, y), (w, y)], fill=tuple(int(a[k] + (b[k] - a[k]) * t) for k in range(3)))
        d.rectangle([int(w * .16), int(h * .2), int(w * .43), int(h * .4)], fill=(46, 18, 99))
        d.rounded_rectangle([int(w * .2), int(h * .7), int(w * .55), int(h * .78)], radius=12, fill=(254, 180, 123))
    else:
        d.rectangle([0, 0, w, int(h * .38)], fill=(220, 224, 230))
        d.rectangle([0, int(h * .38), w, h], fill=(236, 231, 224))
        if kind == "base":
            d.rectangle([int(w * .16), int(h * .18), int(w * .43), int(h * .4)], fill=(196, 150, 96))
            d.rectangle([int(w * .26), int(h * .22), int(w * .33), int(h * .33)], fill=(20, 24, 39))
            d.rounded_rectangle([int(w * .2), int(h * .7), int(w * .38), int(h * .78)], radius=10, fill=(238, 95, 28))
            d.rectangle([int(w * .38), int(h * .725), int(w * .58), int(h * .755)], fill=(170, 176, 186))
            d.rectangle([int(w * .17), int(h * .64), int(w * .6), int(h * .82)], outline=(245, 158, 11), width=3)
        else:
            d.polygon([(int(w * .1), 0), (int(w * .4), 0), (int(w * .42), int(h * .45)), (int(w * .2), int(h * .47))],
                      fill=(30, 38, 56))
            d.polygon([(int(w * .62), 0), (int(w * .9), 0), (int(w * .8), int(h * .47)), (int(w * .58), int(h * .45))],
                      fill=(30, 38, 56))
            d.rounded_rectangle([int(w * .44), int(h * .42), int(w * .56), int(h * .8)], radius=14, fill=(238, 95, 28))
    d.text((12, h - 24), (label or kind).upper() + "  ·  FAKE ROBOT", fill=(15, 23, 42) if kind != "depth" else (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


def _map_png(size: int = 160) -> bytes:
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return b""
    img = Image.new("L", (size, size), 205)
    d = ImageDraw.Draw(img)
    d.rectangle([10, 10, size - 11, size - 11], fill=254, outline=0, width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class FakeRobot:
    """Shared simulated state for the three fake pages. ``speed`` > 1 makes everything faster."""

    def __init__(self, speed: float = 1.0):
        self.speed = speed
        self.lock = threading.RLock()
        self.pose = [-1.1, -1.1, math.pi / 2]
        self.trail: list[list[float]] = []
        self.targets = [
            {"id": 1, "class": "screwdriver", "x": -0.6, "y": 0.35, "state": "confirmed", "score": 0.93},
            {"id": 4, "class": "screwdriver", "x": 0.0, "y": 0.4, "state": "confirmed", "score": 0.91},
            {"id": 6, "class": "screwdriver", "x": 1.1, "y": -0.6, "state": "confirmed", "score": 0.88},
            {"id": 2, "class": "glue_stick", "x": 0.9, "y": 0.8, "state": "confirmed", "score": 0.87},
            {"id": 3, "class": "eraser", "x": 1.2, "y": 0.2, "state": "confirmed", "score": 0.83},
            {"id": 5, "class": "small_block", "x": 0.0, "y": -0.8, "state": "confirmed", "score": 0.9},
        ]
        self.estop = False
        self.job: dict[str, Any] = {"active": False, "status": "Ready", "cancel": False}
        self.holding: dict | None = None
        self.episode = {"state": "idle", "goal_id": "", "object_class": "", "instruction": "", "chunks": 0,
                        "image_age_ms": 0.0, "elapsed_s": 0.0, "outcome": "", "reason": ""}
        self.gripper = 0.95
        self.joints = [9.9, -15.0, -56.0, -10.0, 4.0, -126.7]
        self.release = {"state": "idle", "message": ""}
        self.fail_next: set[str] = set()
        self.energy_j = 0.0
        self._last_t = time.time()
        self.logs: list[str] = []
        self.jpg = {k: _jpeg(k) for k in ("wrist", "base", "depth")}
        self.map_png = _map_png()

    # ---- helpers ----
    def _dt(self, s: float) -> float:
        return s / self.speed

    def activity(self) -> str:
        if self.episode["state"] in ("running", "moving_carry"):
            return "vla"
        if self.job["active"]:
            return "nav"
        return "idle"

    def _drive_to(self, x: float, y: float, seconds: float) -> bool:
        x0, y0 = self.pose[0], self.pose[1]
        steps = max(1, int(seconds * 10))
        heading = math.atan2(y - y0, x - x0)
        for i in range(1, steps + 1):
            time.sleep(self._dt(seconds / steps))
            with self.lock:
                if self.job["cancel"] or self.estop:
                    return False
                f = i / steps
                self.pose = [x0 + (x - x0) * f, y0 + (y - y0) * f, heading]
                self.trail.append([round(self.pose[0], 3), round(self.pose[1], 3)])
                del self.trail[:-300]
        return True

    def _job(self, kind: str, body) -> None:
        with self.lock:
            self.job = {"active": True, "status": "Starting...", "cancel": False}
        ok = True
        fail = kind in self.fail_next
        self.fail_next.discard(kind)
        if kind == "scan":
            for i in range(1, 9):
                with self.lock:
                    self.job["status"] = f"Step {i}/8: rotating to {i * 45}°"
                time.sleep(self._dt(0.5))
                if self.job["cancel"] or self.estop:
                    ok = False
                    break
            final = "360° scan complete!"
        elif kind == "item":
            name = body.get("class", "item")
            with self.lock:
                self.job["status"] = f"Visual approach {name} (0.40 m)..."
            ok = self._drive_to(float(body["x"]) - 0.25, float(body["y"]) - 0.1, 3.0)
            final = f"Timed out approaching {name}" if fail else f"Stopped in front of {name}!"
        else:  # tag
            tid = int(body.get("id", 0))
            name, x, y = BOXES.get(tid, ("tag", 0.0, 0.0))
            with self.lock:
                self.job["status"] = f"Visual docking {name} (0.80m, +2°)"
            ok = self._drive_to(x, y - 0.3 if tid else y, 3.0)
            final = (f"Timed out docking to {name}" if fail else
                     f"Arrived at {name} (estimated bumper gap 7.0 cm)" if tid else f"Arrived at {name}!")
        with self.lock:
            if self.estop:
                final = "Stopped by E-STOP"
            elif not ok:
                final = "Cancelled"
            self.job = {"active": False, "status": final, "cancel": False}

    def start_job(self, kind: str, body: dict) -> bool:
        with self.lock:
            if self.estop:
                self.job["status"] = "Blocked: E-STOP is ON — click Clear Stop first"
                return True
            if self.job["active"]:
                return False
        threading.Thread(target=self._job, args=(kind, body), daemon=True).start()
        return True

    def start_episode(self, body: dict) -> tuple[bool, str]:
        with self.lock:
            if self.episode["state"] in ("running", "moving_carry"):
                return False, "Episode already running"
            self.episode.update(state="moving_carry", object_class=body.get("object_class", ""),
                                instruction=body.get("instruction", ""), chunks=0, outcome="", reason="", elapsed_s=0.0)
        fail = "vla_pick" in self.fail_next
        self.fail_next.discard("vla_pick")

        def run() -> None:
            time.sleep(self._dt(0.6))
            t0 = time.time()
            with self.lock:
                if self.episode["state"] == "canceling":
                    self.episode.update(state="canceled", outcome="canceled", reason="Canceled before pick")
                    return
                self.episode["state"] = "running"
            for _ in range(12):
                time.sleep(self._dt(0.3))
                with self.lock:
                    if self.episode["state"] == "canceling":
                        self.episode.update(state="canceled", outcome="canceled", reason="Goal canceled")
                        return
                    self.episode["chunks"] += 1
                    self.episode["elapsed_s"] = round(time.time() - t0, 1)
            with self.lock:
                if fail:
                    self.episode.update(state="failed", outcome="failure", reason="Goal rejected by vla_adapter")
                else:
                    self.episode.update(state="done", outcome="success", reason="max chunks")
                    self.gripper = 0.3
        threading.Thread(target=run, daemon=True).start()
        return True, "Episode started"

    def start_release(self) -> None:
        fail = "release" in self.fail_next
        self.fail_next.discard("release")
        with self.lock:
            self.release = {"state": "running", "message": "Moving 5 cm forward"}

        def run() -> None:
            for msg in ("Moving 5 cm forward", "Opening gripper", "Back to carry pose"):
                with self.lock:
                    if self.release["state"] == "stopped":
                        return
                    self.release["message"] = msg
                time.sleep(self._dt(0.5))
            with self.lock:
                if fail:
                    self.release = {"state": "failed", "message": "IK: target out of reach"}
                    return
                self.gripper = 0.95
                self.release = {"state": "done", "message": "Released 5.0 cm forward"}
                # the object went into the box: it disappears from the map
                if self.holding is not None:
                    self.targets = [t for t in self.targets if t["id"] != self.holding.get("id")]
                    self.holding = None
        threading.Thread(target=run, daemon=True).start()

    def telemetry(self) -> dict:
        act = self.activity()
        now = time.time()
        w = {"vla": 14.6, "nav": 7.8, "idle": 6.4}[act] + 0.4 * math.sin(now * 2.1)
        with self.lock:
            self.energy_j += w * (now - self._last_t)
            self._last_t = now
        return {"available": True, "source": "fake", "power_w": round(w, 2), "energy_j": round(self.energy_j, 1),
                "ram_free_gb": round(2.1 if act == "vla" else 2.6, 2), "ram_total_gb": 7.4,
                "gpu_pct": 88 if act == "vla" else 30, "cpu_pct": 38 if act == "vla" else 45,
                "temp_c": 52 if act == "vla" else 46, "t": now}

    # ---- state documents ----
    def nav_state(self) -> dict:
        with self.lock:
            nearest = None
            if self.holding is None:
                for t in self.targets:
                    if math.hypot(t["x"] - self.pose[0], t["y"] - self.pose[1]) < 0.35:
                        nearest = t
            return {
                "src": "fake", "estop": self.estop, "pose": list(self.pose), "odom_pose": list(self.pose),
                "trail": self.trail[-120:], "plan_pts": [], "scan_pts": [],
                "map_meta": {"w": 160, "h": 160, "res": 0.025, "ox": -2.0, "oy": -2.0}, "map_ver": 1,
                "map_quality": {"walls_ok": 24, "walls_total": 24}, "map_phase": "locked", "map_err": "",
                "scan_active": self.job["active"], "scan_status": self.job["status"], "avoid_on": True,
                "yolo_model": "yolo26n-seg (fake)", "yolo_ms": 38.0, "yolo_dets": [],
                "visible_tags": [], "settled": not self.job["active"],
                "targets": [dict(t) for t in self.targets],
                "apriltags": [{"id": k, "name": v[0], "x": v[1], "y": v[2]} for k, v in BOXES.items()],
                "_near": nearest,
            }

    def vla_status(self) -> dict:
        with self.lock:
            t = self.telemetry()
            return {
                "joints_deg": list(self.joints), "gripper": self.gripper, "js_age_s": 0.05,
                "cams": {"wrist": {"fps": 15.0, "age_s": 0.05}, "base": {"fps": 15.0, "age_s": 0.05}},
                "episode": dict(self.episode),
                "models": {"active": "smolvla-v2-trt", "models": [
                    {"id": "smolvla-v2-trt", "label": "SmolVLA-v2 · TensorRT"},
                    {"id": "act-v2-trt", "label": "ACT-v2 · TensorRT"}], "params": {}, "error": "", "switching": False},
                "compute": {"ram_free_gb": t["ram_free_gb"], "ram_total_gb": 7.4, "cpu_pct": t["cpu_pct"],
                            "gpu_pct": t["gpu_pct"], "temp_c": t["temp_c"], "chunk_hz": 3.3,
                            "last_chunk_gap_ms": 306.0, "last_image_age_ms": 120.0},
                "logs": self.logs[-20:],
            }


def make_handler(robot: FakeRobot, service: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _json(self, code: int, obj: Any) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _bytes(self, ctype: str, data: bytes) -> None:
            self.send_response(200 if data else 503)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _mjpeg(self, key: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                for _ in range(600):
                    jpg = robot.jpg[key]
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.2)
            except OSError:
                pass
            self.close_connection = True

        def do_GET(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            if service == "nav":
                if p == "/state":
                    st = robot.nav_state()
                    st.pop("_near", None)
                    return self._json(200, st)
                if p == "/frame.jpg":
                    return self._bytes("image/jpeg", robot.jpg["base"])
                if p == "/map.png":
                    return self._bytes("image/png", robot.map_png)
            elif service == "vla":
                if p == "/api/status":
                    return self._json(200, robot.vla_status())
                if p in ("/stream/wrist.mjpg", "/stream/base.mjpg"):
                    return self._mjpeg("wrist" if "wrist" in p else "base")
            elif service == "agent":
                if p == "/api/status":
                    with robot.lock:
                        return self._json(200, {"release": dict(robot.release), "telemetry": robot.telemetry(),
                                                "depth": {"available": True, "fps": 5.0},
                                                "joints_deg": list(robot.joints), "gripper": robot.gripper})
                if p == "/depth.jpg":
                    return self._bytes("image/jpeg", robot.jpg["depth"])
                if p == "/api/depth_points":
                    pts = [[round(r * math.cos(math.radians(a)), 2), round(r * math.sin(math.radians(a)), 2), 0.0]
                           for r in (0.4 + 0.1 * i for i in range(13)) for a in range(-30, 31, 5)]
                    return self._json(200, {"frame": "base_footprint", "points": pts})
            self._json(404, {"ok": False, "message": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            p = urlparse(self.path).path
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                body = {}
            ok = {"ok": True}
            if p == "/fake/fail":
                robot.fail_next.add(str(body.get("skill", "")))
                return self._json(200, ok)
            if service == "nav":
                if p == "/scan_map":
                    robot.start_job("scan", body)
                elif p == "/dock_item":
                    with robot.lock:
                        match = [t for t in robot.targets
                                 if abs(t["x"] - float(body.get("x", 0))) < 0.05 and abs(t["y"] - float(body.get("y", 0))) < 0.05]
                    robot.start_job("item", body)
                    if match:
                        robot.holding = match[0]
                elif p == "/dock_tag":
                    robot.start_job("tag", body)
                elif p in ("/cancel_scan",):
                    with robot.lock:
                        if robot.job["active"]:
                            robot.job["cancel"] = True
                elif p == "/estop":
                    with robot.lock:
                        robot.estop = True
                        robot.job["cancel"] = True
                elif p == "/reset":
                    with robot.lock:
                        robot.estop = False
                elif p == "/goal":
                    robot.start_job("tag", {"id": -1})
                elif p == "/delete_object":
                    with robot.lock:
                        robot.targets = [t for t in robot.targets if t["id"] != int(body.get("id", -1))]
                elif p in ("/cmd", "/set_avoid", "/lock_map", "/reset_slam", "/clear_boxes", "/clear_objects",
                           "/initialpose"):
                    pass
                else:
                    return self._json(404, {"ok": False})
                return self._json(200, ok)
            if service == "vla":
                if p == "/api/episode/start":
                    good, msg = robot.start_episode(body)
                    return self._json(200 if good else 409, {"ok": good, "message": msg})
                if p == "/api/episode/cancel":
                    with robot.lock:
                        if robot.episode["state"] in ("running", "moving_carry"):
                            robot.episode["state"] = "canceling"
                    return self._json(200, {"ok": True, "message": "Cancel requested"})
                if p == "/api/gripper":
                    with robot.lock:
                        robot.gripper = float(body.get("value", 0.95))
                    return self._json(200, {"ok": True, "message": "ok"})
                if p == "/api/carry":
                    time.sleep(robot._dt(0.4))
                    with robot.lock:
                        if body.get("open_gripper", True):
                            robot.gripper = 0.95
                    return self._json(200, {"ok": True, "message": "Carry pose reached"})
                if p in ("/api/model", "/api/models/refresh", "/api/trial/mark"):
                    return self._json(200, {"ok": True, "message": "ok"})
                return self._json(404, {"ok": False})
            if service == "agent":
                if p == "/api/release":
                    robot.start_release()
                    return self._json(200, {"ok": True, "message": "Release started"})
                if p == "/api/stop":
                    with robot.lock:
                        if robot.release["state"] == "running":
                            robot.release = {"state": "stopped", "message": "Stopped"}
                    return self._json(200, ok)
                if p == "/api/nudge":
                    return self._json(200, {"ok": True, "message": "Nudged"})
                return self._json(404, {"ok": False})
            self._json(404, {"ok": False})

    return Handler


def serve(speed: float = 1.0, host: str = "127.0.0.1", ports: tuple[int, int, int] = (0, 0, 0)):
    """Start the three fake pages. Returns (robot, {service: base_url}, [servers])."""
    robot = FakeRobot(speed)
    urls, servers = {}, []
    for service, port in zip(("nav", "vla", "agent"), ports):
        srv = ThreadingHTTPServer((host, port), make_handler(robot, service))
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True, name=f"fake-{service}").start()
        urls[service] = f"http://{host}:{srv.server_address[1]}"
        servers.append(srv)
    return robot, urls, servers
