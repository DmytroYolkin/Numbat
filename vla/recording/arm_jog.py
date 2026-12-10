#!/usr/bin/env python3
"""Arm jog teleop for VLA episodes — approach B (#207, DEC-018 fallback).

A web page (buttons, keyboard, gamepad) moves the gripper in small Cartesian steps; every step goes
through the same chain as the scripted expert (#140): FK of the measured joints -> step (<= 10 mm, <= 5 deg)
-> top-down IK seeded with the current joints -> #139 keep-out check -> `arm/joint_targets` (guarded
arm_driver) + `recording/action_label` (the recorder's action). Start / Stop / Discard episode on the same page.

  # robot: recording_arm (action_source:=label), cameras and interlock/base_stopped already up
  python3 vla/recording/arm_jog.py --session-id fri-jog-01 --split train
  # home: starts the mock graph (recorder + cameras + interlock) itself
  python3 vla/recording/arm_jog.py --mock --session-id mock-jog --raw-root /tmp/vla-jog

Open http://<robot-ip>:8890. Safety: motion only while a jog button / key / gamepad deadman is held (0.3 s
deadman); E-STOP (page or /teleop/estop from the base web remote) stops sending targets until reset.
Jog is top-down only (gripper pointing down): press "Ready" first (carry -> staging, the expert's path).
"""
from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO_ROOT = _HERE.parents[1]
for _p in (_HERE, _REPO_ROOT / "config", _REPO_ROOT / "ros2_ws" / "src" / "numbat_kinematics"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from numbat_kinematics.ik import Unreachable, wrap_pi  # noqa: E402
from pick_expert import CollisionRisk, ScriptedPickExpert  # noqa: E402

AXES = ("x", "y", "z", "yaw")
DEADMAN_S = 0.3
RATE_HZ = 10.0
# Jog speeds; each tick moves speed x (time since the last tick), capped at the expert's step limits. The tick
# rate is set by arm_driver confirming each target (#206/#207 mock: ~4 Hz driver alone, 1-2 Hz with the
# recorder), so a fixed step per tick would make the arm crawl.
SPEED_MPS = {"fine": 0.01, "normal": 0.03, "coarse": 0.05}
SPEED_YAW_RADPS = {"fine": math.radians(5.0), "normal": math.radians(15.0), "coarse": math.radians(30.0)}
MAX_STEP_M, MAX_STEP_YAW_RAD, MAX_DT_S = 0.010, math.radians(5.0), 0.5
GRIPPER_OPEN, GRIPPER_CLOSED = 1.0, 0.0


class Jogger:
    """One jog tick: measured joints + axes in base_footprint -> next joint target (or raises)."""

    def __init__(self, expert: ScriptedPickExpert) -> None:
        self.expert = expert
        self.bf_from_arm = expert.kin.arm_base_in_base_footprint()[:3, :3]

    def next_target(self, cur_joints: Sequence[float], axes: dict[str, float], speed: str = "normal",
                    dt_s: float = 1.0 / RATE_HZ) -> tuple[float, ...]:
        """``axes`` values in [-1, 1]: x forward, y left (base_footprint), z up, yaw counter-clockwise."""
        dt = max(0.0, min(dt_s, MAX_DT_S))
        step_m = min(SPEED_MPS[speed] * dt, MAX_STEP_M)
        step_yaw = min(SPEED_YAW_RADPS[speed] * dt, MAX_STEP_YAW_RAD)
        a = {k: max(-1.0, min(1.0, float(axes.get(k, 0.0)))) for k in AXES}
        pos, yaw = self.expert._fk_pose(cur_joints)
        d_bf = np.array([a["x"], a["y"], a["z"]]) * step_m
        target = pos + self.bf_from_arm.T @ d_bf
        sol = self.expert.ik.solve(float(target[0]), float(target[1]), float(target[2]),
                                   wrap_pi(yaw + a["yaw"] * step_yaw), seed_rad=cur_joints)
        self.expert._guard(cur_joints, sol.joints_rad)      # CollisionRisk: nothing is sent
        return tuple(float(q) for q in sol.joints_rad)

    def tcp_bf(self, joints: Sequence[float]) -> tuple[float, float, float, float]:
        m = self.expert.kin.tcp_in_base_footprint(joints)
        yaw = math.degrees(math.atan2(float(m[1, 0]), float(m[0, 0])))
        return round(float(m[0, 3]), 4), round(float(m[1, 3]), 4), round(float(m[2, 3]), 4), round(yaw, 1)


class JogState:
    """Shared between HTTP threads and the ROS worker; only plain values cross the lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.axes = {k: 0.0 for k in AXES}
        self.speed = "normal"
        self.gripper = GRIPPER_OPEN
        self.stamp = 0.0
        self.estop = False
        self.actions: list[tuple[str, dict]] = []
        self.status: dict[str, Any] = {"msg": "starting", "recording": False, "episodes": 0}

    def command(self, axes: dict, speed: str | None, gripper: float | None) -> None:
        with self.lock:
            self.axes = {k: float(axes.get(k, 0.0)) for k in AXES}
            if speed in SPEED_MPS:
                self.speed = speed
            if gripper is not None:
                self.gripper = max(0.0, min(1.0, float(gripper)))
            self.stamp = time.monotonic()

    def snapshot(self) -> tuple[dict, str, float, bool, bool, list]:
        with self.lock:
            live = time.monotonic() - self.stamp <= DEADMAN_S
            acts, self.actions = self.actions, []
            return dict(self.axes), self.speed, self.gripper, live, self.estop, acts


def episode_metadata(form: dict, session_id: str, split: str, catalog: dict) -> dict:
    cls = form.get("class_id", "")
    if cls not in catalog:
        raise ValueError(f"unknown class {cls!r} (config/objects.yaml)")
    info = catalog[cls]
    specimen = str(form.get("specimen_id", "")).strip() or f"{cls}_01"
    return {
        "instruction": info["pick_instruction"], "class_id": cls, "box_id": f"box {info['box']}",
        "specimen_id": specimen, "position_cell": str(form.get("position_cell", "")).strip() or "jog",
        "session_id": session_id, "distractor": bool(form.get("distractor", False)),
        "episode_id": uuid.uuid4().hex, "split": split, "task_type": "pick",
        "collection_method": "teleop_jog",     # approach B; the recorder action is the jog's clean IK target
    }


class JogWorker(threading.Thread):
    """Owns ROS (transport + expert). Applies one jog tick per 1 / RATE_HZ while the deadman is live."""

    def __init__(self, state: JogState, expert: ScriptedPickExpert, transport: Any, meta_fn) -> None:
        super().__init__(daemon=True)
        self.state, self.expert, self.transport, self.meta_fn = state, expert, transport, meta_fn
        self.jogger = Jogger(expert)
        self.running = True
        self.ticks = self.rejected = 0
        self.last_grip = None
        self.last_tick = None

    def _status(self, **kw) -> None:
        with self.state.lock:
            self.state.status.update(kw)

    def _action(self, name: str, form: dict) -> None:
        t = self.transport
        grip = self.state.gripper
        if name == "estop":
            with self.state.lock:
                self.state.estop = True
            self._status(msg="E-STOP: no targets are sent; Reset to continue")
        elif name == "reset":
            with self.state.lock:
                self.state.estop = False
            self._status(msg="reset")
        elif name in ("ready", "carry"):
            if self.state.estop:
                return self._status(msg="E-STOP active")
            (self.expert.move_to_staging if name == "ready" else self.expert.park)(grip)
            self._status(msg="at staging (gripper down): jog" if name == "ready" else "in carry pose")
        elif name == "start":
            meta = self.meta_fn(form)
            joints, g = t.read_joints()
            t.publish_action_label(joints, g)          # hold label: the recorder's first frames need one
            t.start_recording(meta)
            self._status(recording=True, msg=f"recording {meta['class_id']}", episode_start=time.monotonic())
        elif name == "stop":
            res = t.stop_recording()
            with self.state.lock:
                self.state.status["episodes"] += 1
            self._status(recording=False, msg=f"saved: {res.get('message', '')[:160]}")
        elif name == "discard":
            t.discard_recording()
            self._status(recording=False, msg="discarded")

    def run(self) -> None:
        while self.running:
            self.tick()

    def tick(self) -> str:
        """One 10 Hz cycle; returns what happened (for tests): idle | moved | limit."""
        dt = 1.0 / RATE_HZ
        axes, speed, grip, live, estop, actions = self.state.snapshot()
        for name, form in actions:
            try:
                self._action(name, form)
            except Exception as error:     # report on the page, keep the worker alive
                self._status(msg=f"{name} failed: {error}")
        jog = any(abs(v) > 1e-3 for v in axes.values())
        if not (live and not self.state.estop and (jog or grip != self.last_grip)):
            self.last_tick = None
            self.transport.sleep_tick(dt)
            return "idle"
        now = time.monotonic()
        step_dt = dt if self.last_tick is None else now - self.last_tick
        self.last_tick = now
        cur, _ = self.transport.read_joints()
        try:
            target = self.jogger.next_target(cur, axes, speed, step_dt) if jog else tuple(cur)
        except (Unreachable, CollisionRisk) as error:
            self.rejected += 1
            self._status(msg=f"limit: {str(error)[:140]}")
            self.transport.sleep_tick(dt)
            return "limit"
        self.transport.publish_action_label(target, grip)
        self.transport.send_joint_target(target, grip)
        self.last_grip = grip
        self.ticks += 1
        self._status(tcp_bf=self.jogger.tcp_bf(target), gripper=grip, ticks=self.ticks)
        self.transport.sleep_tick(dt)
        return "moved"


PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1">
<title>Numbat arm jog</title><style>
body{font-family:sans-serif;margin:12px;max-width:760px}button{font-size:20px;padding:14px;margin:4px;min-width:84px;
touch-action:none}#estop{background:#c00;color:#fff;font-weight:bold;width:100%}.rec{background:#2a7}
#st{background:#eee;padding:8px;white-space:pre-wrap;font-family:monospace}fieldset{margin:8px 0}
</style></head><body><h2>Arm jog (#207)</h2>
<button id=estop onclick="act('estop')">E-STOP</button>
<fieldset><legend>Hold to move (deadman). Keys: W/S x, A/D y, R/F z, Q/E yaw, O/C gripper</legend>
<div><button data-a=x data-d=1>X+ fwd</button><button data-a=x data-d=-1>X- back</button>
<button data-a=y data-d=1>Y+ left</button><button data-a=y data-d=-1>Y- right</button></div>
<div><button data-a=z data-d=1>Z+ up</button><button data-a=z data-d=-1>Z- down</button>
<button data-a=yaw data-d=1>Yaw+</button><button data-a=yaw data-d=-1>Yaw-</button></div>
<div><button onclick="grip=1">Open</button><button onclick="grip=0">Close</button>
speed <select id=speed><option>fine</option><option selected>normal</option><option>coarse</option></select></div>
</fieldset>
<fieldset><legend>Arm</legend><button onclick="act('ready')">Ready (staging)</button>
<button onclick="act('carry')">Carry pose</button><button onclick="act('reset')">Reset E-STOP</button></fieldset>
<fieldset><legend>Episode</legend>class <select id=cls>CLASSES</select>
specimen <input id=spec size=12 placeholder="eraser_01"> cell <input id=cell size=6><br>
<button class=rec onclick="act('start')">Start</button><button onclick="act('stop')">Stop + save</button>
<button onclick="act('discard')">Discard</button></fieldset>
<div id=st>...</div>
<script>
let held={}, grip=1, keys={w:['x',1],s:['x',-1],a:['y',1],d:['y',-1],r:['z',1],f:['z',-1],q:['yaw',1],e:['yaw',-1]};
document.querySelectorAll('button[data-a]').forEach(b=>{const on=e=>{e.preventDefault();held[b.dataset.a]=+b.dataset.d},
 off=()=>{delete held[b.dataset.a]};b.onpointerdown=on;b.onpointerup=off;b.onpointerleave=off;b.onpointercancel=off});
onkeydown=e=>{const k=keys[e.key.toLowerCase()];if(k)held[k[0]]=k[1];if(e.key=='o')grip=1;if(e.key=='c')grip=0;
 if(e.key==' ')act('estop')};
onkeyup=e=>{const k=keys[e.key.toLowerCase()];if(k)delete held[k[0]]};
onblur=()=>{held={}};
function pad(){const g=[...(navigator.getGamepads?navigator.getGamepads():[])].find(p=>p);if(!g)return null;
 const dz=v=>Math.abs(v)<0.15?0:v;if(!(g.buttons[4]&&g.buttons[4].pressed))return {};   // LB = deadman
 if(g.buttons[0]&&g.buttons[0].pressed)grip=0;if(g.buttons[1]&&g.buttons[1].pressed)grip=1;
 return {x:-dz(g.axes[1]),y:-dz(g.axes[0]),z:-dz(g.axes[3]),yaw:-dz(g.axes[2])}}
function act(a){fetch('/action',{method:'POST',body:JSON.stringify({action:a,class_id:cls.value,
 specimen_id:spec.value,position_cell:cell.value})})}
setInterval(()=>{const p=pad();const ax=Object.assign({},held,p||{});
 if(Object.keys(ax).length||p!==null)fetch('/jog',{method:'POST',body:JSON.stringify({axes:ax,speed:speed.value,
 gripper:grip})})},100);
setInterval(()=>fetch('/status').then(r=>r.json()).then(s=>st.textContent=JSON.stringify(s,null,1)),500);
</script></body></html>"""


def make_handler(state: JogState, classes: Sequence[str]):
    page = PAGE.replace("CLASSES", "".join(f"<option>{c}</option>" for c in classes)).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self._send(200, page, "text/html")
            if self.path == "/status":
                with state.lock:
                    s = {**state.status, "estop": state.estop, "speed": state.speed}
                return self._send(200, json.dumps(s, default=str).encode())
            self._send(404, b"{}")

        def do_POST(self):
            try:
                n = min(int(self.headers.get("Content-Length", 0)), 4096)
                body = json.loads(self.rfile.read(n) or b"{}")
            except (ValueError, json.JSONDecodeError):
                return self._send(400, b'{"error":"bad json"}')
            if self.path == "/jog":
                state.command(body.get("axes") or {}, body.get("speed"), body.get("gripper"))
            elif self.path == "/action" and body.get("action") in ("estop", "reset", "ready", "carry", "start",
                                                                    "stop", "discard"):
                if body["action"] == "estop":          # never queued behind a slow action
                    with state.lock:
                        state.estop = True
                with state.lock:
                    state.actions.append((body["action"], body))
            else:
                return self._send(404, b"{}")
            self._send(200, b'{"ok":true}')

    return Handler


def main(argv=None) -> int:
    from run_session import CLASSES, MOCK_GRASP_OVERRIDES, go_to_carry_pose, start_mock_graph, stop_graph
    from session_runner import load_objects_catalog
    from pick_expert import RosArmTransport

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--split", default="train", choices=("train", "val"))
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--raw-root", type=Path, default=Path("/tmp/vla-jog"), help="mock only: recorder root")
    ap.add_argument("--config-dir", type=Path, default=None)
    ap.add_argument("--port", type=int, default=8890)
    ap.add_argument("--mock", action="store_true", help="start the mock graph (recorder, cameras, interlock)")
    a = ap.parse_args(argv)

    catalog = load_objects_catalog(a.config_dir / "objects.yaml" if a.config_dir else None)
    classes = [c for c in a.classes.split(",") if c]
    procs = start_mock_graph(a.raw_root.resolve(), a.raw_root.resolve().parent / f"{a.raw_root.name}-logs") \
        if a.mock else []
    worker = transport = None
    try:
        transport = RosArmTransport()

        def _stop(*_a):                          # rclpy's own SIGTERM handler would only shut the context down
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, _stop)
        signal.signal(signal.SIGINT, _stop)
        t_wait = time.monotonic() + 15.0
        while True:
            try:
                transport.read_joints()
                break
            except TimeoutError:
                if time.monotonic() > t_wait:
                    raise TimeoutError("no joint_states in 15 s (is recording_arm running?)") from None
        if a.mock or input("Arm moves to the carry pose. Area clear? [y/N] ").strip().lower() == "y":
            go_to_carry_pose(transport)
        else:
            print("aborted before the first motion")
            return 1
        expert = ScriptedPickExpert.from_config(transport, config_dir=a.config_dir,
                                                grasp_overrides=MOCK_GRASP_OVERRIDES if a.mock else None)
        state = JogState()
        from std_msgs.msg import Bool
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

        def on_base_estop(msg) -> None:          # the base web remote's E-STOP also stops the arm
            if msg.data:
                with state.lock:
                    state.estop = True
                    state.status["msg"] = "E-STOP from the base web remote"
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        transport._node.create_subscription(Bool, "/teleop/estop", on_base_estop, latched)
        worker = JogWorker(state, expert, transport,
                           lambda form: episode_metadata(form, a.session_id, a.split, catalog))
        state.status["msg"] = "in carry pose: press Ready"
        worker.start()
        srv = ThreadingHTTPServer(("0.0.0.0", a.port), make_handler(state, classes))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"arm jog on :{a.port} (session {a.session_id}, {a.split}); Ctrl-C to stop", flush=True)
        while worker.is_alive():
            worker.join(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        if worker is not None:
            worker.running = False
            worker.join(6.0)                     # a target can wait up to 3 x 1.5 s for the arm
        if transport is not None:                # leaving the node to interpreter teardown aborted the process
            import rclpy  # noqa: PLC0415
            transport._node.destroy_node()
            rclpy.try_shutdown()
        stop_graph(procs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
