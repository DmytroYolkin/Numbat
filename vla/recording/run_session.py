#!/usr/bin/env python3
"""One command for a scripted VLA recording session (#206, DEC-018): schedule → pick expert → recorder.

Needs, in the same ROS graph: `recording_arm` (numbat_recording; the only serial owner of the arm,
`action_source:=label`), the base and wrist cameras, and `interlock/base_stopped` = true.

  # robot (operator prompts in the terminal; schedule + session log next to the raw episodes)
  python3 vla/recording/run_session.py --session-id fri-pick-01 --split train --per-class 14 \
      --raw-root /data/demos-raw
  # home: the whole chain on numbat_mock (starts recorder, cameras and interlock itself, no prompts)
  python3 vla/recording/run_session.py --mock --session-id mock-pick --per-class 1 --raw-root /tmp/raw
  # place (#141): robot docked at box 1, box pose measured in robot.yaml arm.place; one box per session
  python3 vla/recording/run_session.py --task place --box 1 --session-id place-b1-01 --split train --per-class 25 \
      --raw-root /data/demos-raw

Then, offline in the VLA training environment: `export.py --source <raw-root> --output <new dataset>`.
--mock fills the TBD gripper values with pick_expert.MOCK_GRASP_OVERRIDES; never use it on the robot.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pick_expert import (  # noqa: E402
    MOCK_GRASP_OVERRIDES, RosArmTransport, ScriptedPickExpert, base_footprint_to_arm_xy, schedule_zone_from_polygon,
)
from place_expert import MOCK_PLACE_OVERRIDES, ScriptedPlaceExpert  # noqa: E402
from session_runner import (  # noqa: E402
    CliPrompter, SessionConfig, SessionRunner, generate_schedule, load_config, load_objects_catalog, save_schedule,
)

CLASSES = ("screwdriver", "eraser", "glue_stick")   # session_runner default; small blocks follow #140/G2


class AutoPrompter:
    """Mock / unattended: no operator; a failed episode is skipped."""

    def __init__(self, log=print):
        self.log = log

    def on_start_session(self, config, total):
        self.log(f"[SESSION {config.session_id}] {config.task_type} x {total}")

    def on_specimen_swap(self, prev, nxt):
        self.log(f"  swap {prev or 'none'} -> {nxt}")

    def on_base_offset(self, block, offset):
        self.log(f"  block {block}: base offset {offset}")

    def on_prepare_episode(self, ep):
        self.log(f"[{ep.episode_index}] {ep.class_id} r={ep.r_mm:.0f} mm θ={ep.theta_deg:.0f}° yaw={ep.obj_yaw_deg:.0f}°")
        return True

    def on_failure(self, ep, reason):
        self.log(f"  ! episode {ep.episode_index} failed: {reason} -> skip")
        return "skip"


def start_mock_graph(raw_root: Path, log_dir: Path) -> list[subprocess.Popen]:
    """recording_arm (mock serial backend, labels as actions), two synthetic cameras, interlock = true."""
    cmds = {
        "recording_arm": ["ros2", "run", "numbat_recording", "recording_arm", "--ros-args",
                          "-p", f"recording_root:={raw_root}", "-p", "action_source:=label"],
        # 30 Hz like the robot's cameras: at 10 Hz two free-running streams are up to 50 ms apart (receive_skew)
        "base_camera": ["ros2", "run", "numbat_mock", "camera_replay", "--ros-args", "-r", "__node:=base_camera",
                        "-p", "rate_hz:=30.0"],
        "wrist_camera": ["ros2", "run", "numbat_mock", "camera_replay", "--ros-args", "-r", "__node:=wrist_camera",
                         "-p", "rate_hz:=30.0",
                         "-p", "color_topic:=wrist_camera/image_raw", "-p", "info_topic:=wrist_camera/camera_info",
                         "-p", "publish_depth:=false", "-p", "frame_id:=wrist_camera_optical_frame"],
        "interlock": ["ros2", "topic", "pub", "--qos-durability", "transient_local", "--qos-reliability", "reliable",
                      "-r", "2", "interlock/base_stopped", "std_msgs/msg/Bool", "{data: true}"],
    }
    log_dir.mkdir(parents=True, exist_ok=True)
    config_path = str(HERE.parents[1] / "config")        # arm_driver imports numbat_config
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (config_path, os.environ.get("PYTHONPATH")) if p)}
    procs = []
    for name, cmd in cmds.items():
        out = (log_dir / f"{name}.log").open("w", encoding="utf-8")
        procs.append(subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True, env=env))
    time.sleep(5.0)
    dead = [n for n, p in zip(cmds, procs) if p.poll() is not None]
    if dead:
        stop_graph(procs)
        raise RuntimeError(f"mock graph: {dead} exited; see {log_dir}")
    return procs


def stop_graph(procs: list[subprocess.Popen]) -> None:
    for p in procs:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
    for p in procs:
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)


def go_to_carry_pose(transport, timeout_s: float = 30.0) -> None:
    """arm_driver's guarded `arm/carry_pose` (the expert's start state: carry → staging → zone)."""
    from std_srvs.srv import Trigger
    node, rclpy = transport._node, transport._rclpy
    cli = node.create_client(Trigger, "arm/carry_pose")
    if not cli.wait_for_service(timeout_sec=10.0):
        raise RuntimeError("arm/carry_pose service not available")
    for attempt in range(3):   # arm_driver refuses a late first point under start-up load ("late burst", #206)
        fut = cli.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, fut, timeout_sec=timeout_s)
        res = fut.result()
        if res is not None and res.success:
            return
        if res is None or "late burst" not in res.message:
            break
        time.sleep(1.0)
    raise RuntimeError(f"arm/carry_pose failed: {res.message if res else 'timeout'}")


def place_classes(box: int, config_dir=None) -> tuple[str, ...]:
    """Classes that go into ``box`` (objects.yaml); a place session runs at one docked box."""
    catalog = load_objects_catalog(Path(config_dir) / "objects.yaml" if config_dir else None)
    classes = tuple(name for name, obj in catalog.items() if int(obj["box"]) == int(box))
    if not classes:
        raise SystemExit(f"no object class goes into box {box} (config/objects.yaml)")
    return classes


def as_place_schedule(schedule):
    """Place episodes: no distractors, recovery or look error (the release point comes from the place expert)."""
    return [dataclasses.replace(ep, distractor=False, distractor_class="", distractor_zone="", recovery=False,
                                noise=False, look_pose_error_deg=0.0) for ep in schedule]


def parse_points(text: str) -> list[tuple[float, float]]:
    """``"x,y;x,y"`` (base_footprint, m) -> points."""
    pts = []
    for part in (p for p in text.split(";") if p.strip()):
        x, y = (float(v) for v in part.split(","))
        pts.append((x, y))
    return pts


def schedule_at_points(schedule, points, mount):
    """Test run: the first episodes go to the given floor points (base_footprint), clean (no distractor / recovery /
    noise / look error), so each point is one put-down + pick."""
    out = list(schedule)
    for i, (bx, by) in enumerate(points[:len(out)]):
        ax, ay = base_footprint_to_arm_xy(bx, by, mount)
        out[i] = dataclasses.replace(
            out[i], r_mm=round(math.hypot(ax, ay) * 1000.0, 2), theta_deg=round(math.degrees(math.atan2(ay, ax)), 2),
            position_cell=f"at_{bx * 1000:.0f}_{by * 1000:+.0f}mm", distractor=False, distractor_class="",
            distractor_zone="", recovery=False, noise=False, look_pose_error_deg=0.0)
    return out


def committed_episodes(raw_root: Path) -> list[dict]:
    out = []
    for ep in sorted(raw_root.glob("episode-*/episode.json")):
        meta = json.loads(ep.read_text(encoding="utf-8"))
        out.append({"dir": ep.parent.name, "frames": meta.get("frames_recorded"), "dropped": meta.get("dropped_frames"),
                    "drop_reasons": meta.get("drop_reasons"), "exportable": meta.get("exportable"),
                    "class": (meta.get("metadata") or {}).get("class_id"), "duration_s": round(meta["duration_s"], 1)})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Scripted VLA recording session (#206)")
    ap.add_argument("--session-id", required=True)
    ap.add_argument("--split", default="train", choices=("train", "val"), help="test specimens are never recorded")
    ap.add_argument("--task", default="pick", choices=("pick", "place"))
    ap.add_argument("--box", type=int, default=0, help="place: the box the robot is docked at (1-4)")
    ap.add_argument("--per-class", type=int, required=True, help="episodes per class")
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--raw-root", type=Path, required=True, help="recording_arm recording_root (absolute)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--light", default="overhead")
    ap.add_argument("--config-dir", type=Path, default=None)
    ap.add_argument("--mock", action="store_true", help="start the mock graph and use mock gripper values")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N scheduled episodes (test run)")
    ap.add_argument("--zone", default="arc", choices=("arc", "left"),
                    help="arc: both pieces of robot.yaml arm.pick_zone_arc_m; left: the #139-verified pick_zone_polygon_m")
    ap.add_argument("--at", default="", help='test run: "x,y;x,y" floor points (base_footprint, m) for the first episodes')
    a = ap.parse_args(argv)

    raw_root = a.raw_root.resolve()
    raw_root.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config_dir)
    at_points = parse_points(a.at) if a.at else []
    classes = tuple(c for c in a.classes.split(",") if c)
    if a.task == "place":
        if not a.box:
            ap.error("--task place needs --box N (the box the robot is docked at)")
        classes = place_classes(a.box, a.config_dir)
    procs = start_mock_graph(raw_root, raw_root.parent / f"{raw_root.name}-logs") if a.mock else []
    try:
        transport = RosArmTransport()
        t_wait = time.monotonic() + 15.0                   # DDS discovery: read_joints() itself waits only 2 s
        while True:
            try:
                transport.read_joints()
                break
            except TimeoutError:
                if time.monotonic() > t_wait:
                    raise TimeoutError("no joint_states from recording_arm in 15 s") from None
        question = "Arm moves to the carry pose. Area clear? [y/N] " if a.task == "pick" else \
            f"Robot docked at box {a.box} and its pose measured (robot.yaml arm.place)? Arm moves to the carry pose. [y/N] "
        if a.mock or input(question).strip().lower() == "y":
            go_to_carry_pose(transport)
        else:
            print("aborted before the first motion")
            return 1
        prompter = AutoPrompter() if a.mock else CliPrompter()
        if a.task == "place":
            expert = ScriptedPlaceExpert.from_config(
                transport, config_dir=a.config_dir, grasp_overrides=MOCK_GRASP_OVERRIDES if a.mock else None,
                place_overrides=MOCK_PLACE_OVERRIDES if a.mock else None, seed=a.seed,
                handover=None if a.mock else prompter.on_handover)
        else:
            expert = ScriptedPickExpert.from_config(transport, config_dir=a.config_dir,
                                                    grasp_overrides=MOCK_GRASP_OVERRIDES if a.mock else None,
                                                    arc=a.zone == "arc")
        outside = [p for p in at_points if expert.zone_of(*p) is None]
        if outside:
            raise SystemExit(f"--at points outside the pick zone ({a.zone}): {outside}")
        zone, contains = schedule_zone_from_polygon([z[0] for z in expert.zones], expert.kin.mount)
        sess = SessionConfig(session_id=a.session_id, task_type=a.task, split=a.split, seed=a.seed, light=a.light,
                             calibration_version="mock-cal-v1" if a.mock else "robot")
        schedule = generate_schedule(sess, episodes_per_class=a.per_class, classes=classes, zone=zone,
                                     contains=contains)
        if a.task == "place":
            schedule = as_place_schedule(schedule)
        if at_points:
            schedule = schedule_at_points(schedule, at_points, expert.kin.mount)
        if a.limit:
            schedule = schedule[:a.limit]
        save_schedule(sess, schedule, raw_root / f"{a.session_id}-schedule.json")
        t0 = time.monotonic()
        summary = SessionRunner(sess, expert, prompter).run(schedule,
                                                            log_path=raw_root / f"{a.session_id}-session.json")
        expert.park()
        eps = committed_episodes(raw_root)
        ok = sum(1 for e in summary["episodes"] if e["success"])
        print(json.dumps({"session": a.session_id, "scheduled": len(schedule), "succeeded": ok,
                          "aborted": summary["aborted"], "committed_on_disk": len(eps),
                          "motion_retries": transport.motion_retries, "motion_timeouts": transport.motion_timeouts,
                          "minutes": round((time.monotonic() - t0) / 60, 2), "episodes": eps}, indent=1))
        return 0 if ok == len(schedule) and not summary["aborted"] else 1
    finally:
        if procs:
            stop_graph(procs)


if __name__ == "__main__":
    sys.exit(main())
