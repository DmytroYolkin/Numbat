"""Explicit ROS telemetry recording and guarded trajectory replay submission."""
import argparse
import math
from pathlib import Path
import time

from .core import GuardError, Point, finite, load_motion, save_motion


class Recorder:
    def __init__(self):
        self.started = None
        self.points = []

    def append(self, stamp_s, positions, gripper):
        if not finite([stamp_s, *positions, gripper]) or len(positions) != 6 or not 0 <= gripper <= 1:
            raise GuardError("Invalid recording sample")
        if self.started is None:
            self.started = stamp_s
        elapsed = stamp_s - self.started
        if elapsed < 0 or (self.points and elapsed <= self.points[-1].time_s):
            raise GuardError("Recording stamps must increase")
        self.points.append(Point(elapsed, tuple(positions), gripper))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    record = sub.add_parser("record")
    record.add_argument("output", type=Path)
    record.add_argument("--duration", type=float, default=5.0)
    replay = sub.add_parser("replay")
    replay.add_argument("recording", type=Path)
    args, ros_args = parser.parse_known_args(argv)
    import rclpy
    from rclpy.duration import Duration
    from sensor_msgs.msg import JointState
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
    names = [f"joint{i + 1}" for i in range(6)]
    rclpy.init(args=ros_args)
    node = rclpy.create_node("arm_record_replay")
    try:
        if args.command == "record":
            if not finite([args.duration]) or args.duration <= 0 or args.output.exists():
                raise GuardError("Use a positive duration and a new recording path")
            recorder = Recorder()
            def sample(message):
                if list(message.name) != names + ["gripper"] or len(message.position) != 7:
                    raise GuardError("Joint state names/order do not match driver")
                recorder.append(message.header.stamp.sec + message.header.stamp.nanosec / 1e9,
                                message.position[:6], message.position[6])
            subscription = node.create_subscription(JointState, "joint_states", sample, 10)
            end = time.monotonic() + args.duration
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
            if not recorder.points:
                raise GuardError("No valid arm state samples received")
            save_motion(args.output, recorder.points, names)
            print(f"Recorded {len(recorder.points)} telemetry samples")
        else:
            points = load_motion(args.recording, names)
            publisher = node.create_publisher(JointTrajectory, "arm/joint_targets", 10)
            end = time.monotonic() + 5
            while publisher.get_subscription_count() == 0 and time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.05)
            if publisher.get_subscription_count() == 0:
                raise GuardError("No arm driver subscriber discovered")
            message = JointTrajectory(joint_names=names + ["gripper"])
            for point in points:
                if not finite([point.time_s]) or point.time_s < 0:
                    raise GuardError("Invalid recording time")
                target = JointTrajectoryPoint(positions=list(point.positions_rad) + [point.gripper])
                total_ns = round(point.time_s * 1e9)
                target.time_from_start.sec, target.time_from_start.nanosec = divmod(total_ns, 1_000_000_000)
                message.points.append(target)
            publisher.publish(message)
            publisher.wait_for_all_acked(timeout=Duration(seconds=2))
            print("Replay request submitted; inspect driver result logs for acceptance/completion")
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0
