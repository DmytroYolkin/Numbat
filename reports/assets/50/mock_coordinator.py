"""#50 demo: coordinator stand-in for the control page (not the real coordinator, #67).

Commands on /task_command → acknowledgement + state on /task_status (LATCHED, 2 Hz and on change),
TaskReport on /task_report at task end. It follows the command rules of context/01 §3.2:
- collect/sort while idle or paused → accepted; collect/sort while running → busy;
- a repeated command_id → duplicate;
- pause while running → "pausing" (paused=false) for --pause-delay-s, then "paused" (paused=true).
  This is the delayed confirmation used to check CTL-04;
- continue while paused → running; stop while running/paused → "stopping" (phase 6) for 3 s → idle + report.
While running, the phases cycle search → approach → pick → place every --phase-s, and each place puts one
object in its box.

    python3 mock_coordinator.py [--pause-delay-s 2.5] [--phase-s 2.0]
"""
from __future__ import annotations

import argparse
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

from numbat_interfaces.msg import TaskCommand, TaskReport, TaskStatus

LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)
RELIABLE = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE,
                      history=HistoryPolicy.KEEP_LAST, depth=10)
BOX = {"screwdriver": 0, "eraser": 1, "glue_stick": 2, "small_block": 3}


class MockCoordinator(Node):
    def __init__(self, pause_delay_s: float, phase_s: float):
        super().__init__("mock_coordinator")
        self.pause_delay_s, self.phase_s = pause_delay_s, phase_s
        self.pub = self.create_publisher(TaskStatus, "task_status", LATCHED)
        self.report_pub = self.create_publisher(TaskReport, "task_report", LATCHED)
        self.create_subscription(TaskCommand, "task_command", self.on_command, RELIABLE)
        self.seen: set[str] = set()
        self.st = TaskStatus(state="idle", objects_per_box=[0, 0, 0, 0], battery_voltage=12.1,
                             battery_percentage=88.0)
        self.until = 0.0          # end of the current timed step (pausing, stopping, phase)
        self.started = 0.0
        self.task_n = 0
        self.create_timer(0.5, self.tick)

    def reply(self, cmd: TaskCommand, reply: str, message: str) -> None:
        self.st.last_command_id, self.st.last_command_reply, self.st.last_command_message = cmd.command_id, reply, message
        self.publish()

    def on_command(self, cmd: TaskCommand) -> None:
        now = time.monotonic()
        if cmd.command_id in self.seen:
            return self.reply(cmd, "duplicate", "command already received")
        self.seen.add(cmd.command_id)
        s = self.st.state
        if cmd.action in ("collect", "sort"):
            if s not in ("idle", "paused"):
                return self.reply(cmd, "busy", f"busy: a task is {s}; pause or stop it first")
            self.task_n += 1
            self.st.task_id = f"task-{self.task_n}"
            self.st.action, self.st.object_class = cmd.action, cmd.object_class
            self.st.state, self.st.paused, self.st.phase = "running", False, 2
            self.st.objects_per_box, self.st.objects_found, self.st.retries = [0, 0, 0, 0], 0, 0
            self.st.last_error = ""
            self.started, self.until = now, now + self.phase_s
            what = cmd.object_class.replace("_", " ") if cmd.action == "collect" else "everything"
            return self.reply(cmd, "accepted", f"{cmd.action} {what}: started {self.st.task_id}")
        if cmd.task_id and cmd.task_id != self.st.task_id:
            return self.reply(cmd, "rejected", f"task {cmd.task_id} is not the current task")
        if cmd.action == "pause":
            if s != "running":
                return self.reply(cmd, "rejected", f"nothing to pause (state {s})")
            self.st.state, self.until = "pausing", now + self.pause_delay_s
            return self.reply(cmd, "accepted", "pausing: stopping the base")
        if cmd.action == "continue":
            if s != "paused":
                return self.reply(cmd, "rejected", f"not paused (state {s})")
            self.st.state, self.st.paused, self.until = "running", False, now + self.phase_s
            return self.reply(cmd, "accepted", "continuing the same phase")
        if cmd.action == "stop":
            if s not in ("running", "pausing", "paused"):
                return self.reply(cmd, "rejected", f"nothing to stop (state {s})")
            self.st.state, self.st.paused, self.st.phase, self.until = "stopping", False, 6, now + 3.0
            return self.reply(cmd, "accepted", "stopping: carry pose, returning home")
        return self.reply(cmd, "rejected", f"unknown action {cmd.action!r}")

    def tick(self) -> None:
        now = time.monotonic()
        s = self.st.state
        if s == "pausing" and now >= self.until:
            self.st.state, self.st.paused = "paused", True     # robot confirms: base stopped (CTL-04)
        elif s == "running" and now >= self.until:
            if self.st.phase == 5:                              # place done: one more object in its box
                cls = self.st.object_class or list(BOX)[self.st.objects_found % 3]
                self.st.objects_per_box[BOX.get(cls, 0)] += 1
                self.st.objects_found += 1
                self.st.phase = 2
            else:
                self.st.phase += 1
            if self.st.phase == 4 and self.st.objects_found == 1:
                self.st.retries += 1
                self.st.last_error = "grasp: object not lifted, retrying"
            self.until = now + self.phase_s
        elif s == "stopping" and now >= self.until:
            self.finish(completed=False)
        self.st.battery_percentage = max(0.0, self.st.battery_percentage - 0.01)
        self.st.battery_voltage = 11.0 + 0.012 * self.st.battery_percentage
        self.publish()

    def finish(self, completed: bool) -> None:
        dur = time.monotonic() - self.started
        r = TaskReport(task_id=self.st.task_id, action=self.st.action, object_class=self.st.object_class,
                       completed=completed, stopped_by_user=not completed, duration_s=float(dur),
                       objects_per_box=list(self.st.objects_per_box), objects_unresolved=0, interventions=0,
                       failure_causes=["grasp"] if self.st.retries else [],
                       failure_counts=[self.st.retries] if self.st.retries else [])
        r.header.stamp = self.get_clock().now().to_msg()
        self.report_pub.publish(r)
        self.st.state, self.st.phase, self.st.paused = "idle", 0, False
        self.publish()

    def publish(self) -> None:
        self.st.header.stamp = self.get_clock().now().to_msg()
        if math.isnan(self.st.battery_voltage):
            self.st.battery_voltage = 0.0
        self.pub.publish(self.st)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pause-delay-s", type=float, default=2.5)
    ap.add_argument("--phase-s", type=float, default=2.0)
    a = ap.parse_args()
    rclpy.init()
    node = MockCoordinator(a.pause_delay_s, a.phase_s)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
