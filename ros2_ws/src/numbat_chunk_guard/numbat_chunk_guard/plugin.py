"""arm_driver plugin: `chunk_guard_provider:=numbat_chunk_guard.plugin:guard`.

The driver calls `guard.attach(node)` once and then uses the returned callable as
`guard(ActionChunk, now_ros_ns) -> bool` (contract of numbat_arm_driver, #17), plus `guard.authorised(...)`
(same without the image-age check) before every dispatched point. The attached guard subscribes,
on the driver's node, to
  task_status       numbat_interfaces/TaskStatus  LATCHED  (coordinator: state + phase)
  vla/active_goal   std_msgs/String               LATCHED  (vla_adapter: goal_id of the running pick/place, "" = none)
and calls `node.clear_chunk_queue(reason)` (if the driver has it) on Pause/Stop/phase change/goal change.
Without attach (plain call) it refuses every chunk: fail closed.
"""
from __future__ import annotations

from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from numbat_interfaces.msg import TaskStatus

from .core import ChunkGuard, stamp_ns

LATCHED = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST, depth=1)


class NodeChunkGuard:
    def __init__(self, node, max_image_age_ms: float | None = None, callback_group=None) -> None:
        self.node = node
        log = node.get_logger()
        if max_image_age_ms is None:
            robot = getattr(getattr(node, "driver", None), "robot", None)
            max_image_age_ms = robot["timing"]["image_age_reject_ms"] if robot else 500.0
        self.core = ChunkGuard(max_image_age_ms=float(max_image_age_ms), log=log.warning,
                               on_clear=self._on_clear)
        node.create_subscription(TaskStatus, "task_status", self._on_status, LATCHED, callback_group=callback_group)
        node.create_subscription(String, "vla/active_goal", lambda m: self.core.set_active_goal(m.data), LATCHED,
                                 callback_group=callback_group)
        log.info(f"chunk guard attached: image age <= {max_image_age_ms:.0f} ms, active goal + task phase required")

    def _on_status(self, msg: TaskStatus) -> None:
        self.core.set_task_status(msg.state, msg.phase, self.node.get_clock().now().nanoseconds)

    def _on_clear(self, reason: str) -> None:
        clear = getattr(self.node, "clear_chunk_queue", None)
        if clear is not None:
            clear(reason)

    def __call__(self, message, now_ns: int) -> bool:
        return self.core.check(message.goal_id, message.sequence, message.phase, stamp_ns(message.image_stamp), now_ns)

    def authorised(self, message, now_ns: int) -> bool:
        """Goal, phase and task state only: re-checked before every point of a chunk that already started."""
        return self.core.check(message.goal_id, message.sequence, message.phase, stamp_ns(message.image_stamp), now_ns,
                               check_age=False)

    @property
    def last_reason(self) -> str:
        r = self.core.last_reject()
        return r.detail if r else ""


def guard(message, now_ns: int) -> bool:          # noqa: ARG001 — unattached: refuse
    return False


guard.attach = lambda node, **kw: NodeChunkGuard(node, callback_group=getattr(node, "callbacks", None), **kw)
