"""Recording specialization of #17. Default mock; never publishes base commands."""
import json
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor, SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, JointState, Joy
from std_srvs.srv import Trigger

from numbat_arm_driver.core import Point, jog_points
from numbat_arm_driver.node import ArmNode
from numbat_interfaces.srv import StartRecording
from .session import Session


def rgb_image(msg):
    if msg.encoding not in ("rgb8", "bgr8") or msg.step < msg.width * 3 or len(msg.data) != msg.step * msg.height:
        raise ValueError("Camera must provide rgb8/bgr8 with a valid stride")
    # One vectorised copy (#216): the per-row Python join cost ~ms per frame at 2 x 30 Hz under the GIL.
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    if msg.encoding == "bgr8":
        rows = rows.reshape(msg.height, msg.width, 3)[:, :, ::-1]
    return msg.width, msg.height, np.ascontiguousarray(rows).tobytes()


OK_OUTCOMES = ("success", "superseded")   # superseded: replaced by the next streamed target (#217), not a failure


OK_OUTCOMES = ("success", "superseded")   # superseded: replaced by the next streamed target (#217), not a failure


class RecordingArm(ArmNode):
    STREAM_TARGETS_DEFAULT = True   # the scripted expert and the jog page stream 10 Hz targets (#217)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        defaults = {"recording_root": "", "episode_config": "", "recording_fps": 10,
                    "max_age_s": 0.15, "max_skew_s": 0.05,
                    "action_source": "dispatched", "image_format": "jpeg", "jpeg_quality": 95,
                    "base_image_topic": "camera/color/image_raw", "wrist_image_topic": "wrist_camera/image_raw",
                    "action_label_topic": "recording/action_label",
                    "record_start_button": 1, "record_stop_button": 2, "record_discard_button": 3,
                    "gripper_open_button": 4, "gripper_close_button": 5, "gripper_step": 0.02}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        if not self.value("recording_root"):
            raise ValueError("recording_root required")
        buttons = [self.value(k) for k in ("deadman_button", "record_start_button", "record_stop_button",
                                          "record_discard_button", "gripper_open_button", "gripper_close_button")]
        if min(buttons) < 0 or len(set(buttons)) != 6:
            raise ValueError("Deadman, episode and gripper buttons must be distinct and nonnegative")
        if not 0 < self.value("gripper_step") <= 0.1:
            raise ValueError("gripper_step must be in (0,0.1]")
        if self.value("base_image_topic") == self.value("wrist_image_topic"):
            raise ValueError("Two distinct camera topics required")
        metadata = None
        if self.value("episode_config"):
            with open(self.value("episode_config"), encoding="utf-8") as source:
                metadata = json.load(source)
        self.session = Session(
            self.value("recording_root"),
            metadata,
            self.driver.names,
            fps=self.value("recording_fps"),
            max_age_s=self.value("max_age_s"),
            max_skew_s=self.value("max_skew_s"),
            action_source=self.value("action_source"),
            image_format=self.value("image_format"),
            jpeg_quality=self.value("jpeg_quality"),
        )
        # Share ArmNode's single serial read per publish tick; never double-poll the backend.
        publish_state = self.states.publish

        def capture_state(message):
            publish_state(message)
            if hasattr(self, "session"):
                self.session.update("state", time.monotonic(), list(message.position))

        self.states.publish = capture_state
        # Observe the actual guarded serial dispatch, not the incoming Joy request.
        # #17 remains the sole owner of guards, cancellation and serial IO.
        command = self.driver.backend.command

        def capture_dispatch(angles, gripper, speed):
            command(angles, gripper, speed)
            self.session.dispatched(time.monotonic(), [*angles, gripper])

        self.driver.backend.command = capture_dispatch
        # #216: cameras, labels and the 10 Hz record tick run on their own node and single-threaded executor in a
        # dedicated thread. In the arm's MultiThreadedExecutor the 2 x 30 Hz image stream kept the executor's main
        # loop busy-polling (py-spy: ~75 % of samples in wait_for_ready_callbacks), so the record timer missed
        # about a third of its slots. Image callbacks only copy; encoding runs in the session's writer threads.
        self.io = rclpy.create_node("recording_io", namespace=self.get_namespace(), context=self.context)
        self.images = [self.io.create_subscription(Image, self.value(f"{camera}_image_topic"),
            lambda msg, camera=camera: self._image(camera, msg), qos_profile_sensor_data)
            for camera in ("base", "wrist")]
        self.label_sub = self.io.create_subscription(JointState, self.value("action_label_topic"), self._label, 10)
        self.start_srv = self.create_service(
            StartRecording, "recording/start", self._srv_start, callback_group=self.callbacks
        )
        self.stop_srv = self.create_service(
            Trigger, "recording/stop", self._srv_stop, callback_group=self.callbacks
        )
        self.discard_srv = self.create_service(
            Trigger, "recording/discard", self._srv_discard, callback_group=self.callbacks
        )
        self.record_timer = self.io.create_timer(1 / self.session.fps, self._record)
        self.io_executor = SingleThreadedExecutor(context=self.context)
        self.io_executor.add_node(self.io)
        self.io_thread = threading.Thread(target=self.io_executor.spin, name="recording-io", daemon=True)
        self.io_thread.start()
        # #216: the joint-state read/publish also leaves the arm executor (its timer slipped by tens of ms under
        # load, which showed up as receive_skew drops): a plain thread on its own monotonic schedule.
        self.timer.cancel()
        self.state_stop = threading.Event()
        self.state_thread = threading.Thread(target=self._state_loop, args=(1 / self.value("joint_state_rate_hz"),),
                                             name="recording-state", daemon=True)
        self.state_thread.start()
        # ArmNode subscribes to arm/joy with this overridden callback.
        self.get_logger().info(f"Episode controls active (action_source={self.session.action_source})")

    def _state_loop(self, period):
        due = time.monotonic()
        while not self.state_stop.is_set():
            self._publish()
            due = max(due + period, time.monotonic() - period)     # after a stall, resume without a burst
            self.state_stop.wait(max(0.0, due - time.monotonic()))

    def _publish(self):
        super()._publish()
        if hasattr(self, "session") and self.driver.fault:
            self.session.invalidate(self.driver.fault)

    def _label(self, msg):
        try:
            if len(msg.position) != 7:
                raise ValueError("action_label must provide 6 joint positions + gripper")
            self.session.label(time.monotonic(), msg.position)
        except Exception as error:
            self.session.invalidate(error)

    def _srv_start(self, request, response):
        try:
            metadata = json.loads(request.metadata_json) if request.metadata_json.strip() else None
            self.session.start(time.monotonic(), metadata=metadata)
            response.success = True
            response.message = str(self.session.pending)
        except Exception as error:
            response.success = False
            response.message = str(error)
        return response

    def _srv_stop(self, request, response):
        try:
            with self._submission_lock:
                if self._future is not None:
                    if not self._future.done():
                        raise ValueError("Wait for the current motion to finish before stopping the episode")
                    if self._future.cancelled() or self._future.result().outcome not in OK_OUTCOMES:
                        self.session.invalidate("Last motion failed or was cancelled")
                committed, report = self.session.stop(time.monotonic())
            self.driver.cancel()
            response.success = True
            response.message = json.dumps({
                "path": str(committed),
                "frames_recorded": report["frames_recorded"],
                "dropped_frames": report["dropped_frames"],
                "exportable": report["exportable"],
            })
        except Exception as error:
            response.success = False
            response.message = str(error)
        return response

    def _srv_discard(self, request, response):
        try:
            self.session.discard()
            self.driver.cancel()
            response.success = True
            response.message = "Discarded"
        except Exception as error:
            response.success = False
            response.message = str(error)
        return response

    def _image(self, camera, msg):
        try:
            self.session.update(camera, time.monotonic(), rgb_image(msg),
                msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9)
        except Exception as error:
            self.session.invalidate(error)

    def _record(self):
        try:
            self.session.tick(time.monotonic())
        except Exception as error:
            self.session.invalidate(error)
            self.get_logger().error(f"Recording failed, discard episode: {error}")

    def _submit(self, *args, **kwargs):
        future = super()._submit(*args, **kwargs)

        def result(done):
            if not hasattr(self, "session"):
                return
            if done.cancelled():
                self.session.invalidate("Motion cancelled")
            else:
                try:
                    outcome = done.result()
                    if outcome.outcome not in OK_OUTCOMES:
                        self.session.invalidate(str(outcome))
                except Exception as error:
                    self.session.invalidate(error)

        future.add_done_callback(result)
        return future

    def _joy(self, message):
        if not hasattr(self, "session"):
            return
        try:
            stop_button = self.value("record_stop_button")
            with self._submission_lock:
                if stop_button < len(message.buttons) and message.buttons[stop_button] == 1 and self._future is not None:
                    if not self._future.done():
                        raise ValueError("Wait for the current jog to finish before stopping the episode")
                    if self._future.cancelled() or self._future.result().outcome not in OK_OUTCOMES:
                        self.session.invalidate("Last motion failed or was cancelled")
                stopped = self.session.buttons([i for i, b in enumerate(message.buttons) if b == 1], time.monotonic(),
                    start=self.value("record_start_button"), stop=self.value("record_stop_button"),
                    discard=self.value("record_discard_button"))
            if stopped:
                self.get_logger().info(f"Episode staged: {stopped[0]}; {stopped[1]['frames_recorded']} frames; "
                    f"{stopped[1]['dropped_frames']} dropped")
            if any(i < len(message.buttons) and message.buttons[i] == 1 for i in
                   (self.value("record_stop_button"), self.value("record_discard_button"))):
                self.driver.cancel()
                return
            deadman = self.value("deadman_button")
            if deadman >= len(message.buttons) or message.buttons[deadman] != 1:
                self.driver.cancel()
                return
            if self._future is not None and not self._future.done():
                return  # keep the dispatched target; never queue high-rate Joy events
            axes = self.value("joy_axes")
            if len(axes) != 6 or min(axes) < 0 or max(axes) >= len(message.axes):
                raise ValueError("Gamepad must provide the six configured joint axes")
            opened, closed = self.value("gripper_open_button"), self.value("gripper_close_button")
            if max(opened, closed) >= len(message.buttons):
                raise ValueError("Gamepad must provide both configured gripper buttons")
            grip = int(message.buttons[opened] == 1) - int(message.buttons[closed] == 1)
            point = jog_points(self.driver, [message.axes[i] for i in axes], deadman=True,
                step_rad=self.value("jog_step_rad"))[0]
            point = Point(point.time_s, point.positions_rad,
                min(1.0, max(0.0, point.gripper + grip * self.value("gripper_step"))))
            self._submit([point])
        except Exception as error:
            self.driver.cancel()
            self.session.invalidate(error)
            self.get_logger().error(f"Recording/jog rejected: {error}")

    def destroy_node(self):
        if hasattr(self, "state_thread"):
            self.state_stop.set()
            self.state_thread.join(timeout=3)
        if hasattr(self, "io_executor"):
            self.io_executor.shutdown(timeout_sec=3)
            self.io_thread.join(timeout=3)
            self.io.destroy_node()
        result = super().destroy_node()  # waits for arm worker before closing recording state
        if hasattr(self, "session"):
            self.session.discard()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=4)   # arm callbacks; cameras + record tick have their own (#216)
    try:
        node = RecordingArm()
        executor.add_node(node)
        executor.spin()
    finally:
        executor.shutdown(timeout_sec=5)
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
