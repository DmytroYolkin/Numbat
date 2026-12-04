"""Recording specialization of #17. Default mock; never publishes base commands."""
import json
import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, Joy

from numbat_arm_driver.core import Point, jog_points
from numbat_arm_driver.node import ArmNode
from .session import Session


def rgb_image(msg):
    if msg.encoding not in ("rgb8", "bgr8") or msg.step < msg.width * 3 or len(msg.data) != msg.step * msg.height:
        raise ValueError("Camera must provide rgb8/bgr8 with a valid stride")
    packed = b"".join(bytes(msg.data[y * msg.step:y * msg.step + msg.width * 3]) for y in range(msg.height))
    if msg.encoding == "bgr8":
        rgb = bytearray(packed)
        rgb[0::3], rgb[2::3] = packed[2::3], packed[0::3]
        packed = bytes(rgb)
    return msg.width, msg.height, packed


class RecordingArm(ArmNode):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        defaults = {"recording_root": "", "episode_config": "", "recording_fps": 10,
                    "max_age_s": 0.15, "max_skew_s": 0.10,
                    "base_image_topic": "camera/base/image_raw", "wrist_image_topic": "camera/wrist/image_raw",
                    "record_start_button": 1, "record_stop_button": 2, "record_discard_button": 3,
                    "gripper_open_button": 4, "gripper_close_button": 5, "gripper_step": 0.02}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        if not self.value("recording_root") or not self.value("episode_config"):
            raise ValueError("recording_root and episode_config required")
        buttons = [self.value(k) for k in ("deadman_button", "record_start_button", "record_stop_button",
                                          "record_discard_button", "gripper_open_button", "gripper_close_button")]
        if min(buttons) < 0 or len(set(buttons)) != 6:
            raise ValueError("Deadman, episode and gripper buttons must be distinct and nonnegative")
        if not 0 < self.value("gripper_step") <= 0.1:
            raise ValueError("gripper_step must be in (0,0.1]")
        if self.value("base_image_topic") == self.value("wrist_image_topic"):
            raise ValueError("Two distinct camera topics required")
        with open(self.value("episode_config"), encoding="utf-8") as source:
            metadata = json.load(source)
        self.session = Session(self.value("recording_root"), metadata, self.driver.names,
            fps=self.value("recording_fps"), max_age_s=self.value("max_age_s"), max_skew_s=self.value("max_skew_s"))
        # Observe the actual guarded serial dispatch, not the incoming Joy request.
        # #17 remains the sole owner of guards, cancellation and serial IO.
        command = self.driver.backend.command

        def capture_dispatch(angles, gripper, speed):
            command(angles, gripper, speed)
            self.session.dispatched(time.monotonic(), [*angles, gripper])

        self.driver.backend.command = capture_dispatch
        self.images = [self.create_subscription(Image, self.value(f"{camera}_image_topic"),
            lambda msg, camera=camera: self._image(camera, msg), qos_profile_sensor_data)
            for camera in ("base", "wrist")]
        self.record_timer = self.create_timer(1 / self.session.fps, self._record)
        # ArmNode subscribes to arm/joy with this overridden callback.
        self.get_logger().info("Episode controls active; action labels follow guarded backend dispatch")

    def _publish(self):
        super()._publish()
        if hasattr(self, "session"):
            try:
                angles, gripper = self.driver.read_state()
                self.session.update("state", time.monotonic(), [*angles, gripper])
            except Exception as error:
                self.session.invalidate(error)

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
                    if outcome.outcome != "success":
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
                    if self._future.cancelled() or self._future.result().outcome != "success":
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
        result = super().destroy_node()  # waits for arm worker before closing recording state
        if hasattr(self, "session"):
            self.session.discard()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = None
    executor = MultiThreadedExecutor(num_threads=3)
    try:
        node = RecordingArm()
        executor.add_node(node)
        executor.spin()
    finally:
        executor.shutdown(timeout_sec=5)
        if node:
            node.destroy_node()
        rclpy.try_shutdown()
