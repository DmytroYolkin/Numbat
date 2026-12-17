"""Dashboard regressions using ROS message types but no nodes or live publishers."""
from collections import deque
from importlib.util import find_spec
from types import SimpleNamespace
import math
import threading
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

if find_spec("rclpy") and find_spec("numbat_interfaces"):
    import numbat_live_dashboard as dashboard
    from scan_relay_fixed import ScanRelayFixed
    from sensor_msgs.msg import LaserScan
    from std_msgs.msg import Header
else:
    dashboard = None


@unittest.skipIf(dashboard is None, "requires the ROS Jazzy simulation workspace")
class DashboardTest(unittest.TestCase):
    def setUp(self):
        for state in (dashboard.perception, dashboard.odom, dashboard.mapview, dashboard.map_ctl,
                      dashboard.scan_job, dashboard.src):
            self.enterContext(patch.dict(state))

    def test_scan_yaw_correction_preserves_wall_distance_and_ccw_sign(self):
        node = Mock(yaw_correction=math.radians(-9.3))
        node.get_clock.return_value.now.return_value.nanoseconds = 3_000_000_000
        # A perpendicular wall appears at +9.3° on this unit before calibration.
        angles = np.linspace(-math.pi, math.pi, 670)
        cosine = np.cos(angles + math.pi - math.radians(9.3))
        scan = LaserScan(ranges=(1.2 / np.maximum(cosine, 0.01)).tolist(),
                         angle_min=-math.pi, angle_increment=2 * math.pi / 669)
        scan.header.stamp.sec = 3
        ScanRelayFixed._on_scan(node, scan)
        out = node.pub.publish.call_args.args[0]
        theta = out.angle_min + np.arange(len(out.ranges)) * out.angle_increment
        front = np.abs(theta) < math.radians(25)
        np.testing.assert_allclose(np.asarray(out.ranges)[front] * np.cos(theta[front]),
                                   1.2, atol=0.004)

    def test_stale_scan_is_not_restamped(self):
        node = Mock()
        node.get_clock.return_value.now.return_value.nanoseconds = 3_000_000_000
        scan = LaserScan(ranges=[1.0, 1.0], angle_increment=1.0)
        scan.header.stamp.sec = 2
        ScanRelayFixed._on_scan(node, scan)
        node.pub.publish.assert_not_called()

    def test_stale_feedback_stops_active_job(self):
        now = time.monotonic()
        node = Mock(cur=(0.12, 0.1), last_estop=False, _last_scan_t=now)
        dashboard.map_ctl["phase"] = "LOCKED"
        dashboard.odom.update(imu_t=now, t=now, front_scan_m=1.4)
        dashboard.mapview["pose_t"] = now
        for stale in ("scan", "imu", "pose", "odom"):
            with self.subTest(stale=stale):
                node._last_scan_t = now - (stale == "scan")
                dashboard.mapview["pose_t"] = now - (stale == "pose")
                dashboard.odom.update(imu_t=now - (stale == "imu"), t=now - (stale == "odom"))
                dashboard.scan_job.update(active=True, cancel=False, vx=0.15, wz=0.3)
                dashboard.DashboardNode._tick(node)
                cmd = node.pub_cmd.publish.call_args.args[0]
                self.assertEqual((cmd.linear.x, cmd.angular.z), (0.0, 0.0))
                self.assertTrue(dashboard.scan_job["cancel"])

    def test_pairing_uses_capture_time_and_optical_frame(self):
        header = Header(frame_id="rgb")
        header.stamp.sec = 10
        stamp = dashboard._stamp_ns(SimpleNamespace(header=header))
        img = np.zeros((48, 64, 3), np.uint8)
        depth = np.ones(img.shape[:2], np.float32)
        node = Mock(cam_k=None, _trt_lock=threading.Lock(), yolo_trt_url="localhost")
        node._aruco_det.detectMarkers.return_value = ([], None, [])
        node.tf_buffer.lookup_transform.side_effect = LookupError()
        msg = SimpleNamespace(header=header, detections=[], inference_ms=24, model="test")
        node._detections = [msg]
        node._rgb = deque([(stamp, time.monotonic() - 0.12, header, img, (0.0, 0.0))])
        node._depth = [(stamp - 120_000_000, "rgb", depth), (stamp, "wrong", depth)]
        dashboard.DashboardNode._process_frames(node)
        self.assertEqual(len(node._rgb), 1)
        node._depth.append((stamp + 9_000_000, "rgb", depth))
        dashboard.DashboardNode._process_frames(node)
        self.assertEqual(len(node._rgb), 0)
        self.assertEqual(dashboard.perception["depth_skew_ms"], 9.0)
        self.assertIs(node._update_object_memory.call_args.args[1], depth)
        # A newer image cannot make the same detections fresh a second time.
        node._rgb.append((stamp + 100_000_000, time.monotonic() - 0.3, header, img, (0.0, 0.0)))
        dashboard.DashboardNode._process_frames(node)
        self.assertIsNone(dashboard.perception["depth_skew_ms"])
        node._update_object_memory.assert_called_once()

    def test_close_box_request_never_backs_up_to_find_missing_tag(self):
        node = Mock()
        dashboard.map_ctl.update(phase="LOCKED", busy=False)
        dashboard.mapview.update(pose=(0., 0., 0.), quality={"ready": True})
        dashboard.odom.update(pose=(0., 0., 0.))
        dashboard.perception.update(apriltags={2: {"x": .26, "y": 0.}}, live_tags={}, objects=[])
        dashboard.scan_job.update(active=False, vx=0., wz=0.)
        for last_stop in (None, (2, (0., 0., 0.), .08)):
            node._box_stop = last_stop
            with patch.object(dashboard.threading, "Thread") as thread:
                dashboard.DashboardNode.start_dock_tag_async(node, 2)
                thread.call_args.kwargs["target"]()
            self.assertIn("Holding", dashboard.scan_job["status"])
            self.assertFalse(dashboard.scan_job["active"])
            self.assertEqual((dashboard.scan_job["vx"], dashboard.scan_job["wz"]), (0., 0.))
            node._depart_clearance.assert_not_called()
            node._drive_odom_distance.assert_not_called()
            node._follow_avoidance_path.assert_not_called()

    def test_map_correction_cannot_count_as_forward_motion(self):
        # The physical run reported 47.4 cm on the map after only 34 cm
        # of measured travel. The old 4.5 cm tolerance declared arrival.
        node = Mock()
        dashboard.mapview.update(pose=(0., 0., 0.), grid=np.zeros((4, 4)), meta={})
        dashboard.odom.update(pose=(0., 0., 0.), front_scan_m=1.2)
        dashboard.scan_job.update(vx=0.15, wz=0.1)

        def inject_shift(_):
            dashboard.mapview["pose"] = (0.474, 0., 0.)
            dashboard.odom["pose"] = (0.34, 0., 0.)

        with patch.object(dashboard, "_plan_avoidance_path", return_value=[(0.5, 0.0)]), \
                patch.object(dashboard.time, "sleep", side_effect=inject_shift):
            self.assertFalse(dashboard.DashboardNode._follow_avoidance_path(
                node, (0.5, 0.0), [], None, lambda: False, "goal", map_goal=True))
        self.assertIn("disagree", dashboard.scan_job["status"])
        self.assertEqual((dashboard.scan_job["vx"], dashboard.scan_job["wz"]), (0.0, 0.0))

    def test_timeout_does_not_count_as_arrival(self):
        node = Mock()
        dashboard.mapview.update(pose=(0.0, 0.0, 0.0), grid=np.zeros((4, 4)), meta={})
        with patch.object(dashboard, "_plan_avoidance_path", return_value=[(0.5, 0.0)]), \
                patch.object(dashboard.time, "monotonic", side_effect=range(0, 1000, 30)):
            self.assertFalse(dashboard.DashboardNode._follow_avoidance_path(
                node, (0.5, 0.0), [], None, lambda: False, "test"))
        self.assertEqual((dashboard.scan_job["vx"], dashboard.scan_job["wz"]), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
