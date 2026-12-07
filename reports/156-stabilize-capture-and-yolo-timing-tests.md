# #156 — Stabilize capture and YOLO timing tests

| Field | Value |
|---|---|
| Issue | #156 |
| Date | 2026-12-07 |
| Status | final |

## Result against acceptance

Both regressions passed **20 of 20 consecutive local runs** in the network-isolated ROS Jazzy dev container. Capture tested five stamped RGB-D inputs at 250 ms intervals with a 500 ms capture period. YOLO tested five 125 ms clock steps with a 250 ms inference period. Each test checked that exactly three outputs were published at the expected stamps, including the exact rate boundary. Capture also checked that colour, depth and camera info shared each accepted stamp.

## Trials

| Trial | Result | Observation |
|---|---|---|
| Full capture and YOLO packages | 18 capture tests passed in 2.30 s; 11 YOLO tests passed in 7.21 s | ROS emitted two teardown warnings after the YOLO suite, which exited successfully. |
| Repeat the two targeted tests in fresh pytest processes | 20/20 for capture and 20/20 for YOLO | Exact boundary and synchronized publication assertions passed on every iteration. |

## Decisions and evidence

Controlled timestamps make it possible to assert both suppression and accepted output without requiring a periodic publisher to fit a host-time window. The tests still observe actual ROS publications. The rate settings and implementation continue to be exercised by the existing package tests.

- [Capture regression](../ros2_ws/src/numbat_capture/test/test_node.py) · [YOLO regression](../ros2_ws/src/numbat_yolo_seg/test/test_node.py)
