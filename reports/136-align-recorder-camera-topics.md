# #136 — Align recorder camera topics

| Field | Value |
|---|---|
| Issue | #136 |
| Date | 2026-12-07 |
| Status | final |

## Result against acceptance

- The recorder example, topic table and VLA bag preset agree on `/camera/color/image_raw` and `/wrist_camera/image_raw` at the root namespace.
- The regression test compares recorder parameter defaults, the README example, the topic table, and the actual output of `record_vla.sh --list-topics`.

## Trials

| Trial | Result | Observation |
|---|---|---|
| Lab bring-up and bag-preset suite, isolated ROS Jazzy container | 41 passed in 1.61 s | Includes the recorder topic agreement check. The script runs in list or dry-run mode during verification. |

## Decisions and evidence

The recorder already used the canonical relative names on the current main branch. The example now uses those defaults and tells operators where to override the camera topics when the lab camera wrapper publishes under a different namespace. The base and wrist topic rows identify the recorder as a consumer.

- [Recorder example](../vla/recording/README.md) · [Topic table](../docs/topics.md) · [Regression test](../tools/tests/test_lab_up_and_bags.py)
