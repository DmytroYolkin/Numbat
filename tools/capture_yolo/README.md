# tools/capture_yolo — on-demand YOLO data capture (#205)

One command starts a capture session, one stops it, one asks how it is going. An AI agent or a person can
run a session whenever the robot is free (for example while the VLA model trains). Lab tooling like
`tools/capture43/`: plain scripts, no colcon build.

```bash
C=tools/capture_yolo/capture_yolo.py          # inside the robot container (ROS sourced), repo at the cwd
python3 $C start --split train --layout R1 --minutes 10 --mode auto     # returns at once
python3 $C status                                                       # running session + last 5
python3 $C stop                                                         # stop early; QA still runs
python3 $C start --split test --layout R2 --minutes 8 --mode teleop --light dim
```

| Step | What happens |
|---|---|
| start | `<root>/<ts>-<split>-<light>-<floor>floor-layout<tag>-<mode>/` with `session.yaml` (specimens of the split from `config/specimens.yaml`, DEC-019), `capture.json`, `status.json`, `capture.log`; `<root>/active.json` names the running session. Root: `--root` or `$NUMBAT_CAPTURE_ROOT`, default `~/recordings/yolo-capture`. |
| record | `tools/bag_presets.sh perception --max-rate 1` (colour + registered depth + camera_info pairs ≤ 1 Hz, `/tf` with AMCL's `map → odom`, `/odom`) for `--minutes` or until `stop`. |
| `--mode auto` | `random_goals.py`: random Nav2 goals ≥ 0.55 m inside `arena.yaml floor_polygon_m` (#203), random yaw, 2.5 s look at each goal, `/speed_limit` 0.20 m/s. Stops on time, E-STOP (`/teleop/estop`), a depth obstacle < 0.40 m, or 3 Nav2 failures in a row. While the polygon is `TBD` it falls back to `capture43/auto_perimeter.py` (2 × 2 m geofenced ring). |
| `--mode teleop` | The operator drives with `web_teleop` (`http://<robot>:8888`); with `--map` the page shows the map, the robot and its trail, so the whole arena gets covered. |
| end | `bag-info.txt`, `SHA256SUMS`, then `capture43/qa_bag.py` and `qa_select.py`; `status.json` → `done` with frame counts, or `failed`. The session folder goes into `capture43/prepare_labelling.py` unchanged. |

**One wheel owner.** For capture, Nav2's final command goes to `web_teleop`, which owns `/cmd_vel`:

```bash
ros2 launch numbat_nav nav2.launch.py map:=<arena map>.yaml cmd_vel_out:=cmd_vel_auto
python3 tools/capture43/web_teleop.py --map --auto-topic /cmd_vel_auto
```

`web_teleop` forwards `/cmd_vel_auto` under the same 0.20 m/s / 0.6 rad/s caps, ramp and 0.3 s staleness
as the operator; a live operator command wins; the latched E-STOP (Space / STOP button) stops both and is
published on `/teleop/estop`, which ends an auto session.

## Capture card (Friday and later batches)

- **Arena:** 3 × 3 m cardboard walls (DEC-021), no floor tape, no chairs or people in the arena.
- **Colours:** every split has every colour of every class; held-out specimens only in test (DEC-019). The pilot failed on colours seen only in test (purple cube, pink eraser; #44 report).
- **Layouts:** a new random placement (`--layout R<n>`) every session; objects lying separately (overlap ≤ 25 %), some near walls and corners, some in the open; rotate them between sessions.
- **Light / floor:** vary `--light` (dim, bright, directional) and `--floor` (light, dark) across sessions and note it; 1–2 background-only sessions (`--split bg`).
- **Per session:** 5–10 min; auto for coverage, teleop for close-ups (0.3–1 m) and corners the auto goals miss.
- **Safety:** someone at the robot's power switch; the web page open for E-STOP during auto sessions. Low objects may be pushed by the wheels in auto mode (the costmap does not see them); move them back between sessions.

## Tests

`tools/tests/test_capture_yolo.py`: session files and goal sampling everywhere; in the dev container
(ROS 2 + `numbat_mock`) one auto and one teleop session end to end on the mock, including `stop` and QA.
