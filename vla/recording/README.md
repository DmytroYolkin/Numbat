# Demonstration recording (#57)

`numbat_recording` stages episodes in ROS using the guarded #17 arm driver.
`export.py` converts them **offline** in the pinned VLA training environment.
There are no ML dependencies in ROS, no uploads and no base velocity publisher.
The recorder replaces the standalone `arm_driver` process: **never run both serial owners**.

## Mock verification (no robot)

Build the ROS workspace as in `ros2_ws/README.md`, then:

```bash
source /group/ws/install/setup.bash
export PYTHONPATH=/group/ws/src/numbat/config:$PYTHONPATH
python3 -m pytest ros2_ws/src/numbat_recording/test -v
```

The integration test drives the real `RecordingArm` node with its synthetic serial backend,
gamepad messages and camera frames. It verifies successful dispatch capture, episode
controls, interlock rejection and discard. No devices or network are needed.

In a separate shell/environment (repository root):

```bash
uv sync --frozen --extra cpu --project vla/env/train
uv run --frozen --no-sync --with-editable ./config --project vla/env/train pytest vla/recording/tests -v
```

This writes **two mock episodes**, exports them using `LeRobotDataset.create`, and
loads a batch through the **same `make_dataset` factory as `lerobot-train`**, using
SmolVLA's 50-step action chunks. It checks both camera pixels, state, action values,
episode boundaries and metadata. No checkpoint download or GPU is required.
These test fixtures are synthetic and must never enter the real training dataset.

## Recording process

Example ROS command, **mock by default** (absolute paths required for outputs/config):

```bash
ros2 run numbat_recording recording_arm --ros-args \
  -p recording_root:=/group/data/demos-raw \
  -p episode_config:=/group/ws/src/numbat/vla/recording/episode.example.json \
  -p base_image_topic:=camera/color/image_raw \
  -p wrist_image_topic:=wrist_camera/image_raw
```

These defaults match the [topic table](../../docs/topics.md) and
`tools/record_vla.sh` in the root namespace. If the lab camera wrapper publishes
under its own namespace, pass the actual image topic names as overrides.

Provide RGB8 or BGR8 images and a gamepad publisher on `arm/joy` in the same namespace.
The #17 `interlock/base_stopped` confirmation is required for every jog. This recorder
does not create that confirmation or bypass any arm guard. All inherited hardware
requirements (explicit enable, measured serial/gripper calibration, FK/workspace)
still apply. Do not enable hardware until those prerequisites are verified.

| Parameter | Default / meaning |
|---|---|
| `recording_fps` | 10 Hz; integer 1–60; choose a rate supported by both cameras |
| `max_age_s`, `max_skew_s` | 0.15 s freshness, 0.10 s maximum receive-time spread |
| `joy_axes` | `[0,1,2,3,4,5]`: six incremental joint controls inherited from #17 |
| `deadman_button` | 0: hold to jog; release cancels pending motion |
| `record_start_button` | 1: start a new episode on a rising edge |
| `record_stop_button` | 2: commit; wait for the last jog to finish first |
| `record_discard_button` | 3: delete the active episode only |
| `gripper_open_button`, `gripper_close_button` | 4 / 5; apply only while deadman is held |
| `gripper_step` | 0.02 open-fraction increment per Joy message |

Map axes/buttons to the actual controller **in mock first**. Verify neutral axes really
read zero (some trigger axes rest at -1); do not use that mapping on hardware unchanged.
Jog speed depends on Joy message rate and #17's configured step/guards. Joy jog updates
while a motion is active are ignored rather than queued; the previous dispatched target
remains the action label. A rejected/failed/cancelled motion makes the episode ineligible
for export. Use a modest Joy repeat rate (for example 10 Hz) and discard failures.

Copy `episode.example.json` outside git and set the real instruction, class/box,
specimen ID, position cell, distractor flag and session ID before starting the process.
Use the specimen registry; example IDs are **not real specimens**. Restart the process
to change metadata between trials. Prepare both streams, perform a small verified jog
to establish a dispatched target, let it finish, then press start. Release deadman and
let the current jog finish before pressing stop. Start/stop/discard do not require
deadman; simultaneous episode controls discard. A shutdown discards the active episode.

## Timing, action labels and failures

Frames are sampled on a fixed grid starting at the first recording timer tick. Slot k
belongs to time start + k/fps, not to the moment the timer fires: once the slot is 0.1 s
old, it takes the base frame nearest that time (each base frame is used once, never
duplicated), then the wrist frame and joint state nearest that base frame, and the action
in effect at the slot time (#216). A late timer therefore no longer loses slots. Cameras,
labels and the record tick run on their own executor thread, and joint-state reads on
their own thread, apart from the arm's motion callbacks. Original ROS image
stamps and monotonic receive times are retained. The USB camera's host timestamps are
**not hardware synchronization**. The receive-age/skew gates bound software association;
they do not establish optical capture simultaneity or camera calibration.

State/action each contain six joint positions **in radians**, followed by gripper
**normalized open fraction [0,1]**. Names/order come from #17. Actions are the last
target successfully written by the guarded serial backend, held until a new dispatch;
they are not copies of measured joints or unaccepted Joy requests. Failed/cancelled
motions invalidate an active episode. The recorder samples state separately from #17's
ROS publication; this adds one feedback read per joint-state timer cycle.

Every committed `episode-*/episode.json` includes the requested rate, effective rate,
recorded/scheduled frame counts, dropped frames by reason, motion failures and metadata.
Stale/missing streams, absent dispatched targets, receive skew, image shape changes
and missed timer slots are counted. The cache holds at most 32 samples per stream.
At two 640×480 RGB cameras and 10 Hz, raw PPM staging is approximately **18.4 MB/s**
(calculated, uncompressed; roughly 1.1 GB/min). Collect short episodes, check space,
and transfer/export regularly. Images are encoded and written by two background threads
(#216); `stop` waits for them, a failed write fails the episode, and a backlog of more than
40 writes is counted as `writer_backlog` drops. It never silently fills recording gaps.

Commit is an atomic rename; `.pending-*` directories left by a crash are ignored by
export. Keep them for diagnosis or remove them explicitly after review. Discard never
deletes previously committed episodes. Do not mix independent recorders into one source
directory while exporting; export after recording has stopped.

## Scripted pick expert (#140)

`pick_expert.py` is the `SessionRunner` arm backend for scripted pick demos (DEC-018).
It reads everything from `config/robot.yaml` and **does not move** while any of it is `TBD`:

| Value | Key | Source |
|---|---|---|
| Pick zone (object poses) | `arm.pick_zone_polygon_m` | #139 |
| Staging pose (way in / out of the zone) | `arm.staging_tcp_m` | #139 robot check |
| Grasp values per class | `arm.grasp_by_class` | EC-02, #21 |
| Look pose | `arm.look_pose` | #144 |

Every command passes `numbat_kinematics.feasibility.check_trajectory_collision_free`
(Orbbec, LIMO body and wrist-camera keep-outs, #139) before it is sent; a failure raises
`CollisionRisk` and sends nothing. Near the zone edge, look-pose errors, recovery shifts and
DART pushes are reduced instead; the look-pose values actually used go into the episode metadata.
Build schedules with `schedule_zone_from_polygon()` and `generate_schedule(..., contains=...)`.

```bash
python vla/recording/pick_expert.py --mock-g2 --out reports/assets/140   # 324-trial mock sweep, no robot
```

The mock fills the `TBD` gripper values with `MOCK_GRASP_OVERRIDES` (mock transport only).
A mock pass is not gate G2: G2 runs on the robot.

## Export and train

```bash
uv run --frozen --no-sync --project vla/env/train python vla/recording/export.py \
  --source /path/to/demos-raw --output /path/to/new-lerobot-dataset
```

The exporter rejects empty, failed, dropped-frame, discontinuous or mixed-rate/order
episodes. Inspect/discard invalid raw episodes before retrying; it does not skip them
silently. Output must be a new directory. Export writes image-based LeRobot storage
(not MP4), so decoding does not depend on FFmpeg. Metadata, source clocks and quality
reports remain in `numbat-episodes.json`, indexed by exported episode. The instruction
also goes into LeRobot's native task field. Pass the exported root to training with
`--dataset.repo_id=numbat/local-demonstrations --dataset.root=/path/to/new-lerobot-dataset`.
There is no automatic training, upload or split assignment. Keep specimen/session
groups separate in train/validation/test under the project dataset protocol.

The mock acceptance is independent of robot readiness. Real demonstrations still need
secure wrist-camera mounting/view, calibrated hardware joint/gripper/workspace values,
a safe physical setup and one validated pilot episode (#60).

## Scripted session: one command and the operator checklist (#206)

```bash
# home: the whole chain on numbat_mock (recorder, cameras, interlock started for you; no prompts)
python3 vla/recording/run_session.py --mock --session-id mock-pick --per-class 1 --raw-root /tmp/vla-raw
# robot: recording_arm (action_source:=label), both cameras and interlock/base_stopped already up
python3 vla/recording/run_session.py --session-id fri-pick-01 --split train --per-class 14 \
    --raw-root /home/agilex/recordings/demos-raw   # --limit 1..3 for the Friday test run
```

It moves the arm to `carry_pose` (asks first on the robot), builds the seeded schedule inside
`pick_zone_polygon_m`, runs `SessionRunner` with `ScriptedPickExpert` over ROS, parks the arm and prints
one JSON line per committed episode (frames, drops by reason, `exportable`). Schedule and session log are
written next to the raw episodes.

**Place (#141, `--task place --box N`).** One session per docked box (the box decides the class, `objects.yaml`).
Before the first session, dock at the box and measure the box centre and the direction of its 195 mm side in
`base_footprint` with a tape: `robot.yaml arm.place.box_center_m` / `box_yaw_deg` (TBD = the expert refuses).
Per episode: empty the box → Enter → put the object between the open fingers → Enter (the gripper closes; take
the hand out of view, 2 s) → recorded: carry pose → above a random point inside the box → lower → open →
retreat → "Object in box N? [Y/n]" (`n` moves the saved episode to `<raw-root>/rejected/`).

```bash
python3 vla/recording/run_session.py --task place --box 1 --session-id place-b1-01 --split train --per-class 25 \
    --raw-root /home/agilex/recordings/demos-raw      # 50 train + 5 val per box (#62)
python3 vla/recording/run_session.py --mock --task place --box 1 --session-id mock-place --per-class 2 --raw-root /tmp/raw
```

**Operator checklist (per session)**
1. Base stopped, `interlock/base_stopped` true; arm in carry pose; wrist-camera focus mark checked.
2. Raw root on the robot's own disk (not a network or bind mount): the recorder writes images synchronously.
3. Test run first: `--limit 1` (up to 3). Check `exportable: true` and drop reasons = none, then export and
   load the test episodes (`export.py`) before bulk recording.
4. Specimen swap when prompted; the cradle under the gripper; step out of the camera view before Enter.
5. Failed episode: `r` retry (same pose), `s` skip (the schedule moves on), `a` abort (session log is kept).
   A `CollisionRisk` / `Unreachable` stops the session: note the pose, `--seed` + `--limit` re-run.
6. Count (2026-12-11): 330 pick episodes (300 train + 30 val); place (#62) is recorded the week after with
   `--task place`.

**Fixed before Friday (#216, #217):** the driver follows the 10 Hz target stream and the recorder no longer
loses timer slots; the mock keeps 96–100 % of slots. Check the drop reasons of the first episodes on the robot.

## Arm jog teleop: approach B (#207)

```bash
# robot: recording_arm (action_source:=label), cameras and interlock/base_stopped already up
python3 vla/recording/arm_jog.py --session-id fri-jog-01 --split train      # asks before the carry pose
# home: starts the mock graph itself
python3 vla/recording/arm_jog.py --mock --session-id mock-jog --raw-root /tmp/vla-jog
```

Open `http://<robot-ip>:8890`.
- **Move:** hold a jog button, or use the keyboard (W/S x, A/D y, R/F z, Q/E yaw, O/C gripper, Space = E-STOP).
- **Gamepad:** hold LB as deadman; left stick moves x/y, right stick moves z and yaw, A closes the gripper, B opens it.
- **Speeds:** fine 1 cm/s, normal 3 cm/s, coarse 5 cm/s. Each step is at most 10 mm and 5°.

Each step: FK of the measured joints → top-down IK (seeded) → #139 keep-out check → `arm/joint_targets`, and the same target as `recording/action_label`. Out of reach or a keep-out hit shows `limit: …` and sends nothing. Motion happens only while a control is held (0.3 s deadman). E-STOP on the page, or `/teleop/estop` from the base web remote, stops sending until Reset; the E-STOP person stays at the switch, because Ready and Carry run to the end. Episodes carry `collection_method: teleop_jog` in their metadata.

Flow per episode:
1. Ready (staging, gripper down).
2. Pick the class and specimen, then Start.
3. Jog down, close, lift.
4. Stop + save (or Discard).
5. Put the object back.
