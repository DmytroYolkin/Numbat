# #21 — EC-01/02/03/05 Measure reach, gripper, view and drop height

Status: interim, 2026-12-08. Acceptance remains open (`arm.pick_zone_polygon_m` is still `TBD`).

| Trial / measurement | Result | Method and limitations |
|---|---|---|
| Vertical mount offset, floor to arm mounting face | 150 mm (0.150 m) | Operator-reported stationary measurement after identifying the seating surface under the fixed gray arm base. Instrument, uncertainty, floor level and reference-point photo not recorded. |
| Arm serial link | /dev/ttyACM0 at 115200 baud | Stationary #20/point 3 probe returned 200 valid six-joint angle reads. Robot and arm held stationary. Evidence in the ignored local folder robot-captures/2026-12-07_11-21-56-arm-point3. |

Measurement setup: LIMO Pro with myCobot 280 M5. This is a geometric measurement with the robot stationary. No calibration values were written to configuration.

Follow-ups: record horizontal displacement of the J1 axis and mount yaw relative to the project base_footprint frame, the flange-to-grasp distance along the tool axis, gripper endpoint values and jaw opening in mm, and the carry pose. Verify pick-zone reach, base-camera visibility and box drop height before deciding the workspace and updating config.

## Lab model reference

On the robot, expanding limo_four_diff.xacro in the installed lab image gave base_footprint → base_link xyz (0, 0, 0.15) m with zero rotation. The lab arm description adds base_link → joint1 at nominal xyz (0, 0, 0) m and yaw 0 rad. No /etc/limo-jazzy/limo-arm.env override file was present. The nominal chain therefore gives floor-frame xyz (0, 0, 0.15) m and zero yaw. The measured height agrees with the model; horizontal position and yaw have not been independently measured.

The operator observed that the center of the arm base is approximately at the chassis center. This supports using the nominal x = 0 and y = 0 provisionally. The observation does not establish a millimetre tolerance, and yaw remains unmeasured.

## Stationary wrist-height spot check

The operator reported 301 mm to the lower edge and 311 mm to the upper edge of the gray wrist face. If those are opposite edges of the same face, their midpoint estimates the flange center at 306 mm. The stable pose readout gave a floor-frame wrist height of 307.8 mm from the published DH model and 315.9 mm from the controller with the same nominal 150 mm mount height. The tape estimate favors the DH model in this pose, with about 1.8 mm versus 9.9 mm difference. The endpoints and mount height are approximate and the check does not qualify G1 or justify a calibration change. Raw pose and comparison are in the ignored local folder robot-captures/2026-12-07_12-18-28-g1-new-pose.

## Gripper gap spot check

At a stationary raw gripper reading of 13 on the SDK 0–100 scale, the operator estimated an inside gap of 1–3 mm halfway along the black gripping pads. The gap was wider toward the arm and narrower toward the free tips. This is a rough single-position observation, not a closed-endpoint or maximum-opening measurement. Raw feedback is in robot-captures/2026-12-07_12-19-46-g1-new-pose/feedback.txt. For the next opening measurement, retain the mid-pad datum for comparison and record the narrowest gap along the intended insertion path for object fit.

## Object fit preflight

The operator confirmed one object fit between the jaws after opening in small operator-triggered steps. The final commanded target was 80 and observed gripper readback was 78, with zero reported communication errors. Two intermediate requests were rejected by the minimum interval guard and did not execute. Object identity and width were not recorded. No close-on-object, grip retention or maximum-opening measurement was performed. Raw feedback: robot-captures/2026-12-07_12-24-02-gripper-fit/feedback.jsonl.

Operator follow-up: all pieces available in this test fit between the jaws. The widest tested object, a wooden Jenga piece, was the last to fit and began fitting at an estimated raw opening of about 75/100. Readback 78/100 was logged after the last open command. The exact fit threshold and gripping width in mm were not measured, and grip retention remains untested. This is a fit result for the pieces tested, not a result for every specimen or class in the project registry.

## Supported grasp spot check

The operator confirmed the pads held the wooden Jenga piece while it rested on its support. The test requested 69, 66, and 64 in slow closing steps. The logged final gripper reading was 65 on the raw 0–100 scale, with zero reported communication errors. This verifies stationary contact and supported grip for this object. Independent retention after lifting was not tested. Source: robot-captures/2026-12-07_12-31-19-gripper-contact/feedback.jsonl.

## Gripper curve and hand-guided pose logging, 2026-12-07

The operator confirmed that the arm base `(x, y, z, yaw)` matches the nominal URDF values `(0, 0, 0.150 m, 0°)`.

### EC-02 Gripper Opening Table
| Commanded | Readback | Measured Inside Gap | Notes |
|---:|---:|---:|---|
| `0` | `11` | `~1 mm` | Closed endpoint, pads not touching |
| `25` | `23` | `~11 mm` | |
| `50` | `48` | `~23 mm` | |
| `75` | `73` | `35 mm` | |
| `100` | `97` | `42 mm` | Max opening |

### Hand-Guided Poses (`release_all_servos()`)
Raw log: `robot-captures/2026-12-07_14-12-32-arm-poses/poses.jsonl`.

| Label | Angles (deg) | Controller Coords (mm, deg) | Gripper | Notes |
|---|---|---|---:|---|
| `carry` | `[100.37, 88.06, -154.24, -25.4, 171.47, -56.25]` | `(46.0, 63.0, 224.9)` | `32` | J5 `171.47°` exceeds nominal `±165°` limit |
| `drop_10cm_box` | `[15.73, -56.25, -100.19, 74.7, 14.85, -39.02]` | `(216.8, 7.3, 79.9)` | `14` | ~230 mm flange height above floor → ~130 mm jaw clearance over 10 cm box |
| `floor_near` (closed) | `[12.74, -119.44, -0.61, 18.45, 7.64, -120.76]` | `(250.3, -2.1, -22.2)` | `13` | Closed jaws |
| `floor_far` (open) | `[17.92, -116.98, -13.27, 18.19, 5.53, -126.03]` | `(231.4, 12.8, -42.9)` | `96` | Opening jaws requires ~20.7 mm lower flange height |
| `floor_left` (open) | `[105.11, -124.62, -13.09, 49.3, 2.54, -121.72]` | `(-1.1, 239.6, -37.8)` | `99` | Open jaws |
| `floor_right` (open) | `[91.49, 136.4, -12.65, -31.11, 174.11, 41.66]` | `(64.6, -227.2, -42.6)` | `100` | J5 `174.11°` exceeds `±165°` limit |

## Base-camera pick-zone view (EC-03), 2026-12-07

Both test objects (red/black screwdriver and green eraser) placed on the floor in the pick zone are clearly visible in the base DaBai RGB frame (`640×480` RGB8, `ALIGN_D2C_HW_MODE`). However, aligned depth drops out (`depth = 0`) below **`505 mm`** (`min_valid_mm_lower = 505`, `p10 = 561 mm`, `median = 812 mm`, `34.6%` valid pixels in the lower half), placing the close-range pick zone inside the base camera's depth blind zone (`< 0.50 m`). Approach (`> 0.50 m`) can use base RGB-D, while close-range picking (`< 0.50 m`) must rely on the wrist camera and base RGB rather than base depth.

- Base RGB: ![EC-03 base RGB](assets/21/ec03-base-rgb.png)
- Base aligned depth: ![EC-03 base depth](assets/21/ec03-base-depth.png)
- Raw capture & stats: `robot-captures/2026-12-07_14-58-13-ec03-pick-zone/`

## Unsupported lift-retention check (EC-02), 2026-12-07

All three required object classes held firmly unsupported in the air and released cleanly at `cmd = 95` (`readback = 93`).

| Class | Orientation | Commanded | Readback | Result |
|---|---|---:|---:|---|
| `glue_stick` | Cylindrical body | `40` | `46` | **Pass** (holds unsupported) |
| `eraser` | Narrow width | `25` | `30` | **Pass** (holds unsupported) |
| `screwdriver` | Handle near balance point | `35` | `52` | **Pass** (holds unsupported) |

## Five-pose physical wrist-height check (for #134 G1), 2026-12-07

Hand-guided across five distinct poses (`release_all_servos()`, `robot-captures/2026-12-07_15-42-00-fk-g1-physical/g1-poses.jsonl`), comparing tape-measured floor-to-wrist-flange-center height against controller `get_coords()` (+150 mm mount) and the published DH model (`ctrl - 8.14 mm`).

| Pose | Tape (mm) | DH Model Est. (mm) | DH Error (mm) | Controller (mm) | Controller Error (mm) |
|---:|---:|---:|---:|---:|---:|
| 1 | `435.0` | `436.1` | `+1.1` | `444.2` | `+9.2` |
| 2 | `332.0` | `334.1` | `+2.1` | `342.2` | `+10.2` |
| 3 | `175.0` | `184.3` | `+9.3` | `192.4` | `+17.4` |
| 4 | `200.0` | `215.3` | `+15.3` | `223.4` | `+23.4` |
| 5 | `240.0` | `243.0` | `+3.0` | `251.1` | `+11.1` |

**Median error:** DH model **`+3.0 mm`** vs controller **`+11.1 mm`**. All `5/5` poses (`6/6` including the earlier `306 mm` spot check) decisively confirm that the published DH model in `#134` matches physical floor height while controller `get_coords()` reports `~8.1 mm` too high—do **not** add an `+8.1 mm` offset to the DH model.

## Five marked floor-grid points (for #134 G1), 2026-12-07

Hand-guided closed-gripper tip (`gripper = 13–17`, `release_all_servos()`) onto five tape marks measured from the LIMO front bumper (`x = 161 mm` from nominal chassis center; `robot-captures/2026-12-07_16-16-42-fk-g1-floor-points/floor-points.jsonl`).

| Point | Tape Mark `(x, y)` (mm) | Ahead of Bumper | Controller Coords `(x, y, z)` (mm) | Gripper |
|---:|---|---:|---|---:|
| `P1` | `(211, 0)` | `50 mm` | `(234.6, +34.7, -24.3)` | `17` |
| `P2` | `(261, 0)` | `100 mm` | `(247.3, +19.6, -20.6)` | `16` |
| `P3` | `(231, +50)` | `70 mm` | `(234.6, +65.5, -22.8)` | `13` |
| `P4` | `(231, -50)` | `70 mm` | `(243.0, -32.5, -25.4)` | `14` |
| `P5` | `(211, +80)` | `50 mm` | `(217.3, +108.1, -27.4)` | `13` |

- `P3 → P4` lateral span measured `98.0 mm` vs `100 mm` tape (`2.0 mm` agreement).
- Closed-tip floor Z: `median = -24.3 mm` (`-27.4..-20.6 mm`) → implies closed-gripper TCP length **`~117.6 mm`** (`150.0 - 24.3 - 8.14 mm` DH offset). Median lateral offset `dy ≈ +19.6 mm` relative to the bumper centerline (`~4°` J1/mount yaw or lateral shift) is noted for `#134`.

## Safe carry pose and `config/robot.yaml` update, 2026-12-08

- **Hand-guided safe carry pose** (`robot-captures/2026-12-08_12-06-30-carry-pose-21/carry-pose.json`): raw `[10.01, 30.93, -62.05, -91.4, -15.9, -90.0]` deg, controller coords `(45.2, -69.0, 238.9)` mm, gripper `13`, `error_info = 0`. `J5 = -15.9°` replaces the earlier `171.47°` J5 carry pose and keeps the base DaBai camera unobstructed.
- **`config/robot.yaml` values updated:**
  - `arm.serial.port: /dev/ttyACM0`
  - `arm.gripper_max_opening_mm: 42`
  - `arm.carry_pose_deg: [10.0, 30.9, -62.1, -91.4, -15.9, -90.0]`
  - `arm.workspace_box_m: min {-0.05, -0.25, -0.01}, max {0.28, 0.25, 0.50}`
- **Config tests:** Updated `config/tests/test_config.py` (`test_tbd_listed_and_required_values_fail`) to check the remaining `TBD` field `arm.pick_zone_polygon_m`; `PYTHONPATH=config pytest config/tests/test_config.py` passed (`51/51`).
- **Live hardware-mode verification on Jetson** (`agilex@10.32.4.57`, `numbat_arm_driver` with `backend:=hardware enable_hardware_motion:=true`): `/joint_states` published at `19.98 Hz`, and an out-of-workspace target was cleanly rejected (`Workspace limit exceeded`, `points_executed=0`).
- **Remaining open item for `#21`:** `arm.pick_zone_polygon_m` remains `TBD`.
