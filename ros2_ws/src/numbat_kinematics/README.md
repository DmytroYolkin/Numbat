# numbat_kinematics (#134)

Forward kinematics of the myCobot 280 M5 on the LIMO. Pure Python + NumPy, no ROS node and no ML
libraries (SYS-03). It gives:

- `ArmKinematics`: chain `base_footprint → arm_base → J6 flange → TCP` from `config/robot.yaml`
  (`arm.kinematics`). The scripted expert (#140) and the IK (#138) build on it.
- `numbat_kinematics.provider:fk`: the `fk_provider` the arm driver's hardware gate requires (#17).
- `numbat_g1_check`: gate G1 on the robot (FK vs `get_coords()`, TCP vs floor grid).

## Frames and values

| Item | Value | Source |
|---|---|---|
| DH table (standard DH, mm / deg) | `arm.kinematics.dh` | Elephant Robotics myCobot 280 M5, the model behind `get_coords()` |
| Cross-check | DH vs vendor URDF ≤ 2.5 mm over random poses | `mycobot_ros2` `mycobot_280_m5_adaptive_gripper.urdf`; test `test_dh_matches_vendor_urdf…` |
| Zero pose | column vertical, flange facing arm-base +x, flange at (45.6, −63.4, 412.7) mm | DH |
| `arm.kinematics.mount` | `base_footprint → arm_base`: x, y, z (m), yaw (deg) | **TBD**: measure in #21 |
| `arm.kinematics.tcp_length_m` | flange → grasp point between the fingertips, along flange z | **TBD**: measure in #21 |

The arm frame of the scripted-collection plan (`docs/vla-scripted-collection.md` §3) is
`arm_base` moved down to the floor: `tcp_in_arm_frame()`, `polar()`.

While the mount or the TCP length is `TBD`, everything that needs them raises
`CalibrationMissing`. Nothing returns a guessed position.

## On the robot (gate G1)

The vendor `pymycobot` must own the serial port, so stop the arm driver first.

```bash
# 1. >= 10 poses spread over the workspace; press Enter at each (add --free-move to move by hand: HOLD THE ARM)
ros2 run numbat_kinematics numbat_g1_check capture --port /dev/ttyACM0 --out /group/data/g1/poses.csv

# 2. Floor points (needs mount + tcp_length_m in config/robot.yaml): CSV with
#    label,j1_deg,...,j6_deg,x_m,y_m, where x_m,y_m are tape-measured in base_footprint
#    while the fingertips touch a marked point (>= 5 points).

# 3. Compare (exit code 0 = pass; threshold 3 mm is the proposal from #137)
ros2 run numbat_kinematics numbat_g1_check compare /group/data/g1/poses.csv \
  --floor /group/data/g1/floor.csv --report /group/data/g1/report.md
```

`compare` only needs the CSV files, so it can be re-run offline on a laptop
(`PYTHONPATH=config:ros2_ws/src/numbat_kinematics python3 -m numbat_kinematics.g1_check compare …`).

## Arm driver

```bash
ros2 run numbat_arm_driver arm_driver --ros-args -p backend:=hardware -p enable_hardware_motion:=true \
  -p fk_provider:=numbat_kinematics.provider:fk -p gripper_open_value:=<#21> -p gripper_closed_value:=<#21>
```

This also needs the measured serial port and `workspace_box_m` in `config/robot.yaml` (#21).

## Tests

```bash
PYTHONPATH=config:ros2_ws/src/numbat_kinematics python3 -m pytest ros2_ws/src/numbat_kinematics/test
```

## Not covered yet

- Firmware `rx, ry, rz` (Euler) angles are not compared, only positions. The firmware's Euler
  convention is not confirmed.
- The URDF joint limits are tighter than `arm.joint_limits_deg` (for example J3 ±140°, J5 −155…+160°). Check them in #21 and
  #138 before trusting the ±165° limits near the ends.
