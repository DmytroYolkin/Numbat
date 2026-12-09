# numbat_kinematics (#134, #138, #144)

Forward and top-down grasp inverse kinematics of the myCobot 280 M5 on the LIMO. Pure Python + NumPy, no ROS node and no ML
libraries (SYS-03). It gives:

- `ArmKinematics`: chain `base_footprint → arm_base → J6 flange → TCP` from `config/robot.yaml`
  (`arm.kinematics`). The scripted expert (#140) and the IK (#138) build on it.
- `numbat_kinematics.provider:fk`: the `fk_provider` the arm driver's hardware gate requires (#17).
- `numbat_g1_check`: gate G1 on the robot (FK vs `get_coords()`, TCP vs floor grid).
- `TopDownIK` (#138): joint targets for a top-down grasp at (x, y, z, yaw) or (r, θ, z, yaw) in the
  arm frame. `numbat_ik_check`: FK(IK(p)) round trip and reachable-area map, no robot needed.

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

## Top-down grasp IK (#138)

```python
from numbat_config import load_file
from numbat_kinematics import TopDownIK, Unreachable

ik = TopDownIK.from_robot_config(load_file("robot"))
s = ik.solve_polar(r_m=0.20, theta_rad=0.3, z_m=0.02, yaw_rad=0.5, seed_rad=current_joints)
s.joints_rad, s.branch, s.gripper_yaw_rad          # or: except Unreachable as e: e.reasons
```

- Closed form for the UR-type chain (4 branches: reach forward/back × elbow up/down; the J5 = 180°
  wrist branch is always outside the limits). Every answer is checked with FK (≤ 1 µm, ≤ 1 µrad),
  so a DH table that does not fit the closed form raises instead of returning a wrong pose.
- Rejected: joints outside `arm.joint_limits_deg`, flange below `arm.kinematics.ik.min_flange_height_m`,
  J5 origin closer than `shoulder_margin_m` to the J1 plane, elbow within `elbow_margin_deg` of
  straight/folded. A top-down pose has J5 = 0, so the J4/J6 wrist singularity cannot occur.
  An unreachable target raises `Unreachable` with one reason per branch; nothing is clipped.
- Gripper yaw: yaw and yaw + 180° are the same grasp; the IK keeps the one with
  `gripper_yaw_rad` = yaw − bearing in [−90°, +90°), so J6 stays in one range over the whole zone.
  The reference is the flange x axis (which axis the fingers close along: #140).
- `seed_rad` (the current joints) picks the closest branch, so small Cartesian steps never flip
  branches. Without a seed: forward, elbow up, smallest joints.
- No collision check with the robot body or the camera holder: that is the feasibility map (#139).

```bash
PYTHONPATH=config:ros2_ws/src/numbat_kinematics python3 -m numbat_kinematics.ik_check   --n 1000 --json /tmp/ik.json --map /tmp/reach.png
```

## Look pose (#144)

`numbat_kinematics.look.LookPlanner` gives the look-pose joints before a pick. The TCP sits
`arm.look_pose.tcp_height_m` above the target's floor point with the gripper pointing down and turned by
`gripper_yaw_deg` relative to the bearing. Use `for_map_point(robot_pose, point)` (coordinator) or
`for_arm_point(x, y, aim_error_rad=…)` (scripted expert #140, with its deliberate aiming error).
Both callers use this one function, so a demonstration and a deployed pick start from the same joints.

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
- The URDF joint limits are tighter than `arm.joint_limits_deg` (for example J3 ±140°, J5 −155…+160°). Check them in #21
  before trusting the ±165° limits near the ends. For top-down grasps J5 = 0, and J3 ±140° leaves the
  reachable floor area unchanged (#138 report).
