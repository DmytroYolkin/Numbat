# `numbat_nav`

Nav2 + AMCL configuration, launch, and validation for **Numbat** (`#25`, ROS 2 Jazzy `1.3.14`).

## Usage

```bash
# Default Regulated Pure Pursuit (RPP) with packaged 4x4 m test map
ros2 launch numbat_nav nav2.launch.py

# Switch controller for G-09 evaluation (#73)
ros2 launch numbat_nav nav2.launch.py controller:=dwb
ros2 launch numbat_nav nav2.launch.py controller:=mppi

# Custom map (e.g. from SLAM Toolbox, NAV-02)
ros2 launch numbat_nav nav2.launch.py controller:=rpp map:=/path/to/arena.yaml
```

Via one-command bring-up:

```bash
./tools/lab_up.sh nav -- controller:=rpp
```

## Velocity & Control Chain (`DEC-004`, `G-10`, `SAF-01`)

```
controller_server / behavior_server
        │  (/cmd_vel_nav, 20 Hz, ≤ 0.3 m/s)
        ▼
velocity_smoother
        │  (/cmd_vel_smoothed, 20 Hz, ≤ 0.3 m/s)
        ▼
collision_monitor   ◄── /scan + /camera/depth/points
        │  (/cmd_vel, single wheel owner)
        ▼
LIMO Pro base driver
```

- **Linear speed cap (`SAF-01`, `G-10`)**: `0.3 m/s` enforced in every controller (`rpp`, `dwb`, `mppi`) **and** `velocity_smoother.max_velocity: [0.3, 0.0, 1.0]` (`min_velocity: [-0.3, 0.0, -1.0]`), well inside the `0.4 m/s` lab safety layer.
- **Control rate (`NAV-08`, `G-10`)**: `controller_frequency: 20.0` and `smoothing_frequency: 20.0` (`50 ms` period, `10×` faster than the `0.5 s` lab `/cmd_vel` timeout).

## Key Parameters & Rationale

| Component | Parameter | Value | Rationale |
|---|---|---|---|
| **Planner (`NAV-07`)** | `GridBased.plugin`, `use_astar` | `NavfnPlanner`, `true` | Fast shortest-path grid planning on `4 × 4 m` map at `0.025 m` resolution (`≤ 100 ms`). |
| **Footprint** | `footprint`, `footprint_padding` | `322 × 220 mm` box, `0.02 m` | Matches LIMO Pro (`config/robot.yaml`) with `2 cm` safety margin (`±0.161 × ±0.110 m`). |
| **Inflation (`NAV-07`)** | `inflation_radius`, `cost_scaling_factor` | `0.35 m`, `5.0` | Half-width `0.11 m` + padding `0.02 m` + `0.10 m` clearance = `0.23 m`; `0.35 m` keeps paths `≥ 10 cm` from walls while fitting `≥ 0.80 m` corridors. |
| **Depth Layer (`NAV-09`)** | `topic`, `min_obstacle_height`, range | `/camera/depth/points`, `0.015 m`, `0.30–3.0 m` | Marks low `≥ 18 mm` objects below the LiDAR plane within Orbbec depth range (`0.3–3.0 m`) and clears picked objects via raytracing (`VoxelLayer` local, `ObstacleLayer` global). |
| **Collision Monitor (`NAV-10`)** | `PolygonStop`, `PolygonSlowdown` | `+0.15 m` stop, `+0.35 m` slowdown (`0.5×`) | At `0.3 m/s`, `20 Hz` reaction (`0.015–0.06 m`) + braking (`~0.045 m`) = `≤ 0.105 m`; `+0.15 m` ahead of the `0.161 m` front bumper guarantees zero-contact stop from both `/scan` and `/camera/depth/points`. |
| **AMCL (`NAV-03`)** | `DifferentialMotionModel`, `min/max_particles`, `update_min_d/a` | `500–2000`, `0.05 m`, `0.05 rad` | Tight update thresholds for a small `4 × 4 m` arena and `≤ 5 cm / 3°` localisation target. |
| **RPP (`rpp.yaml`)** | `desired_linear_vel`, `lookahead_dist` | `0.3 m/s`, `0.25–0.65 m` | Smooth path tracking (`G-09` baseline) with curvature + cost velocity scaling and rotate-to-heading. |
| **DWB (`dwb.yaml`)** | `max_vel_x`, `max_speed_xy`, `sim_time` | `0.3 m/s`, `1.5 s` | Critic-weighted local window (`G-09` comparison); `vy = 0` for differential drive. |
| **MPPI (`mppi.yaml`)** | `vx_max`, `batch_size`, `time_steps` | `0.3 m/s`, `1000`, `40 @ 0.05 s` | Predictive rollout (`2.0 s` horizon) sized for Jetson Orin Nano CPU (`G-09` comparison) with `CostCritic.consider_footprint: true`. |
