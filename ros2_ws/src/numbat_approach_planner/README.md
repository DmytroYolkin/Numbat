# numbat_approach_planner (#29, NAV-11)

Service `approach_pose` (`numbat_interfaces/srv/ApproachPose`): a reachable, collision-free parking pose
that puts the target inside the pick zone (context/01 §6 phase 3). Called by the coordinator; the pose
goes to Nav2 `NavigateToPose`.

```bash
ros2 run numbat_approach_planner approach_planner                       # needs arm.pick_zone_polygon_m (TBD until #21)
ros2 run numbat_approach_planner approach_planner --ros-args \
  -p pick_zone_override:="[0.25,-0.08, 0.40,-0.08, 0.40,0.08, 0.25,0.08]"   # mock runs only
ros2 service call /approach_pose numbat_interfaces/srv/ApproachPose "{target_id: 1, attempt: 0}"
```

**How.** For 36 headings around the target the robot pose is `target − R(θ)·anchor` (anchor = pick-zone
centroid), so the target is in the zone by construction. A pose is kept if the footprint grown by
`margin_m` is free (unknown cells count as blocked), no other remembered target is under the footprint,
and the pose is reachable from the robot through free space (flood fill with the inscribed radius).
Best = most clearance (capped at `clearance_cap_m`), then shortest travel. Re-park (`attempt` 1, 2) only
takes headings ≥ `min_side_change_deg` away from every earlier attempt for that target; attempts beyond
`robot.yaml navigation.max_repark_attempts` fail. The target's own cells are cleared first
(`target_clear_radius_m`), because the depth costmap layer marks the object itself.

| Input | Source |
|---|---|
| Pick zone polygon (base_footprint) | `config/robot.yaml arm.pick_zone_polygon_m` |
| Footprint | `config/robot.yaml platform.footprint_mm` (+ `footprint_x_offset_m`) |
| Max re-parks | `config/robot.yaml navigation.max_repark_attempts` |
| Grid | `map_topic` (default `map`) or `costmap_topic` (e.g. `global_costmap/costmap`) |
| Targets | `/targets` (target_memory, #28) |
| Robot pose | TF `map → base_footprint` (missing → reachability not checked, warning) |

Also publishes the chosen pose on `approach_planner/pose` (latched, for RViz).
Parameters with defaults: `margin_m` 0.10, `object_margin_m` 0.05, `other_object_radius_m` 0.06,
`clearance_cap_m` 0.30, `headings` 36, `min_side_change_deg` 90, `occupied_threshold` 65. They are
starting values for #37, which tunes them on the robot.
