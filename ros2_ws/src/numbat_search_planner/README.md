# numbat_search_planner (#27, NAV-05)

Service `next_lookout` (`numbat_interfaces/srv/NextLookout`): the next pose from which the base camera
sees unseen reachable floor, nearest first; `has_lookout: false` = all reachable floor checked (→ phase 6).
Coverage is kept across deliveries and reset when the coordinator sends `reset_coverage: true` (new task).

```bash
ros2 run numbat_search_planner search_planner                         # needs perception.detection_range_m (TBD until #46)
ros2 run numbat_search_planner search_planner --ros-args -p fallback_range_m:=2.5   # mock runs only
ros2 service call /next_lookout numbat_interfaces/srv/NextLookout "{object_classes: [eraser], reset_coverage: true}"
```

**Seen floor** is marked from every processed YOLO frame (`/detections`, also empty arrays) using the robot
pose at the capture stamp: cells within `min_range … detection range`, inside ±hfov/2 and with line of
sight. No frames while YOLO is paused (phases 4–5) → nothing is marked, so coverage means "YOLO looked here".

**Next lookout:** nearest unseen reachable floor cell (path distance over free space) → robot positions on
a 0.25 m lattice that are ≥ robot radius + `margin_m` from obstacles, reachable, and see that cell (heading
pointed at it) → of the 15 nearest, the one revealing the most unseen floor. A cell no lookout can see is
marked unviewable and excluded from `coverage_ratio`.

| Input | Source |
|---|---|
| Lookout range per class (small blocks closer) | `config/models.yaml perception.detection_range_m` — smallest of the requested classes |
| Min range, horizontal FoV | `config/robot.yaml sensors.depth` (0.3 m, 67.9°) |
| Robot radius | `config/robot.yaml platform.footprint_mm` (half the width) |
| Map | `/map` (latched) |
| Robot pose | TF `map → base_footprint` |

RViz: `search_planner/coverage` (OccupancyGrid, latched: 0 seen floor, 60 unseen floor, 100 obstacle,
-1 unknown/unviewable) and `search_planner/lookout` (PoseStamped).
