# tools/capture43 — #43 bulk floor-capture lab helpers

These are the scripts used in the 2026-12-08 #43 session (see [`reports/43-capture-2-400-floor-frames.md`](../../reports/43-capture-2-400-floor-frames.md)).
They run on the Jetson from a plain folder (e.g. `/home/agilex/numbat_lab/`) that is mounted read-only into `ros2-jazzy-limo-arm:20261126` as `/lab`. The built workspace is mounted as `/ws`.
They are lab tooling, not ROS packages: there is no colcon build and nothing is imported by the stack.

| Script | What it does |
|---|---|
| `drivers_up.sh` → `drivers_inner.sh` | Starts the `numbat43-drivers` container: `limo_base` (`/dev/ttyTHS0`), DaBai with `depth_registration:=true` at 15 fps, and `web_teleop.py`. Logs go to `/home/agilex/recordings/yolo-bulk-43/drivers-<ts>/`. Stop it with `docker stop numbat43-drivers`. |
| `web_teleop.py` | Deadman web teleop on `:8888` with hold-to-drive buttons or arrow keys. Limits are `0.20 m/s` and `0.6 rad/s`, with a ramp; reversing stops first. A `0.3 s` deadman applies, and `/estop` latches an E-STOP (Space) until `/reset`. `limo_base` itself has no speed clamp. #205: `--map` shows `/map` with the robot and its trail; `--auto-topic /cmd_vel_auto` forwards Nav2 under the same caps (see `tools/capture_yolo/`); the E-STOP is also published on `/teleop/estop`. #208: `--markers targets/markers` draws the objects and stations on the map (with a list), and with `--auto-topic` a click on the map sends a Nav2 goal. |
| `rec_block.sh <split> <light> <floor> <layout> [dur] [note]` | Records one session through `tools/record_frames.sh`. It writes `session.yaml`, `nodes.txt`, `topics.txt`, `camera-params.yaml`, `bag-info.txt` and `SHA256SUMS`. Specimen lists per split come from DEC-019. |
| `qa_bag.py <session>` | Writes `qa/contact-sheet.jpg` (RGB and JET depth) and `qa/qa.json` (spacing, skew, valid depth, luminance, blur, odometry speed and distance). |
| `qa_select.py <session> [cut_s]` | Writes `qa/exclude.json` and `qa/excluded-sheet.jpg`. Reasons are `no_specimen`, `duplicate` and `t_after`, and half of the no-specimen frames are kept as background. Raw bags are never changed. |
| `auto_perimeter.py [t_limit]` | Scripted ring drive inside a 2×2 m geofence in front of the start pose. It drives forward legs only and stops on a depth obstacle `< 0.5 m`, a geofence breach, E-STOP or the time limit. Needs `≥ 0.6 m` of clear floor around the area. **Operator approval and someone at the power switch are required.** |
| `auto_drive.py [t_limit]` | Scripted near-side fan drive (an earlier version; superseded by `auto_perimeter.py`). |
| `snapshot.py` | Saves one colour and depth frame with a labelled grid and prints the median depth per cell. |
| `arm_check.py`, `arm_watch.py/.sh` | Read-only myCobot 280 state (angles, errors, power). HUPCL is cleared before the port opens. |
| `arm_lock_here.py` | Holds the arm at its current angles (checks error_info is 0 and J5 `≤ 160°`). |
| `arm_release.py` | Releases all servos, so **support the arm first**. |

All motion goes through `web_teleop.py`, so its caps, deadman and E-STOP always apply.

## #44 labelling and pilot training (run on a dev PC with a GPU)

These scripts turn the captured sessions into reviewed labels and a pilot model (see [`reports/44-label-and-split-own-frames-parent-batch-sub-issues.md`](../../reports/44-label-and-split-own-frames-parent-batch-sub-issues.md)). All outputs go under the dataset folder (`robot-captures/…`), never into git. Weights (`yolov8x-worldv2.pt`, `sam2.1_b.pt`, `yolo11n-seg.pt`) live in a folder passed as `--weights`.

| Script | What it does |
|---|---|
| `prepare_labelling.py <captures> <out>` | Runs `numbat-dataset extract` per session, applies `qa/exclude.json`, writes `manifest.json` and CVAT batches. Run it in `numbat-dev:jazzy` because it needs rosbag2. |
| `prelabel.py <out> --weights DIR` | Writes draft polygons: blob and YOLO-World proposals, SAM 2.1 masks, CLIP class or background. Output is `cvat/batch-N-prelabels-coco.json`. These are drafts only. |
| `depth_filter.py <out>` | Drops drafts whose 90th-percentile height is more than 0.14 m above the RANSAC floor plane from registered depth. |
| `review_sheets.py <out>` | Writes numbered review sheets (8 frames each) and defines the `review/edits.txt` format: `n=c` changes the class, `n=x` deletes, `a=c` accepts a candidate, `+c(x1,y1,x2,y2)` adds an object with SAM. |
| `apply_review.py <out> --weights DIR` | Applies `edits.txt` and writes `review/final.json`, `cvat/batch-N-reviewed-coco.json` (for the human pass) and the Ultralytics `yolo/` dataset split by session. |
| `train_pilot.py <out> --weights yolo11n-seg.pt` | Trains YOLO-seg into `runs/<name>/`, then scores the test split with Ultralytics val and `numbat-detection-eval` (PER-01). Use `--eval-only` to score again without training. |
