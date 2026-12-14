# 7-Hour Lab Session Runbook — VLA Pick/Place + YOLO Capture & Localization

Actionable 7-hour lab session plan running **two parallel tracks** (Training Laptop GPU + Robot/Jetson Orin Nano) so VLA training, map localization verification, live pick testing, pick data collection, YOLO dataset expansion (`739 -> 2,400` frames), and bonus place recording all fit into one lab day.

All object classes, box IDs, canonical prompts, specimen splits, and `carry_pose_deg` values below come from `config/objects.yaml`, `config/specimens.yaml`, `config/robot.yaml`, and `config/arena.yaml` (`DEC-010`, `DEC-019`).

- **Robot SSH:** `agilex@10.32.4.57` (password typed interactively, never stored in files)
- **ROS domain:** `export ROS_DOMAIN_ID=2` in every robot shell
- **Web UIs:** `http://10.32.4.57:8888` (Nav2 map, YOLO targets, E-STOP) · `http://10.32.4.57:8890` (kinesthetic recorder, `/review` for episode audit)
- **Safety rules:** One serial owner on `/dev/ttyACM0` at a time (never run `recording_arm` together with `kinesthetic_rec.py`, `kinesthetic_place_rec.py`, or `live_vla_test.py`). Base and arm never move simultaneously; E-STOP operator stands at the power switch whenever the base or arm is energized. Check `df -h ~` on the robot before every recording block (stop if `< 3 GB` free; total free space is ~18 GiB).

---

## 1. Unified Model & Data Storage Layout

Keep identical directory conventions on both machines so every training, export, transfer, and robot-test script works without ad-hoc path edits.

| Artifact | Training Laptop (Windows, RTX 4070) | Robot / Jetson (`agilex@10.32.4.57`) | Notes |
|---|---|---|---|
| Raw pick episodes | `datasets/pick-raw/` | `/home/agilex/recordings/demos-raw/` | Rejected episodes archived to `demos-rejected/` |
| Exported pick dataset (1-cam wrist) | `datasets/pick-1cam/` (`train/`, `val/`) | — | LeRobot v3 export (`--cameras wrist`) |
| Exported pick dataset (2-cam) | `datasets/pick-2cam/` (`train/`, `val/`) | — | LeRobot v3 export (`--cameras base,wrist`) |
| Raw place episodes | `datasets/place-raw/` | `/home/agilex/recordings/place-raw/` | Balanced across `box_1`..`box_4` (`#62`) |
| Trained VLA checkpoints | `outputs/models/<variant>/` | — | `<variant>`: `act`, `smolvla_1cam`, `smolvla_2cam`, `xvla` |
| Exported static ONNX + TRT scripts | `outputs/trt/<variant>/` | `~/numbat_models/vla/<variant>/` | Contains `*.onnx`, `export_meta.json`, `ref_io.npz`, `build_trt_engines.sh` (+ `prompts.json` for SmolVLA) |
| VLA runtime variants on robot | — | `~/numbat_models/vla/act/`<br>`~/numbat_models/vla/smolvla_1cam/`<br>`~/numbat_models/vla/smolvla_2cam/`<br>`~/numbat_models/vla/xvla/` | Mounted into `robot_shell.sh` at the same path (`~`) |
| YOLO segmentation weights | `robot-captures/label-43-batch1/runs/yolo11n-seg-b1/weights/best.onnx` | `~/numbat_models/yolo11n-seg-b1.onnx` (future: `~/numbat_models/*.engine`) | Default `--weights` in `tools/friday/friday_up.sh` |
| YOLO capture bags + QA | `robot-captures/yolo-capture/` | `~/recordings/yolo-capture/` | Contains `SHA256SUMS` + QA output per session |
| Live VLA test logs | `robot-captures/vla-live-tests/` | `/home/agilex/recordings/vla-live-tests/` | Per-trial logs, chunk stats, outcomes |
| Localization, Nav & driver logs | `robot-captures/friday-logs/` | `~/friday-logs/` (`~/recordings/friday/` for drivers) | Auto-created by `friday_up.sh` and `drivers_up.sh` |

`datasets/`, `outputs/`, and `robot-captures/` are git-ignored on the laptop. Initialize the folders once before starting:

```powershell
# Laptop (PowerShell, repository root)
New-Item -ItemType Directory -Force datasets\pick-raw, datasets\place-raw, outputs\qa, outputs\models, outputs\trt, robot-captures\yolo-capture, robot-captures\vla-live-tests, robot-captures\friday-logs | Out-Null
```

```bash
# Robot (SSH host shell)
mkdir -p ~/numbat_models/vla/{act,smolvla_1cam,smolvla_2cam,xvla} \
         /home/agilex/recordings/{demos-raw,place-raw,vla-live-tests,yolo-capture} \
         ~/friday-logs
```

---

## 2. 7-Hour Schedule (0:00–7:00) — Parallel Tracks

| Time | Laptop GPU Track (RTX 4070) | Robot Track (`agilex@10.32.4.57`) | Gate / Milestone |
|---|---|---|---|
| **0:00–0:25** | **Step 1a:** `scp` existing `demos-raw` -> `qa_demos.py` -> `export.py` (`pick-1cam` + `pick-2cam`) -> start `act` (~10–15 min) then `smolvla_1cam` (~40–55 min) | Pre-flight: `git pull`, `df -h ~`, verify `yolo11n-seg-b1.onnx`, start `drivers_up.sh` | Training running by **0:25** (finishes inside 1.5 h budget) |
| **0:15–1:00** | *(GPU training `act` + `smolvla_1cam` in background)* | **Step 2:** `friday_up.sh nav <map.yaml>` + single-sample YOLO map localization test (`test_localization_sample.py`) & web UI check | Verified object pose on map (cm error logged) |
| **1:00–1:15** | **Step 1b:** Offline eval (`eval_offline.py`), static opset-17 ONNX export (`export_act_onnx.py`, `export_smolvla_onnx.py`), `scp` to `~/numbat_models/vla/{act,smolvla_1cam}/` | Stop `friday_up.sh`, launch wrist `usb_cam`, open `robot_shell.sh arm`, check wrist stream rate (`~28–30 Hz`) | Both ONNX bundles staged on robot |
| **1:15–2:00** | Log trial scores, inspect chunk/gripper behavior, prepare Go / Re-record decision | **Step 3:** `live_vla_test.py --dry-run`, then 4–6 live pick trials (`--backend onnx`, optional `--backend trt`) for `act` & `smolvla_1cam` | Live robot pick signal observed; Go/Re-record decided |
| **2:00–4:30** | Copy completed pick batches off robot (`scp`), run `qa_demos.py`, optionally queue `smolvla_2cam` / longer re-train on full data | **Step 4:** Apply Go / Re-record decision; record remaining pick `train` + `val` episodes with `kinesthetic_rec.py` (strict specimen splits) | Pick train + val dataset complete & verified |
| **4:30–6:00** | Copy finished YOLO bags (`scp`), verify `sha256sum -c SHA256SUMS`, track cumulative frame count (`739 -> 2,400`) | **Step 5:** Stop wrist cam, start `friday_up.sh nav`, run YOLO capture sessions (`bg`, `teleop`, `auto`) across varied layouts & lighting | `>= 2,400` total YOLO frames reached |
| **6:00–7:00** | Copy `place-raw`, `vla-live-tests`, `friday-logs`; verify checksums & `qa_demos.py`; clear verified robot recordings | **Step 6 (Bonus):** Stop `friday_up.sh`, dock at `box_1..box_4`, record balanced kinesthetic Place episodes (`kinesthetic_place_rec.py`) | Place starter dataset recorded; all data safely off robot |

> **Contingency rule:** If laptop training slips past `1:30`, begin Step 4 pick recording at `1:30` and run Step 3 live pick tests immediately after the ONNX bundles land on the robot.

---

## 3. Step-by-Step Commands

### Step 1 (0:00–0:25 launch; ~1:15 export) — Copy Pick Demos & Start Fast VLA Training

**Pre-flight on the robot (0:00–0:05):**

```bash
# Robot (SSH host shell)
cd ~/numbat
git pull --ff-only
export ROS_DOMAIN_ID=2
df -h ~
ls -d /home/agilex/recordings/demos-raw/episode-* 2>/dev/null | wc -l
```

If code changed in ROS packages since the last session, rebuild the shells once: `tools/friday/robot_shell.sh nav --build` and `tools/friday/robot_shell.sh arm --build`.

**1.1 Copy existing raw pick episodes to the training laptop:**

```powershell
# Laptop (PowerShell, repository root)
scp -r "agilex@10.32.4.57:/home/agilex/recordings/demos-raw/*" datasets\pick-raw\
```

**1.2 Run Dataset QA (`qa_demos.py`) before exporting:**

```powershell
# Laptop (PowerShell, repository root)
uv run --frozen --no-sync --project vla/env/train python vla/recording/qa_demos.py `
  --source datasets/pick-raw `
  --out-json outputs/qa/pick_qa.json `
  --out-md outputs/qa/pick_qa.md
```

Inspect `outputs/qa/pick_qa.md` immediately:
- Confirm `invalid_episodes == 0` (zero dropped frames, zero motion failures).
- Check **definite test-specimen leakage** (`cube`/`purple`, `eraser`/`pink`, `glue_stick_02`, `screwdriver_02`). Never allow `split: test` specimens into training (`DEC-019`, `G-08`).
- Check **ambiguous shorthand tags** from `kinesthetic_rec.py` (such as `glue_stick`/`small`, `screwdriver`/`small` or `big`, `cube`/`wood`): confirm physically that no `test` specimen was used during recording.

**1.3 Export split-safe LeRobot v3 datasets (1-cam wrist & 2-cam base+wrist):**

`export.py` refuses to overwrite existing directories; if re-exporting later in the session, write to a fresh folder (e.g. `datasets/pick-1cam-v2`) or remove the old export first.

```powershell
# Laptop (PowerShell, repository root) — 1-cam wrist-only (fast training & inference)
uv run --frozen --no-sync --project vla/env/train python vla/recording/export.py `
  --source datasets/pick-raw `
  --output datasets/pick-1cam `
  --split train_val `
  --cameras wrist `
  --normalize-instructions `
  --exclude-test-specimens `
  --trim-idle-rad 0.02

# Laptop (PowerShell, repository root) — 2-cam base+wrist (for later smolvla_2cam / xvla comparison)
uv run --frozen --no-sync --project vla/env/train python vla/recording/export.py `
  --source datasets/pick-raw `
  --output datasets/pick-2cam `
  --split train_val `
  --cameras base,wrist `
  --normalize-instructions `
  --exclude-test-specimens `
  --trim-idle-rad 0.02
```

- `--normalize-instructions` maps aliases such as `"pick up the cube"` to canonical `config/objects.yaml` prompts (`"pick up the small block"`, `"pick up the glue stick"`).
- `--exclude-test-specimens` enforces `DEC-019` split safety so held-out test specimens are never exported.
- `--trim-idle-rad 0.02` strips dead leading frames before arm motion starts.

**1.4 Train `act` (~10–15 min) + `smolvla_1cam` (~40–55 min) inside the 1.5 h budget:**

Both models fit comfortably in 8 GB VRAM on the RTX 4070 and finish in ~50–70 min total:

```powershell
# Laptop (PowerShell, repository root) — 1) Class-conditioned ACT (wrist-only, ~10-15 min)
uv run --frozen --no-sync --project vla/env/train python vla/train/train_models.py `
  --models act `
  --data-root datasets/pick-1cam/train `
  --val-root datasets/pick-1cam/val `
  --repo-id numbat/local-demonstrations-train `
  --output-dir outputs/models `
  --steps 1500 `
  --batch-size 16 `
  --cameras wrist `
  --device cuda

# Laptop (PowerShell, repository root) — 2) SmolVLA 1-cam bf16 LoRA (r=16, ~40-55 min)
# Use --batch-size 8 (safe default on 8 GB VRAM) or 16 if VRAM headroom allows; 1500-2000 steps.
uv run --frozen --no-sync --project vla/env/train python vla/train/train_models.py `
  --models smolvla_1cam `
  --data-root datasets/pick-1cam/train `
  --val-root datasets/pick-1cam/val `
  --repo-id numbat/local-demonstrations-train `
  --output-dir outputs/models `
  --steps 1500 `
  --batch-size 8 `
  --device cuda
```

*(Quick 1-minute offline sanity check before exporting to the robot, if `datasets/pick-1cam/val` has episodes:)*

```powershell
# Laptop (PowerShell, repository root)
uv run --frozen --no-sync --project vla/env/train python vla/train/eval_offline.py `
  --checkpoint outputs/models/act/lerobot_run/checkpoints/last/pretrained_model `
  --data-root datasets/pick-1cam/val `
  --out outputs/models/act/eval_val --device cuda

uv run --frozen --no-sync --project vla/env/train python vla/train/eval_offline.py `
  --checkpoint outputs/models/smolvla_1cam/merged_policy `
  --data-root datasets/pick-1cam/val `
  --out outputs/models/smolvla_1cam/eval_val --device cuda
```

Confirm `finite_all: True`, falling training loss in `outputs/models/<variant>/train_summary.json`, and sane gripper binary accuracy before deploying.

**1.5 Export static opset-17 ONNX bundles & copy to robot (1:00–1:15):**

```powershell
# Laptop (PowerShell, repository root) — Export ACT static ONNX + build_trt_engines.sh
uv run --frozen --no-sync --project vla/env/train python vla/env/export_act_onnx.py `
  --checkpoint outputs/models/act/lerobot_run/checkpoints/last/pretrained_model `
  --out outputs/trt/act `
  --objects-yaml config/objects.yaml

# Laptop (PowerShell, repository root) — Export SmolVLA 1-cam fast-prefix static ONNX + prompts.json
uv run --frozen --no-sync --project vla/env/train python vla/env/export_smolvla_onnx.py `
  --checkpoint outputs/models/smolvla_1cam/merged_policy `
  --out outputs/trt/smolvla_1cam `
  --cameras wrist `
  --empty-cameras 0 `
  --objects-yaml config/objects.yaml

# Laptop (PowerShell, repository root) — Copy both model directories to the robot
scp -r outputs\trt\act\* agilex@10.32.4.57:numbat_models/vla/act/
scp -r outputs\trt\smolvla_1cam\* agilex@10.32.4.57:numbat_models/vla/smolvla_1cam/
```

---

### Step 2 (0:15–1:00, Parallel on Robot) — Single-Sample YOLO + Map Localization Test

Run this on the robot while `act` and `smolvla_1cam` train on the laptop GPU.

**2.1 Ensure YOLO ONNX weights are on the robot (skip if already present):**

```powershell
# Laptop (PowerShell, repository root)
scp robot-captures\label-43-batch1\runs\yolo11n-seg-b1\weights\best.onnx agilex@10.32.4.57:numbat_models/yolo11n-seg-b1.onnx
```

**2.2 Start drivers and check sensor streams:**

```bash
# Robot terminal 1 (host shell)
cd ~/numbat && export ROS_DOMAIN_ID=2
tools/friday/drivers_up.sh          # set LIDAR_DEV=/dev/ttyUSB1 if LiDAR is on ttyUSB1

# Open nav container and verify streams (~50 Hz odom, 6-12 Hz scan, ~15 Hz RGB + depth)
tools/friday/robot_shell.sh nav
ros2 topic hz /odom
ros2 topic hz /limo_cobot_3363/scan
ros2 topic hz /camera/color/image_raw
ros2 topic hz /camera/depth/points
```

**2.3 Bring up Nav2 + YOLO target memory on the saved map:**

Place the robot on its start mark (or match `--initial-pose` to the saved map origin / `home` station in `config/arena.yaml`). Use the saved map from the arena (`ros2_ws/src/numbat_nav/maps/arena_2026-12-11.yaml` or today's map).

```bash
# Robot terminal 1 (inside robot_shell.sh nav)
tools/friday/friday_up.sh nav ros2_ws/src/numbat_nav/maps/arena_2026-12-11.yaml \
  --initial-pose 0,0,0 \
  --laser "0.10 0.0 0.16 0.0" \
  --camera "0.10 0.0 0.174 0.0 -0.038 0.0"
```

*(Replace `--laser` and `--camera` if mount measurements changed; default `--weights` is `~/numbat_models/yolo11n-seg-b1.onnx`.)*

**2.4 Run the single-sample localization probe:**

1. Place **1 known object** (`glue_stick` or `small_block`) on a tape-measured `(X, Y)` coordinate in the `map` frame, in clear view of the base DaBai camera (`0.5–1.5 m` in front of the robot; depth is blind below `0.3 m` per `config/robot.yaml`).
2. Open a second SSH terminal into `robot_shell.sh nav` and run `test_localization_sample.py`:

```bash
# Robot terminal 2 (SSH host -> nav container)
cd ~/numbat && export ROS_DOMAIN_ID=2
tools/friday/robot_shell.sh nav

# Replace X,Y with tape-measured map coordinates in metres (e.g. 1.25,-0.10)
python3 tools/friday/test_localization_sample.py --class glue_stick --true-xy X,Y --timeout 20

# Optional second check with small_block
python3 tools/friday/test_localization_sample.py --class small_block --true-xy X,Y --timeout 20
```

3. Open **`http://10.32.4.57:8888`** on the laptop browser and verify:
   - Robot pose arrow aligns with the physical walls on the map.
   - Object marker appears in the right class colour near `(X, Y)` and promotes from faded (candidate) to solid (confirmed) in the target table below the map.
   - Record measured `(x, y)` vs tape `(X, Y)` and Euclidean error (cm). If error is systematically shifted along `x`/`y`, note the offset to tune `--camera` extrinsics later.

---

### Step 3 (1:15–2:00) — Live VLA Pick Test on Robot

Once `outputs/trt/act/` and `outputs/trt/smolvla_1cam/` have been copied to `~/numbat_models/vla/{act,smolvla_1cam}/`:

**3.1 Stop navigation & start the wrist camera:**

Press **Ctrl-C** in the `friday_up.sh` terminal (the `numbat-drivers` container stays running so `/camera/color/image_raw` remains alive, while Nav2 and wheel commands are stopped).

```bash
# Robot terminal 1 (inside robot_shell.sh nav) — launch wrist camera
ros2 run usb_cam usb_cam_node_exe --ros-args -r __ns:=/wrist_camera -p pixel_format:=mjpeg2rgb \
  -p image_width:=640 -p image_height:=480 -p framerate:=30.0 \
  -p video_device:=/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0
```

In another `robot_shell.sh nav` terminal, confirm `/wrist_camera/image_raw` runs at `~28–30 Hz`:

```bash
ros2 topic hz /wrist_camera/image_raw
```

**3.2 Run mandatory `--dry-run` safety check first:**

Verify zero `recording_arm` or `kinesthetic_rec.py` process is running, place E-STOP hand at the arm power switch, and open `robot_shell.sh arm`:

```bash
# Robot terminal 2 (SSH host -> arm container)
cd ~/numbat && export ROS_DOMAIN_ID=2
tools/friday/robot_shell.sh arm

# Safety dry-run (loads model, reads camera + joints, predicts chunk, checks limits — NO arm motion)
python3 vla/policy/live_vla_test.py --variant act --class glue_stick --dry-run
python3 vla/policy/live_vla_test.py --variant smolvla_1cam --class glue_stick --dry-run
```

Only proceed to live motion when both dry-runs report finite joint/gripper targets inside `config/robot.yaml` joint limits and reasonable first-step deltas from `carry_pose_deg` (`[9.9, -15, -56, -10, 4, -126.7]`).

**3.3 Run 4–6 live pick trials (`--backend onnx` for instant testing):**

Use `--backend onnx` first to avoid waiting for TensorRT compilation during the initial sanity check. Run 2–3 trials on `glue_stick` and 2–3 trials on `small_block` (use `train`/`val` specimens only; keep `test` specimens untouched):

```bash
# Robot terminal 2 (inside robot_shell.sh arm) — instant ONNX live trials
python3 vla/policy/live_vla_test.py --variant act --class glue_stick --backend onnx
python3 vla/policy/live_vla_test.py --variant act --class small_block --backend onnx
python3 vla/policy/live_vla_test.py --variant smolvla_1cam --class glue_stick --backend onnx
python3 vla/policy/live_vla_test.py --variant smolvla_1cam --class small_block --backend onnx
```

**3.4 Optional TensorRT build & trials (`--backend trt`):**

If ONNX trials show valid reach/grasp behavior and you want Jetson TensorRT 8.5 latency (~1–3 min build for ACT; ~5–12 min for SmolVLA Hybrid), compile engines on the **Jetson host** (outside Docker, where `/usr/src/tensorrt/bin/trtexec` resides), then run with `--backend trt`:

```bash
# Robot host shell (outside Docker)
cd ~/numbat_models/vla/act && bash build_trt_engines.sh
cd ~/numbat_models/vla/smolvla_1cam && bash build_trt_engines.sh hybrid
```

```bash
# Robot terminal 2 (inside robot_shell.sh arm)
python3 vla/policy/live_vla_test.py --variant act --class glue_stick --backend trt
python3 vla/policy/live_vla_test.py --variant smolvla_1cam --class glue_stick --backend trt
```

Logs are saved under `/home/agilex/recordings/vla-live-tests/`. Score every trial on **Reach / Grasp / Lift / Carry**.

---

### Step 4 (2:00–4:30) — Go / Re-record Decision & Pick Data Collection

**4.1 Go / Re-record diagnostic matrix:**

| Observed Behavior (Live Test + `qa_demos.py` + `/review`) | Likely Root Cause | Decision |
|---|---|---|
| Arm moves toward target, lowers cleanly, grasps on train-like poses, occasionally misses shifted poses or misses under-represented class | Insufficient pose/class coverage (normal for small starter dataset) | **GO — Keep existing demos & continue recording** remaining train + val episodes across full pick zone & yaws |
| Arm freezes at start or drifts slowly before moving | Long idle prefix in raw episodes or too few training steps | **GO — Keep demos**, verify `--trim-idle-rad 0.02` in `export.py` and train longer (`3000` steps) |
| Wrist camera blurry, glare-clipped, or holder rotated/bumped between sessions | Optical shift / focus drift breaks visual features | **RE-RECORD affected batch** after locking focus mark & wrist mount |
| Operator hand frequently covers the object/gripper in wrist frames | Policy learned to follow the operator's hand instead of the object | **RE-RECORD cleanly** (guide from upper arm/elbow behind the wrist camera; never put fingers in front of lens) |
| Arm starts from wrong pose or skips clean return to `carry_pose_deg` (`[9.9, -15, -56, -10, 4, -126.7]`) | State distribution mismatch at episode start/done | **Archive bad episodes** via `/review` -> `demos-rejected/` and re-record with consistent `Carry` -> `START` -> `Close & Return` flow |
| Gripper closes high in mid-air or opens prematurely during lift | Inconsistent `Close & Return` trigger timing in demos | **Archive bad episodes** via `/review` and re-record pausing 0.3 s around the object before triggering `Close & Return` |
| `qa_demos.py` flags `test` specimens (`cube/purple`, `eraser/pink`, `glue_stick_02`, `screwdriver_02`) in `train`/`val` | Split contamination (`DEC-019` / `G-08`) | **Quarantine / archive contaminated episodes** immediately; physically bag `test` specimens out of reach |

**4.2 Strict specimen split reference (`config/specimens.yaml`, `DEC-019`):**

| Class (`config/objects.yaml`) | Canonical Pick Prompt | `train` Specimens | `val` Specimens | Held-Out `test` (**DO NOT RECORD IN PICK TRAIN/VAL**) |
|---|---|---|---|---|
| `screwdriver` | `pick up the screwdriver` | `screwdriver_01` (small), `screwdriver_04` (big) | `screwdriver_03` (small) | `screwdriver_02` (big) |
| `eraser` | `pick up the eraser` | `eraser_01` (green), `eraser_04` (green) | `eraser_02` (purple) | `eraser_03` (pink) |
| `glue_stick` | `pick up the glue stick` | `glue_stick_01` (big BISON), `glue_stick_04` (small) | `glue_stick_03` (big BISON) | `glue_stick_02` (small) |
| `small_block` | `pick up the small block` | `small_block_01` (wood), `small_block_02` (green), `small_block_05` (wood) | `small_block_03` (cyan) | `small_block_04` (purple), `small_block_06` (wood) |

> **Important prompt & shorthand rules:**
> - Always keep class-level prompts (`"pick up the glue stick"`, `"pick up the small block"`, `"pick up the screwdriver"`, `"pick up the eraser"`) — never encode specimen colour/size in prompts. `export.py --normalize-instructions` automatically normalizes `kinesthetic_rec.py`'s `cube` tag to `"pick up the small block"`.
> - Keep `test` specimens physically sealed in a separate bag so `kinesthetic_rec.py` shorthands (`glue_stick`/`small`, `screwdriver`/`small`, `cube`/`wood`) can never accidentally pull a `test` specimen.

**4.3 Record remaining pick episodes (`kinesthetic_rec.py`):**

Keep `drivers_up.sh` and wrist `usb_cam` running from Step 3 (base stationary, on charger if possible).

```bash
# Robot terminal 2 (inside robot_shell.sh arm)
python3 vla/recording/kinesthetic_rec.py --session-id pick-s02 --port 8890
```

- Open **`http://10.32.4.57:8890`** on the laptop/tablet to run the 2-button flow (`1. START` -> hand-guide from behind wrist camera -> `2. Close & Return` to `carry_pose_deg`).
- Spot-check frames every ~15–20 episodes at **`http://10.32.4.57:8890/review`** and archive any flawed episode immediately.
- Rotate object positions across the pick zone, vary object yaw, and mix in distractor episodes (`distractor` toggle) across both `train` and `val` splits.

**4.4 Parallel laptop offload & space check (every ~50 episodes):**

```bash
# Robot host shell — stop recording if free space drops below 3 GB
df -h ~
```

```powershell
# Laptop (PowerShell, repository root) — incremental copy of newly recorded episodes
scp -r "agilex@10.32.4.57:/home/agilex/recordings/demos-raw/*" datasets\pick-raw\
uv run --frozen --no-sync --project vla/env/train python vla/recording/qa_demos.py `
  --source datasets/pick-raw `
  --out-json outputs/qa/pick_qa.json `
  --out-md outputs/qa/pick_qa.md
```

Once pick collection finishes, you can optionally queue a longer laptop GPU run (`smolvla_1cam`, `smolvla_2cam`, `act`) in the background while the robot switches to YOLO capture in Step 5.

---

### Step 5 (4:30–6:00) — YOLO Object Detection Data Collection (`#43` / `#205`)

**Goal:** Close the YOLO dataset gap from **739 -> 2,400 frames** (+~1,660 frames). At the `1 Hz` perception bag rate, 6–8 short sessions (6–10 min each, ~60–75 min active capture) yield ~1,800–2,400 kept frames after QA.

**5.1 Switch robot from VLA recording to Nav2 + YOLO capture:**

1. Stop `kinesthetic_rec.py` (park arm cleanly in `carry_pose_deg` first) and stop wrist `usb_cam` (`Ctrl-C`).
2. Start `friday_up.sh nav` in terminal 1 (`robot_shell.sh nav`) with the saved arena map:

```bash
# Robot terminal 1 (inside robot_shell.sh nav)
tools/friday/friday_up.sh nav ros2_ws/src/numbat_nav/maps/arena_2026-12-11.yaml \
  --initial-pose 0,0,0 \
  --laser "0.10 0.0 0.16 0.0" \
  --camera "0.10 0.0 0.174 0.0 -0.038 0.0"
```

3. Keep **`http://10.32.4.57:8888`** open on the laptop for manual teleop driving, live map trail, and latched **E-STOP** (Space / STOP button).

**5.2 Run balanced YOLO capture sessions (`tools/capture_yolo/capture_yolo.py`):**

Rules from `tools/capture_yolo/README.md`:
- **Empty floor (`--split bg`):** 1–2 sessions with boxes/cardboard walls in view and **zero target objects** to crush false positives.
- **All 4 classes & all colours:** include `screwdriver`, `eraser`, `glue_stick`, and `small_block` (`overlap <= 25%`), placed near walls, corners, and open floor, rotated between layouts.
- **Strict split/layout isolation:** one split per layout tag (`--layout`), never reuse a layout across splits, and put held-out `test` specimens **only** in `--split test`.
- **Varied lighting & viewpoints:** mix `--mode teleop` (close-ups `0.3–1.0 m`, corners, box-adjacent angles) and `--mode auto` (full-arena coverage inside `config/arena.yaml` `floor_polygon_m`), varying `--light` (`bright`, `dim`, `directional`).

```bash
# Robot terminal 2 (inside robot_shell.sh nav)
C=tools/capture_yolo/capture_yolo.py

# 1) Empty floor / background (zero target objects)
python3 $C start --split bg    --layout BG1 --minutes 6  --mode teleop --light bright
# wait for completion or stop early; monitor with:
python3 $C status

# 2) Train — teleop close-ups & corners (all 4 classes, train specimens)
python3 $C start --split train --layout S1  --minutes 10 --mode teleop --light bright

# 3) Train — auto arena sweeps (new object placement & lighting per session)
python3 $C start --split train --layout S2  --minutes 10 --mode auto   --light dim
python3 $C start --split train --layout S3  --minutes 10 --mode auto   --light directional
python3 $C start --split train --layout S4  --minutes 10 --mode teleop --light dim

# 4) Val — held-out val specimens, new layout
python3 $C start --split val   --layout S5  --minutes 8  --mode teleop --light bright

# 5) Test — held-out test specimens only, new layout
python3 $C start --split test  --layout S6  --minutes 8  --mode teleop --light dim

# Useful controls at any time:
python3 $C status    # active session + last 5 sessions with kept frame counts
python3 $C stop      # stop current session cleanly (SHA256SUMS + QA still run)
```

Check `python3 $C status` after each session to sum kept frames (`739 + new kept frames >= 2,400`).

**5.3 Copy YOLO capture bags to the laptop & verify checksums:**

```powershell
# Laptop (PowerShell, repository root)
scp -r "agilex@10.32.4.57:/home/agilex/recordings/yolo-capture/*" robot-captures\yolo-capture\
```

```bash
# Laptop (Git Bash, repository root) — verify every copied session before deleting from robot
for d in robot-captures/yolo-capture/*/; do
  [ -f "$d/SHA256SUMS" ] && (cd "$d" && sha256sum -c SHA256SUMS)
done
```

---

### Step 6 (6:00–7:00, Bonus Time) — Kinesthetic Place Data Collection (`#62`) & Hand-off

**6.1 Switch robot back to manipulation mode (base stopped):**

1. Press **Ctrl-C** on `friday_up.sh` (`numbat-drivers` remains up).
2. Restart wrist `usb_cam` in terminal 1 (`robot_shell.sh nav`):

```bash
# Robot terminal 1 (inside robot_shell.sh nav)
ros2 run usb_cam usb_cam_node_exe --ros-args -r __ns:=/wrist_camera -p pixel_format:=mjpeg2rgb \
  -p image_width:=640 -p image_height:=480 -p framerate:=30.0 \
  -p video_device:=/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0
```

3. Dock the robot cleanly in front of the active collection box (`box_1`..`box_4`) at the realistic docking gap, keeping the base stationary and powered off/interlocked.

**6.2 Record balanced Place episodes (`vla/recording/kinesthetic_place_rec.py`):**

Class-to-box mapping (`config/objects.yaml`):

| Box | Class | Canonical Place Instruction | Target Starter Count (in 45 min) |
|---|---|---|---|
| `box_1` | `screwdriver` | `put the screwdriver in box 1` | 10–12 `train` + 2 `val` |
| `box_2` | `eraser` | `put the eraser in box 2` | 10–12 `train` + 2 `val` |
| `box_3` | `glue_stick` | `put the glue stick in box 3` | 10–12 `train` + 2 `val` |
| `box_4` | `small_block` | `put the small block in box 4` | 10–12 `train` + 2 `val` |

Launch the kinesthetic place recorder inside `robot_shell.sh arm` (writes to `/home/agilex/recordings/place-raw/`):

```bash
# Robot terminal 2 (SSH host -> arm container)
cd ~/numbat && export ROS_DOMAIN_ID=2
tools/friday/robot_shell.sh arm

# Inspect optional flags if needed, then launch
python3 vla/recording/kinesthetic_place_rec.py --help
python3 vla/recording/kinesthetic_place_rec.py
```

Recording discipline per episode:
- Hand the object into the open gripper **before** starting the episode and remove your hand completely from both camera views.
- Start from `carry_pose_deg`, guide smoothly over the box interior (avoiding rim collisions, especially with the 196 mm screwdriver into the `195 x 142 x 80 mm` box), open gripper above the drop zone, and retreat cleanly.
- Keep `train` and `val` specimens separated per the Step 4.2 table (`test` specimens untouched).

---

## 4. End-of-Session Hand-off Checklist (6:45–7:00)

**4.1 Copy all remaining datasets and logs off the robot:**

```powershell
# Laptop (PowerShell, repository root)
scp -r "agilex@10.32.4.57:/home/agilex/recordings/demos-raw/*"       datasets\pick-raw\
scp -r "agilex@10.32.4.57:/home/agilex/recordings/place-raw/*"       datasets\place-raw\
scp -r "agilex@10.32.4.57:/home/agilex/recordings/vla-live-tests/*"  robot-captures\vla-live-tests\
scp -r "agilex@10.32.4.57:/home/agilex/recordings/yolo-capture/*"    robot-captures\yolo-capture\
scp -r "agilex@10.32.4.57:~/friday-logs/*"                           robot-captures\friday-logs\
```

**4.2 Verify integrity before deleting anything on the robot:**

```powershell
# Laptop (PowerShell, repository root) — verify pick episodes & count place episodes
uv run --frozen --no-sync --project vla/env/train python vla/recording/qa_demos.py `
  --source datasets/pick-raw `
  --out-json outputs/qa/pick_qa_final.json `
  --out-md outputs/qa/pick_qa_final.md

(Get-ChildItem -Directory datasets\place-raw\episode-*).Count
```

```bash
# Laptop (Git Bash, repository root) — verify every YOLO capture session checksum
for d in robot-captures/yolo-capture/*/; do
  [ -f "$d/SHA256SUMS" ] && (cd "$d" && sha256sum -c SHA256SUMS)
done
```

**4.3 Free verified robot disk space & physical close-out:**

Only delete session folders on the robot **after** the QA report and `sha256sum -c` checks above pass with zero errors:

```bash
# Robot (SSH host shell) — remove verified recordings to restore disk headroom
rm -rf ~/recordings/yolo-capture/<verified_session_folder>
rm -rf /home/agilex/recordings/demos-raw/<verified_episode_folder>
df -h ~
```

Final lab checks:
- [ ] All pick episodes, place episodes, YOLO bags, live VLA test logs, and `friday-logs` verified on the laptop (and backed up to external SSD/USB if available).
- [ ] Robot arm parked safely; wrist-camera focus mark and mount untouched; photo taken of arena + box alignment.
- [ ] Robot base & arm powered off and batteries placed on the charger.
- [ ] Session counts logged below for the issue report (only small text/config/report files committed to git; never commit `datasets/`, `outputs/`, or `robot-captures/`).

---

## 5. Session Log Sheet (Fill In During Lab)

| Metric | Target | Actual |
|---|---|---|
| Existing pick episodes copied (`demos-raw`) | — | |
| Fast training finished (`act` + `smolvla_1cam`) | `<= 1.5 h` | |
| Single-sample YOLO map localization (`class`, error cm) | `<= 5 cm` | |
| Live VLA test (`act` ONNX/TRT: Reach / Grasp / Lift) | 4–6 trials | |
| Live VLA test (`smolvla_1cam` ONNX/TRT: Reach / Grasp / Lift) | 4–6 trials | |
| Go / Re-record decision | Go or Re-record | |
| Total clean pick episodes at end (`train` / `val`) | Full target | |
| YOLO total frames (`739 + new kept`) | `>= 2,400` | |
| Place episodes recorded (`box_1 / box_2 / box_3 / box_4`) | Balanced starter | |
| Robot free disk at close (`df -h ~`) | `>= 5 GB` | |
