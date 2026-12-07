# #135 — Pilot floor-frame capture on the robot (record_frames.sh, RGB-D alignment)

| Field | Value |
|---|---|
| Issue | #135 |
| PR | TBD (paired with extractor fix PR #149) |
| Author(s) | Nazar, Dmytro Yolkin |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** PER-01, DEL-06, R-10, §9.1 — prove `tools/record_frames.sh` + `numbat-dataset extract` on a 5–10 min moving robot floor capture (`≤ 0.3 m/s`, objects at `0.3–2 m`, `pilot-*` excluded from training): frames kept, dropped pairs, min/p50 spacing, `≥ 3` physical edge alignments (px), MB/min, `/group/bags` free space (GB) → minutes per session, and go/no-go for `#43`.
**Result:** pass (conditional GO for `#43`) — `219/219` moving RGB-D pairs extracted (`0` unpaired in bag; `1.000 s` min / `1.004 s` p50 spacing; `19.974 ms` max skew), `27.9 MiB/min` (`29.3 MB/min`), max driving speed `0.284 m/s` (`≤ 0.3 m/s`), moving edge alignment `-0.8 px` and `+1.8 px` at `1.1–1.5 m` (`+16.9 px` close-range `0.51 m` IR shadow), `18 GiB` free under `/home/agilex/recordings/pilot-yolo-moving/` (`/group/bags` absent).

### What we did
- Verified live storage on `agilex@10.32.4.57` (`/group` and `/group/bags` absent; `/dev/nvme0n1p1` has `18 GiB` free; created `/home/agilex/recordings/pilot-yolo-moving/`).
- Ran a `14.17 s` stationary persistence & registration check (`2026-12-07_12-59-27-stationary-check`, `6.0 MiB`, `9/9` frames extracted with PR #149, confirming `ALIGN_D2C_HW_MODE`).
- Because no physical 2.4 GHz RC transmitter was on hand and `ros2-jazzy-limo-arm:20261126` lacks `joy`/`teleop_twist_keyboard`, launched `limo_base` (`/dev/ttyTHS0`, publishing `/odom`) with a deadman-safe web teleop (`http://10.32.4.57:8888`, hard-capped at `±0.25 m/s`) alongside `orbbec_camera` (`dabai.launch.py`, `depth_registration:=true`, `15 fps`) and `tools/record_frames.sh --duration 300`.
- Extracted the moving bag (`2026-12-07_13-12-24-pilot-floor`) with PR #149 (`numbat_perception extract`, `--color-topic /capture/color/image_raw --depth-topic /capture/depth/image_raw --max-pair-skew-ms 20 --depth-is-aligned`) and computed spacing, skew, `/odom` velocity, data rate, and 3 moving physical edge overlays in `numbat-dev:jazzy`.

### Trials

| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1–2 | Temporary tmpfs diagnostic shell + `dabai.launch.py depth_registration:=true` | No bag | Wrapper could not exec preset from `noexec` tmpfs. |
| 3–5 | Stationary preflight (`2026-12-07_11-31-39-pilot-yolo-stationary`) + PR #149 extractor | `9/9` pairs over `9.229 s`, `4.02 MB` (`26.1 MB/min`), `min=1.0001 s`, `p50=1.0040 s`, `max skew=18.668 ms` | Stock extractor failed on exact stamp match; filed `#148` / PR `#149`. |
| 6 | Stationary 3-object edge check (`2026-12-07_12-39-43-pilot-yolo-stationary`) | `9/9` pairs over `13.636 s`, `5.7 MiB` (`~26.5 MB/min`), `max skew=18.763 ms`; offsets `+1.6 px` (1.83 m), `+0.3 px` (1.83 m), `-3.3 px` (1.60 m) | Passed stationary preflight (`max 3.3 px`). |
| 7 | Stationary persistence check to `/home/agilex/recordings/pilot-yolo-moving/2026-12-07_12-59-27-stationary-check` (`--user 1000:1000`) | `9/9` pairs over `14.17 s`, `6.0 MiB` (`25.4 MiB/min`), `9/9` extracted by PR #149 | Confirmed writable persistent path and `ALIGN_D2C_HW_MODE`. |
| 8 | **Moving 5-min floor capture** (`2026-12-07_13-12-24-pilot-floor`, `limo_base` + web teleop `≤0.25 m/s` + `dabai.launch.py depth_registration:=true`) | `219/219` kept (`0` unpaired in bag; node `unmatched=1129`, `not_due=2883`, `pairs_out=224` over `303.5 s`); `139.06 MiB` (`145,816,544 B`) over `298.78 s` = **`27.93 MiB/min`** (`29.28 MB/min`); spacing `min=1.0000 s`, `p50=1.0040 s`, `p95=4.8841 s`, `max=6.7522 s`; skew `min=0.063 ms`, `p50=12.370 ms`, `max=19.974 ms`; `/odom` `max |vx|=0.284 m/s`, `p50 moving=0.217 m/s`, `32.22 m` driven | Speed stayed `≤ 0.3 m/s` throughout. Occasional `>1 s` gaps occur when frame skew exceeds `20 ms` (`unmatched=1129`). |

#### Moving RGB-to-Depth Edge Alignment (Trial 8)
| Edge (moving frame) | Robot motion at frame | Foreground depth | Depth minus RGB offset | Overlay |
|---|---|---:|---:|---|
| Cardboard arena left edge (`frame43`) | `vx = +0.232 m/s` | `1.485 m` | **`-0.77 px`** | [frame43 overlay](assets/135/overlay-frame43-cardboard-left-edge.png) |
| Glue stick right edge (`frame159`) | `vx = +0.217 m/s` | `1.088 m` | **`+1.77 px`** | [frame159 overlay](assets/135/overlay-frame159-glue-stick-right.png) |
| Table leg left edge (`frame218`) | `wz = -0.584 rad/s` | `0.505 m` | **`+16.94 px`** | [frame218 overlay](assets/135/overlay-frame218-table-leg-left.png) |

Method: same as stationary check (median horizontal RGB gradient vs 50% valid-foreground depth contour). At `1.09–1.49 m` while driving (`vx ≈ 0.22–0.23 m/s`), alignment is **`-0.8 px` to `+1.8 px`** (pass). At `0.505 m` (`frame218`), the DaBai DC1 structured-light IR baseline casts a ~17 px depth shadow (`depth = 0`) on the left edge of the close obstacle; this is a sensor-geometry occlusion effect rather than a registration failure.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Stock `numbat-dataset extract` rejected all bags (`0` pairs) | Exact stamp match required; DaBai color/depth stamps differ by up to `~20 ms` | Fixed in `#148` / PR `#149` (`--color-topic`, `--depth-topic`, `--max-pair-skew-ms 20`). |
| Initial bind-mount write failed (`Permission denied`) | Container ran as `root` with `--cap-drop ALL` (`DAC_OVERRIDE` dropped) against `uid=1000` dir | Passed `--user 1000:1000 --group-add 20 --group-add 44 --group-add 46`. |
| `/group/bags` missing on host | Host volume not provisioned | Used persistent `/home/agilex/recordings/pilot-yolo-moving/` (`18 GiB` free). |
| No physical RC transmitter + no `joy`/`teleop_twist_keyboard` in lab image | Lab image omits teleop packages | Launched `limo_base` + deadman-safe web teleop (`≤ 0.25 m/s` cap) on port `8888`. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID |
|---|---|---|---|
| Persistent storage in `/home/agilex/recordings/pilot-yolo-moving/` | `/group/bags` (missing), `/tmp` (non-persistent) | `/group` absent; `/dev/nvme0n1p1` has `18 GiB` free (~`640` min theoretical at `27.9 MiB/min`, or `>180` min keeping `>12 GiB` free). | — |
| `limo_base` + `≤ 0.25 m/s` web teleop for moving pilot | Physical RC (unavailable), `joy` (not in image) | Verified `≤ 0.3 m/s` (`max 0.284 m/s`) via recorded `/odom` (`14,924` msgs). | — |
| **Conditional GO for `#43`** | No-go | Capture, extraction, spacing, and alignment pass; requires `depth_registration:=true`, PR `#149` merged, and provisioned bag path. | — |

### Adjustments
- Bulk capture (`#43`, `docs/capture-protocol.md`): must explicitly pass `depth_registration:=true` (default lab wrapper has it off), extract with PR `#149` (`--max-pair-skew-ms 20 --depth-is-aligned`), and provision `/group/bags` or set `NUMBAT_BAG_DIR` before bulk sessions. Keep `pilot-*` frames strictly out of training exports.

### Evidence
- Overlays (moving):
  ![frame43 cardboard left edge](assets/135/overlay-frame43-cardboard-left-edge.png)
  ![frame159 glue stick right edge](assets/135/overlay-frame159-glue-stick-right.png)
  ![frame218 table leg left edge](assets/135/overlay-frame218-table-leg-left.png)
- Robot bag & logs: `/home/agilex/recordings/pilot-yolo-moving/2026-12-07_13-12-24-pilot-floor` (and stationary check `2026-12-07_12-59-27-stationary-check`).
- Local excluded raw captures: `robot-captures/2026-12-07_13-12-24-pilot-floor/` (bag, `extracted/`, `analysis-summary.json`, `edge-results.json`, `contact-sheet.png`, overlays) and `robot-captures/2026-12-07_12-59-27-pilot-stationary-check/`.
- Measurement setup: AgileX LIMO Cobot (`10.32.4.57`), Jetson Orin Nano (`nvpmodel` `15W` mode `0`, L4T R35.4.1), DaBai DC1 (`RD1001`, `640×480` MJPG color + `640×400` Y11 hardware-aligned depth `ALIGN_D2C_HW_MODE`, auto-exposure ON, `15 fps`), container `ros2-jazzy-limo-arm:20261126`, PR `#149` extractor (`148-extract-capture-pairs` at `8a22417`).

### Report-ready summary
The moving YOLO pilot (`#135`) completed a 5-minute (`298.8 s`) floor capture at `≤ 0.284 m/s` (`32.22 m` driven) using `tools/record_frames.sh` and `orbbec_camera` with hardware depth-to-color registration (`ALIGN_D2C_HW_MODE`). All `219/219` recorded RGB-D pairs extracted cleanly with PR `#149` (`0` unpaired in bag, `1.000 s` min / `1.004 s` p50 spacing, `19.974 ms` max skew) at `27.93 MiB/min` (`29.28 MB/min`), fitting comfortably in the `18 GiB` free on `/dev/nvme0n1p1` while `/group/bags` remains unmounted. Moving RGB-to-depth alignment measured `-0.77 px` and `+1.77 px` at `1.09–1.49 m` (with a `+16.94 px` IR baseline shadow on a close `0.51 m` table leg), supporting a **conditional GO for `#43`** once PR `#149` is merged, `depth_registration:=true` is enabled in the launch config, and the bulk bag path is provisioned. Pilot frames (`pilot-*`) remain excluded from the training dataset.

### Follow-ups
- Merge PR `#149` (`#148` extractor fix) into `main`.
- Provision `/group/bags` (or configure `NUMBAT_BAG_DIR` + `depth_registration:=true` in the lab launch) before starting `#43`.
