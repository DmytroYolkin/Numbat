# 03 — Measurement, Benchmarking, Optimization & ROS 2 Methods

**Version:** `v1.1` · **Status:** active · **Authors:** Dmytro, Nazar, Maksym

## §1 Memory, Bandwidth & Roofline Planning (`G-06`, `SYS-01`)

- Model resident allocations per operational phase (Search: OS + ROS + Nav2 + `yolo_seg`; Pick/Place: OS + ROS + Nav2 + `yolo_seg` idle + `VLA`).
- Account for Jetson Orin Nano 8 GB LPDDR5 shared CPU/GPU memory (`≥ 1.0 GB` free reserve required) and `68 GB/s` nominal memory bandwidth (`tools/memory_budget.py`, `#8`), updating with measured `EC-06` / `EC-07` values (`#19`, `#23`).
- Weight-streaming lower bound $t_{\text{mem}} = \text{bytes}_{\text{weights}} / \text{bandwidth}$ is a theoretical floor only, never a claimed sustainable throughput.

## §2 Navigation Fit-Test Methods (`NAV-01`–`NAV-12`)

- **EKF drift (`NAV-01`):** Drive 10 m closed loop with LiDAR corrections off (3 loops); measure end-point error (`≤ 0.3 m`) and pose rate (`≥ 30 Hz`).
- **AMCL (`NAV-03`) & Docking (`NAV-12`):** Stop on 10 taped floor marks (AMCL: `≤ 5 cm, 3°`) and run 30 dockings per station (station_align: `≤ 2 cm, 3°`) measured against physical floor marks.
- **Planners & Controllers (`NAV-07`, `NAV-08`, `G-09`):** Evaluate 30 random start/goal pairs offline (`≤ 100 ms`, `≥ 10 cm` clearance) and 30 corridor runs on robot under identical tolerances (`20 Hz`, `≤ 5 cm` tracking error).

## §3 Perception Evaluation & Splitting (`PER-01`–`PER-08`, `G-08`)

- Split raw captures strictly by physical specimen (`1–3` train, `4` val, `5–6` test), capture session, and decoded RGB hash connected components (`perception/numbat_perception/dataset.py`).
- Score held-out test frames (600 frames) per class at box IoU ≥ 0.5 (`recall ≥ 90 %`, `precision ≥ 95 %`), plus confirmation time (`13/15 ≤ 2 s`), empty-scene false targets (`≤ 1/30`), depth map position error (`27/30 ≤ 30 mm`), and small-block size (`< 40 mm`).

## §4 Speech & Control-Path Timing (`SPE-01`–`SPE-03`)

- Evaluate `CommandParser` + Whisper on 150 valid commands (10 speakers, laptop + 2 phones, 0.5 m & 1 m, quiet + robot noise) and 100 negative clips (`≥ 143/150` correct, `0` false actions).
- Measure end-of-speech → structured command (`p95 ≤ 2 s`) and → robot acknowledgement (`p95 ≤ 3 s`).

## §5 VLA Fine-Tuning & Paired Live Evaluation (`VLA-01`–`VLA-03`, `G-05`)

- Record 50 + 5 episodes per class/box with the scripted expert, robot on taped floor marks (`DEC-009`, `DEC-018`, `G-13`; `docs/vla-scripted-collection.md`).
- Evaluate pick (`≥ 16/20`, lifted ≥ 5 cm for 3 s) and place (`≥ 16/20` into correct box) on held-out positions.
- Live A/B model comparisons (`#83`) use ≥ 20 interleaved trials per candidate from identical floor-mark start poses with blind scoring and Wilson 95 % CI.

## §6 Benchmarking Protocol ("Benchmark Honestly", `G-04`)

Implemented in `bench/numbat_bench/`:
1. **Warm-up & sample size:** `10` untimed warm-up runs followed by `≥ 100` timed runs at **batch size 1** (`--allow-short` marks `protocol.ok = false` for smoke tests only).
2. **Stage timing:** Measure `preprocess`, `infer`, `postprocess`, and `total` using `time.perf_counter_ns()`; call `synchronize()` (e.g. `torch.cuda.synchronize()`) after GPU steps and materialize lazy generators inside `infer()`.
3. **Summary statistics:** Report `p50`, `p95`, `p99`, `max` (ms), and achieved Hz (`timed_runs / wall_time`).
4. **Power & energy (Jetson):** Capture `tegrastats` over the timed window; compute energy per inference (`VDD_IN_avg_W × mean_total_s`). On laptops, report `n/a` (never estimate).
5. **Mandatory setup metadata:** Store model, input size, precision, hardware, power mode, JetPack/L4T, runtime, batch, OS, Python, git commit, and timestamp with every result.

## §7 ROS 2 Engineering, QoS & Mock-First Testing (`G-02`, `G-14`)

- Use `SENSOR` (best-effort, volatile, keep last 5), `RELIABLE` (reliable, volatile, keep last 10), and `LATCHED` (reliable, transient local, keep last 1) profiles per [`docs/topics.md`](../docs/topics.md).
- Test all ROS nodes against `numbat_mock` (`ros2_ws/src/numbat_mock/`) in `numbat-dev:jazzy` before lab sessions.

## §8 VLA Edge Optimization & Knob Sweeps (`VLA-07`, `G-07`)

1. **5-step pipeline (`#76`–`#83`):** (1) FP16 compiled baseline (`#64`), (2) INT8 PTQ keeping action heads FP16 (`#77`), (3) 10 % and 20 % structured FFN channel pruning + recovery (`#78`), (4) knowledge distillation full → pruned (`#79`), (5) combined passing steps (`#81`).
2. **Latency knob sweeps (`#80`):** Visual tokens per frame, camera count, flow-matching steps, chunk length $h$, and async threshold ($t_{\text{infer}} < h \cdot \Delta t_{\text{control}}$).

## §9 Formula Sheet

- **Wilson 95 % confidence interval** ($z = 1.96$, $p = k/n$):
  $$\text{CI}_{95} = \frac{p + \frac{z^2}{2n} \pm z\sqrt{\frac{p(1-p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
- **Energy per inference (J):** $E_{\text{inf}} = P_{\text{VDD\_IN, mean}}\,(\text{W}) \times t_{\text{total, mean}}\,(\text{s})$.
- **Memory-bound latency lower bound (s):** $t_{\text{mem}} = \text{bytes}_{\text{weights}} / \text{bandwidth}_{\text{LPDDR5}}$.
- **Async action-chunk deadline:** $t_{\text{infer, p95}} < h \cdot \Delta t_{\text{control}}$ (where $\Delta t_{\text{control}} = 1 / f_{\text{control}}$).
- **Pinhole horizontal focal length (px):** $f_x = \frac{W / 2}{\tan(\text{HFoV} / 2)}$.
- **Real-time factor (RTF):** $\text{RTF} = t_{\text{infer}} / t_{\text{audio}}$.
- **Achieved rate (Hz):** $f_{\text{achieved}} = N_{\text{runs}} / T_{\text{wall, s}}$.

## Changelog

- **v1.1** — 7 Dec 2026: DEC references aligned with the reconciled decision log (`context/04` v1.4): VLA demonstrations by the scripted expert (DEC-018).
- **v1.0** — Initial methods and formula sheet (`#2`).
