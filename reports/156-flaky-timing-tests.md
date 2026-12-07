# #156 — [infra] Fix flaky timing tests: follow-up for numbat_mock `test_delayed_images_scenario`

| Field | Value |
|---|---|
| Issue | #156 (follow-up; issue closed by #169) |
| PR | #170 |
| Author(s) | Dmytro Yolkin |
| Date | 2026-12-07 |
| Status | final |

## Report

**Goal / acceptance:** #156 lists three flaky tests. Two are in the issue body; the third, `numbat_mock` `test/test_nodes.py::test_delayed_images_scenario`, was added in the issue comment and failed in CI on #161 with `assert 533.9 < …`. #169 ([report](156-stabilize-capture-and-yolo-timing-tests.md)) fixed the capture and yolo_seg tests. This PR fixes the third. The acceptance is the same: 20/20 runs in a local stress loop, and the test still protects what it protected before.
**Result:** pass. The mock test passed **20/20 at both load levels** (2 CPUs + 4 busy loops, and 1 CPU + 8 busy loops). The old test failed **1/20 at each level**, with the same kind of message as in CI. Three deliberately broken versions of the delay feature are all still caught.

### What we did
- Changed only `ros2_ws/src/numbat_mock/test/test_nodes.py`; no node or config change.
- **Cause:** the old test measured image age at the test's subscriber (`received − stamp`). Under CPU load, DDS delivery and the test executor add a delay to that. So the upper bounds failed: a median below 750 ms with the delay on, and the last image below 200 ms after switching the delay off.
- **Fix:** `publish_ages(cam)` wraps the camera's `color_pub.publish` and records each stamp's age at the moment the camera publishes it. Delivery delay therefore drops out of the measurement. The test now asserts:
  - with `delay_ms=600`, every published age is ≥ 600 ms and the smallest is < 650 ms (delay applied once, not twice);
  - the median **received** age is still ≥ 600 ms, so VLA-04 / PER-02 consumers really get old stamps;
  - after switching `delay_ms` to 0 at runtime, every published age is < 600 ms and the smallest is < 50 ms. The first tick after the switch is skipped, in case it was stamped before the switch.
- Merged `main` (#169) into the branch. I had also changed the capture and yolo_seg tests on this branch, but main's versions from #169 were kept: they inject timestamps and a fake clock, which is deterministic and stronger than my approach. My earlier capture and yolo_seg measurements are listed below as superseded trials.

### Trials
Stress loop: the `numbat-dev:jazzy` container limited with `docker run --cpus N`, with busy-loop shell processes competing for the CPU. Each test ran 20 times, each run its own `pytest` process. Profile **A** = `--cpus 2` + 4 busy loops; profile **B** = `--cpus 1` + 8 busy loops. Host: Windows 11, Docker Desktop 27.5.1 (WSL2 VM, 32 logical CPUs visible), ROS 2 Jazzy, Python 3.12, Fast DDS.

| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Old tests, profile A, first loop script | 0/20 for all | **Abandoned:** the script counted a pass only on `" 1 passed"` with a leading space, but pytest prints `1 passed` at line start. Script fixed. |
| 2 | Old mock test, profile A | **19/20** | `assert 277.6 < 200`: the age after switching the delay to 0, measured at the subscriber (old line 208) |
| 3 | Old mock test, profile B | **19/20** | Median age `750.66 < 750` ms (old line 204) |
| 4 | New mock test, profile A | **20/20** | — |
| 5 | New mock test, profile B | **20/20** | — |
| 6 | Diagnostic: `CameraReplay` 30 Hz + subscriber, 2 × 60 s, profile B; wall vs. monotonic clock sampled every 5 ms | 0 frames out of order; wall clock **stepped back −148, −140, −140, −137 ms** | The Docker Desktop VM's time sync steps the wall clock back under load. A step during delivery can shorten one received age, so the received check uses the median and not the minimum. |
| 7 | Mutation check (repo mounted read-only, mutant copy first on `sys.path`): delay ignored / applied twice / stuck at 600 ms after the switch | **3/3 caught** | Published ages with the mutants: ≈ 0.05 ms, ≈ 1200 ms, ≈ 600 ms after the switch |
| 8 | *(superseded by #169)* own capture and yolo_seg fixes on the same loop | capture 2/20 → 20/20, yolo_seg 16/20 → 20/20 at profile B; 4/4 mutants caught | Not merged; main keeps #169's deterministic versions |

Final branch (main + this change), without load: `numbat_mock` package tests 26 passed; see the PR checks for CI.

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Stress loop reported 0/20 (row 1) | Pass detection grepped `" 1 passed"` with a leading space | Matched `1 passed` at line start |
| First mutation run **edited three repo source files**, one line each | The packages are symlink-installed; `cp -r` copied the symlink and `sed -i` wrote through it into the checkout | Found with `git status` right after the run and restored with `git checkout --`; nothing was committed. The mutation script now mounts the repo read-only and copies with `cp -rL`. |
| Second mutation run: every mutant passed | `python3 -m pytest` puts the package source directory (cwd) first on `sys.path`, so the mutant was never imported | `python3 -P`; the script prints the imported module path |
| PR #170 conflicted with main; CI did not start | #169 changed the same capture and yolo_seg tests while this branch was open | Merged main and kept #169's versions of those two tests |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Measure the age inside the publisher | Fake clock (`use_sim_time` + `/clock`); looser bounds at the subscriber | The stamp and the publish call are a few lines apart in the same tick, so the measured age is exact. A fake clock needs timer and clock plumbing for the same guarantee; looser bounds keep a residual flake rate. | — (test-only) |
| Keep #169's capture and yolo_seg tests instead of mine | Keep mine | #169 calls the callbacks directly with set stamps and a fake clock: deterministic, no stress dependence | — |
| PR says `Part of #156` | New `type/bug` issue | The test is listed in #156's comment; decided by Dmytro after #169 closed the issue | — |

### Adjustments
- None to parameters, thresholds or requirements. Through the test only: VLA-04 / PER-02 (delayed-images scenario).

### Evidence
- Stress-loop and mutation scripts were throwaway (not committed); results are in the table.
- CI: PR #170 checks.
- Measurement setup: see Trials header.

### Report-ready summary
The third flaky test from #156, the delayed-images scenario of the mock camera, measured image age at the test's subscriber. CPU load on CI added delivery delay there and broke its upper bounds. The age is now measured inside the publisher and is exact. Only the check that subscribers really receive old stamps stays end to end, from below. Under a local CPU-stress loop the test went from 19/20 to 20/20 at both load levels, and it still fails when the delay is ignored, doubled or not switched off.

### Follow-ups
- None. Observation only: the Docker Desktop VM's wall clock steps back by ~140 ms about twice a minute under load (row 6).
