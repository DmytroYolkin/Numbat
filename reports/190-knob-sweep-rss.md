# #190 — Isolate peak RSS measurements in the knob sweep

| Field | Value |
|---|---|
| Issue | #190 |
| PR | Closes #190 |
| Author(s) | Maksym |
| Date | 2026-12-09 |
| Status | final |

## Report

**Goal / acceptance:** Measure the proxy's peak process RSS for each distinct model setting, including on POSIX, and reuse the measurement for settings that only change the simulated async threshold.

**Result:** Pass. Each distinct model setting ran in a fresh process. Peak RSS was recorded for all twelve rows on macOS, with nine distinct model runs and three rows reusing data from an identical model setting.

### Trials

| Trial | Setup | Result |
|---|---|---|
| 1 | Original collector on macOS | Peak RSS `None`. |
| 2 | Updated collector via regression test | Baseline and async-only variant returned identical measured metrics. A shorter chunk ran with its own memory measurement. |
| 3 | Complete proxy sweep, 100 measured and 10 warmup calls per distinct setting | Peak RSS 206.84–218.11 MiB. Baseline p50/p99 4.715/9.041 ms; shortlist A 3.890/5.355 ms and shortlist B 1.788/3.635 ms. |

### Errors and fixes

The old Windows-only counter produced no result on macOS, and successive Windows settings shared one process lifetime maximum. Use the OS process high-water mark with platform-specific units in a fresh worker for each model setting. Windows continues to use `peak_wset` via psutil when available.

### Decisions and adjustments

Retain cached measurements for async-only settings because prefetch stall is calculated from timing rather than executed by the proxy. The numbers include Python, PyTorch and benchmark allocations. This change corrects the #80 measurement method and does not change model or baseline choices.

### Evidence

- [Full proxy sweep JSON](assets/190/knob_sweep_summary.json) and [latency plot](assets/190/knob_sweep_latency.png).
- Optimization tests ran with 12 passing, including an integration check with actual worker processes.
- Setup: Apple M4 with 24 GB RAM and AC power (Low Power Mode off), macOS 27.2.1, Python 3.10.11, PyTorch 2.14.1 CPU, `OMP_NUM_THREADS=2`, FP32 synthetic inputs. The laptop was also running an ASR benchmark. Windows did not run in this session.

### Report-ready summary

The offline knob sweep now records isolated peak RSS and produces memory values on macOS. The full proxy sweep completed at 206.84–218.11 MiB peak process RSS. SmolVLA deployment measurements remain part of the VLA experiments.

### Follow-ups

- #80 and #83 retain the measured proxy shortlist for validation against the deployed model.
