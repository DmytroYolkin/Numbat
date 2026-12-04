# #8 — Calculate memory, GPU-time and roofline budget

| Field | Value |
|---|---|
| Issue | #8 |
| PR | Linked from issue #8 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-04 |
| Status | interim — independent teammate rerun and hardware inputs pending |

## Report

**Goal / acceptance:** SYS-01, G-06, G-12: reproducible phase memory ledger,
candidate weight/operation accounting, timing bounds and conditional predictions.
**Result:** Partial: calculator, generated documentation, JSON evidence and automated
numeric verification delivered. Actual sustainable throughput, VLA operation counts,
measured allocations and second-teammate reproduction are not established.

### What we did
- Read candidate parameters/FLOPs from existing models configuration and timing/baud
  from robot configuration; do not change selected models or robot parameters.
- Added explicit editable planning assumptions with units and deterministic output.
- Accounted for OS, ROS, Nav2, runtime, sensor buffers, resident YOLO and VLA allocations.
  Retain inactive model allocations across warmed search/pick rather than claiming
  pausing YOLO frees RAM.
- Distinguish weight-streaming bounds and dense-pass proxies from measured performance
  and complete VLA FLOP counts. Include all configured models and three weight precisions.
- Include Whisper-on-Jetson increments, serial framing time and asynchronous deadlines.

### Trials
| # | Setup / change | Result | Observation |
|---|---|---|---|
| 1 | Host Python 3.12.4, tools tests | 37 passed in 0.47 s | Includes unit conversions, memory sums, precision effects, invalid inputs, sensitivity and byte-identical regeneration. |
| 2 | Default unmeasured FP16 planning scenario | SmolVLA peak 6.0058 GB, free 1.9942 GB; X-VLA peak 8.2558 GB, free -0.2558 GB | Conditional memory pass/fail only; not Jetson measurements. |
| 3 | Weight-streaming assumption, nominal 68 GB/s | SmolVLA FP16 13.235 ms; X-VLA FP16 26.471 ms | Optimistic bounds under one full streaming weight pass, not sustainable inference latency. |
| 4 | First Linux container run against Windows-generated Markdown | 106 passed, 1 failed | Byte-for-byte regeneration exposed CRLF/LF differences. Changed generated artifacts to explicit UTF-8 bytes with LF, then reran checks. |

### Errors and fixes
- The first attempted Berkeley roofline source URL was unavailable. Used NVIDIA's
  primary performance guide for the formula instead; links are in the generated budget.
- No assertion that incomplete roofline inputs prove a hardware timing pass.
- Cross-platform deterministic output initially differed only in line endings; explicit
  UTF-8/LF output fixes the generator rather than weakening the comparison test.

### Decisions
| Decision | Alternative | Reason | DEC-ID |
|---|---|---|---|
| Label every non-config input as a planning assumption | Invent measured allocations | No hardware evidence is available | No specification change |
| Keep VLA FLOPs unknown and expose a separate dense-pass proxy | Treat parameter count as full forward FLOPs | Token shapes, attention, caches and action-expert steps are unspecified | No specification change |
| Use a throughput ceiling, not claimed sustainable rate | Call 1/lower-bound a benchmark | A lower latency bound does not establish achievable latency | No specification change |

### Adjustments
- No robot/model specification changes. Scenario JSON is an analysis input, not
  runtime configuration or an approved hardware budget.
- Requirements referenced by missing context documents remain to be checked after #2.

### Evidence
- [Generated budget, formulas and sources](../docs/budget.md)
- [Machine-readable calculation](assets/8/budget.json)
- [Calculator](../tools/memory_budget.py), [scenario](../tools/budget_scenario.json)
- [Tests](../tools/tests/test_memory_budget.py)
- Setup: CPU-only Python calculations on a laptop. No Jetson, power-mode, JetPack
  or inference-runtime measurement was performed. All capacities are decimal GB.

### Report-ready summary
The planning calculator reproduces phase memory and precision-specific candidate
budgets from explicit inputs. The default scenario predicts enough reserve for
SmolVLA FP16 and insufficient reserve for X-VLA, conditional on unmeasured allocation
allowances. Weight-streaming ceilings cannot establish sustainable throughput or
an end-to-end timing pass. Independent teammate reproduction and lab comparison remain.

### Follow-ups
- A second teammate must rerun the documented command and compare identical output.
- #19/#23: measure usable RAM, allocations, clocks, bandwidth, actual inference latency,
  serial round trips and queue starvation; replace assumptions before selecting a model.
- Freeze the X-VLA checkpoint and input shapes before obtaining complete operation counts.
