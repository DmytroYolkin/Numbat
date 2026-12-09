# #11 — Build arena, stations, AprilTags and floor marks

| Field | Value |
|---|---|
| Issue | #11 |
| PR | Part of #11 |
| Author(s) | Maksym |
| Date | 2026-12-09 |
| Status | interim |

## Report

**Goal / acceptance:** Build and measure the 4 × 4 m arena, enter the measured stations, docking references and floor marks in the arena config, and provide photos and a dimensioned drawing.

**Result:** Survey preparation is ready. Physical build, measurements, photos and drawing require access to the arena materials and space. The config validates with its existing survey fields marked `TBD`.

### What we did

Prepared [the build and survey worksheet](../docs/arena.md) for all 5 stations and 10 floor marks. It records the measurements required by NAV-03 and NAV-12, with units matching the arena config, and includes a check for minimum corridor clearance and station approach space.

### Trials

| Trial | Setup | Result |
|---|---|---|
| 1 | Desktop validation with `python -m numbat_config --tbd` | Schema validation passed. Arena survey values are pending. |

### Errors and fixes

No physical trials attempted in this update.

### Decisions and adjustments

Retained the design targets in [config/arena.yaml](../config/arena.yaml). No layout or AprilTag choices were made. The as-built drawing will establish the physical origin and survey axes for the saved map.

### Evidence

- [Build and survey worksheet](../docs/arena.md).
- Setup: desktop schema validation, macOS 27.2.1, Python 3.10.11. No physical measurements.

### Report-ready summary

The build and survey worksheet covers the 4 × 4 m arena, 5 stations and 10 floor marks. Closing #11 still requires the physical survey, photos, dimensioned drawing, and validation of the completed config.

### Follow-ups

- Complete the build and survey, then hand the dimensioned drawing and reference marks to #31 for mapping.
