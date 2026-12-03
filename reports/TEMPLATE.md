<!--
Copy to reports/<N>-<slug>.md (slug = issue title, lowercase, words joined by "-").
Images go to reports/assets/<N>/ and are linked relatively: ![plot](assets/<N>/plot.png)
Rules (context/04 §1.1):
 - Report every attempt, including failed and abandoned ones.
 - Numbers with units, measured with the protocol of the requirement.
   For any performance number state hardware, power mode, precision, software/JetPack version.
 - Decisions list the alternatives and the evidence; a design change gets a DEC-xxx line in context/04 §2.
 - Adjustments name the affected IDs (e.g. NAV-08, VLA-03) and the context section.
 - Evidence is linked, not described.
 - Long issues add an interim report (a dated "Interim" section) after each trial batch.
Delete this comment block in the copy.
-->
# #<N> — <issue title>

| Field | Value |
|---|---|
| Issue | #<N> |
| PR | #<PR> |
| Author(s) | <name> |
| Date | <YYYY-MM-DD> |
| Status | final \| interim |

## Report

**Goal / acceptance:** <REQ IDs + pass marks>
**Result:** pass | partial | fail — <key numbers vs pass mark>

### What we did
- <steps, commits/PRs, config files changed>

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | | | |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| | | |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| | | | |

### Adjustments
- <parameter / threshold / plan / requirement changed> → affects <IDs>, context §<n>

### Evidence
- <links: logs, plots, rosbags, screenshots, clips, PRs>
- Measurement setup: <hardware, power mode, precision, runtime, versions>

### Report-ready summary
<2–5 sentences for the final report>

### Follow-ups
- #<new issue> <title>
