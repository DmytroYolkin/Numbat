# #187 — Fix empty launcher argument arrays on macOS Bash

| Field | Value |
|---|---|
| Issue | #187 |
| PR | Closes #187 |
| Author(s) | Maksym |
| Date | 2026-12-09 |
| Status | final |

## Report

**Goal / acceptance:** Print the launcher dry run on macOS Bash 3.2 when no extra arguments were given, preserve quoted arguments, and pass the existing launch and recording tests.

**Result:** Pass. The guarded expansions forward zero arguments when the arrays are empty and preserve the original element boundaries for populated arrays.

### Trials

| Trial | Setup | Result |
|---|---|---|
| 1 | Unchanged launcher on macOS system Bash | 26 launcher regressions in the local test run. Dry run exited 1 with `EXTRA_ARGS[@]: unbound variable`. |
| 2 | Bash 3.2 guarded expansion, empty array | 0 arguments forwarded. |
| 3 | Bash 3.2 guarded expansion, array with 1 whitespace-containing value and 1 empty value | 2 arguments forwarded, both values intact. |
| 4 | Updated launcher on macOS, launch/recording and report-check suites | 75 passed. |

### Errors and fixes

Bash 3.2 treats empty arrays as unset under `set -u`. Check array presence before expanding and keep the nested expansion quoted. The same issue applies to the optional recording flags array.

### Decisions and adjustments

Retain `nounset` so undefined variables elsewhere still surface as errors. No design change.

### Evidence

- [Launcher](../tools/lab_up.sh) and [launcher dry-run tests](../tools/tests/test_lab_up_and_bags.py).
- Measurement setup: Apple M4, macOS 27.2.1, system GNU Bash 3.2.57, Python 3.10.11. All launch verification used dry runs.

### Report-ready summary

Optional launcher and recording arguments now work on macOS Bash 3.2 without disabling `nounset`. The updated launcher passed the existing dry-run and ROS domain guard tests.

### Follow-ups

None.
