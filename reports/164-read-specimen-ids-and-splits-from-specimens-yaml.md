# #164 — Read specimen IDs and splits from the registry

| Field | Value |
|---|---|
| Issue | #164 |
| Date | 2026-12-07 |
| Status | final |

## Result against acceptance

- The session runner gets per-class IDs from `numbat_config.specimens_for_class` and filters by the session split. The test split is reserved for evaluation. A regression check detects the legacy specimen number fields and constants.
- The mock session recorded **55 of 55 episodes** with canonical IDs, including one successful retry. The tests compared each recorded ID and split with the registry.

## Trials

| Trial | Result | Observation |
|---|---|---|
| Session runner and config tests on Windows, Python 3.12 | 56 passed in 8.56 s | Verified 150 train and 15 validation slots against the configured IDs, and checked a complete 55-episode run. |

## Decisions and evidence

The shared loader enforces DEC-010 and DEC-019. The protocols link to the current registry while retaining the existing episode and frame budgets. The VLA CI job installs the shared config package for the runner tests.

- [Registry](../config/specimens.yaml) · [Session runner tests](../vla/recording/tests/test_session_runner.py)
