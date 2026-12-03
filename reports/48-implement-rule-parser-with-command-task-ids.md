# #48 — Implement rule parser with command/task IDs

| Field | Value |
|---|---|
| Issue | [#48](https://github.com/DmytroYolkin/Numbat/issues/48) |
| PR | See the linked pull request on issue #48 |
| Author(s) | Nazar Mikhin |
| Date | 2026-12-04 |
| Status | final |

## Report

**Goal / acceptance:** CTL-02/03: parse every supported command and configured class,
reject questions, negations, unknown objects and unrelated speech with a message;
attach unique command IDs and the applicable task ID. Class vocabulary must come
from configuration. Verification: pytest without robot hardware.

**Result:** Pass for the issue's robot-free acceptance criteria: 95 parser tests pass,
including every configured class/synonym and rejection category. All 193 Python tests
across four packages pass in the local Jazzy image. The local image omits only rosdep
index refresh because of host certificate trust; the normal image build remains a CI check.

### What we did
- Added installable `numbat-laptop`, a ROS-independent parser, immutable command
  records, ROS-compatible field serialization and a JSON inspection CLI.
- Loaded class names and synonyms through the validated `numbat_config` loader.
  Ambiguous aliases after case/whitespace normalization fail configuration loading.
- Matched the complete utterance; no substring extraction or fuzzy matching.
- Followed the existing `TaskCommand.msg` contract: UUID4 per accepted request,
  current task required for controls, empty task allowed for new collect/sort tasks.
- Added dynamic vocabulary tests, false-action regressions, CLI checks and a test
  comparing serialized fields with the actual ROS interface definition.
- Existing `tools/ci/pytest_packages.sh` already discovers, installs and tests `laptop/`;
  no CI workflow change was needed.

### Trials
| # | Setup / change | Result (numbers, units) | Observation |
|---|---|---|---|
| 1 | Windows Python 3.12.4; parser + config pytest | 137 passed in 4.69 s | Every configured class/synonym, action and reject category covered. |
| 2 | Windows Python; config + bench + laptop + tools pytest | 190 passed, 3 failed in 17.85 s | Three existing benchmark plotting/CLI cases failed importing Matplotlib's compiled extension against NumPy 2.4.6. |
| 3 | Build repository's pinned Jazzy dev image, then retry from cache | Failed twice at rosdep update | Installed dependencies successfully; container HTTPS requests to raw.githubusercontent.com failed issuer verification. |
| 4 | Temporary local Dockerfile with only rosdep index refresh omitted | Build passed | Repository Dockerfile unchanged; same base image, snapshot and apt dependency installation. |
| 5 | `docker compose run --rm pytest` in that local image | 193 passed: config 42 (4.58 s), bench 28 (9.55 s), laptop 95 (2.21 s), tools 28 (0.87 s); runner exit 0 | Editable package installation succeeded; all three Windows benchmark failures pass here. |
| 6 | Local JSON CLI: collect, resume and negation rejection; report checker; whitespace check | Expected command fields/rejection; report checker exit 0; `git diff --check` passed | No ROS node or robot connection required. |

### Errors and fixes
| Problem | Cause (found / suspected) | Fix or workaround |
|---|---|---|
| Initial git fetch failed certificate verification | Git's default certificate trust did not recognize the local issuer | Used Windows certificate trust via command-scoped `http.sslBackend=schannel`; certificate verification remained enabled. |
| Three Windows benchmark failures | Found: NumPy 1.x-compiled Matplotlib extension loaded with NumPy 2.4.6 | All pass in the local Jazzy image; unrelated benchmark code and global Python packages unchanged. |
| Standard image build cannot refresh rosdep | Found: container Python HTTPS requests fail issuer verification on this host | Local-only Dockerfile omits the rosdep index refresh; repository Dockerfile and TLS verification unchanged. GitHub CI must verify the standard build. |

### Decisions
| Decision | Alternatives considered | Reason / evidence | DEC-ID (if design changed) |
|---|---|---|---|
| Whole-utterance allowlist grammar | Keyword extraction, fuzzy matches, permissive polite wrappers | Reject ambiguous and unrelated talk; tests include questions, negations, extra clauses and mixed commands | No spec change |
| Caller owns task lifecycle | Create or infer task IDs in parser | Existing `TaskCommand.msg` explicitly allows empty task IDs for collect/sort and requires IDs for task controls | No spec change |
| Load only validated objects configuration | Require all four config files; embed vocabulary | Parser needs only objects; changed-config test proves vocabulary replacement works without code edits | No spec change |
| CLI emits message fields without publication | Add ROS or control-page transport now | Keep #48 scoped; downstream integration is #49 | No spec change |

### Adjustments
- No parameter, threshold, model or architecture specification changes.
- Full `context/01`–`04` documents are absent pending #2. The issue acceptance
  criteria and existing `TaskCommand.msg` are the current implementation references;
  recheck prose requirements when #2 lands.

### Evidence
- [Acceptance and regression tests](../laptop/tests/test_parser.py)
- [Parser implementation](../laptop/numbat_laptop/parser.py)
- [Usage and integration contract](../laptop/README.md)
- [Existing ROS command interface](../ros2_ws/src/numbat_interfaces/msg/TaskCommand.msg)
- [Complete container Python test output](assets/48/jazzy-pytest.txt)
- [Standard local build failure](assets/48/standard-build-failure.txt)
- Measurement setup: laptop CPU, Windows host, Python 3.12.4, pytest 7.4.4,
  PyYAML 6.0.3, jsonschema 4.19.2. No GPU inference, robot trial, latency claim,
  JetPack version or power-mode measurement applies to these functional tests.
- Container setup: pinned ROS Jazzy/Ubuntu 24.04 base and 2026-11-16 ROS apt snapshot
  from `docker/Dockerfile`; Python 3.12, PyYAML 6.0.1, jsonschema 4.10.3,
  NumPy 1.26.4 and Matplotlib 3.6.3. Only the rosdep index refresh was omitted in a
  temporary Dockerfile outside the repository. No TLS verification was disabled.

### Report-ready summary
The rule parser accepts the specified command grammar and derives all object
vocabulary from validated configuration. Accepted commands carry UUID4 IDs,
caller-supplied task context and ROS-compatible timestamps; rejected input produces
a message and no command. All 95 parser tests and all 193 Python regression tests
pass in the local Jazzy image; the standard image build must also pass in GitHub CI.

### Follow-ups
- #49: integrate parsing with control-page transport, active task tracking and ROS
  publication. Preserve the command ID when retrying delivery; coordinator owns
  deduplication and stale-task rejection.
- #2: check the implementation against the full context specification when published.
