# Contributing to Numbat

## Workflow

1. **Pick an issue** whose blockers are merged. Assign yourself.
2. **Branch** from `main`, named `<N>-<slug>`, e.g. `5-config-schema`.
3. **Work** inside the issue's scope. Bugs or extra work found on the way → open a new issue (`type/bug` for bugs), link it, and keep it out of this PR.
4. **Report**: copy [`reports/TEMPLATE.md`](reports/TEMPLATE.md) to `reports/<N>-<slug>.md` and fill it in: result vs acceptance, every trial with numbers and units (failed and abandoned ones too), errors and fixes, decisions with alternatives, adjustments with affected IDs, evidence, a 2–5 sentence summary, follow-ups. Images go to `reports/assets/<N>/`. Long issues add an interim section after each trial batch.
5. **Pull request** from the template: `Closes #N` for exactly one issue, report path, checklist. An **interim report** PR (trial batch of a long issue) says `Part of #N` instead, so the issue stays open.
6. **CI** must pass. `report-check` fails the PR when the closed (or `Part of`) issue has no `reports/<N>-*.md`.
7. **Review** (optional): no approval is required. Ask a teammate when you want a second pair of eyes; merge once CI is green.
8. **Squash merge**, then delete the branch.

**No report in `/reports` = not done** (DEC-006, DEC-007).

## Design changes

An approved change of a parameter, model, threshold or architecture is never only in code:

- Update the data in `config/` or the spec in `context/` (version bump + changelog line).
- Add one `DEC-xxx` line to the decision log in `context/04-decisions-and-reporting.md` with the affected IDs.
- Object, box and model data live only in `config/` (DEC-010): a spec change never needs a code change.

## Lab rules (robot)

- **No `sudo`** on the robot.
- Work only in **your own group folder**.
- Code lives in **`/group/ws/src`** (clone this repo there) and is built with `colcon build --symlink-install`.
- ML libraries (VLA, PyTorch) stay out of the ROS workspace: they run in their own pinned environment and reach ROS through the adapter.
- The robot's **power switch is the emergency stop**; one team member stays next to it during every run.

## Conventions

- Issue titles: `[area] Imperative summary`. Labels: `area/*`, `type/*`, `prio/P0–P2`, `needs-robot` / `no-robot`, `needs-gpu`.
- Commit messages: imperative mood, first line ≤ 72 characters, reference the issue (`#N`) in the body.
- Large files (rosbags, weights, datasets) are not committed: store them outside git and link them from the report.
