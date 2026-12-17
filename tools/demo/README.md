# Mission Control demo site

One page for the whole demo: voice command → drive to object → VLA pick → secure grip → drive to box →
release → next → home. It uses the existing pages over HTTP and changes none of them:

| Page | Port | Used for |
|---|---|---|
| `tools/live_nav/numbat_live_dashboard.py` | 8888 | map scan, drive to object / box / home, map, objects, base camera |
| `tools/friday/vla_dashboard.py` | 8892 | VLA pick, gripper, carry pose, wrist/base streams, model |
| `tools/demo/robot_agent.py` (new) | 8893 | release (5 cm forward, 4 cm down, open, carry pose), tegrastats power, depth image/points |

## Run

On the Jetson, with the robot stack, the nav page and the VLA page already up:

```bash
python3 tools/demo/robot_agent.py          # --no-depth / --no-tegrastats if needed
```

On the laptop (the microphone needs localhost, so the site runs here):

```bash
pip install -e config -e "laptop[speech]"
python -m numbat_laptop.demo --robot <jetson-ip>     # open http://127.0.0.1:8765
python -m numbat_laptop.demo --fake                  # rehearsal without the robot
```

`--no-whisper` turns voice off (typed commands still work).

## How a run works

- Each step runs **automatic** (AUTO). **Interrupt**, voice "stop", E-STOP (button or `Esc`) or a failed step
  switch the run to **manual** at that step: *Run step*, *Mark done (did it by hand)*, *Skip step*, or
  *Resume automatic*. Steps done by the operator are labelled MANUAL in the table and the Workflow graph.
- A new command during a run asks: replace the run, queue it after, or ignore it.
- The VLA only runs for `screwdriver` and `glue_stick`. Other classes get a *Pick by hand* step (do it, then
  *Mark done*).
- After the VLA's chunks end, *Secure grip* closes the gripper and goes to the carry pose (the VLA cannot
  tell if it holds the object).

## Adding a skill

Register it in `laptop/numbat_laptop/demo/skills.py` with `@skill("name", "Label")`. To run it for every
object, add its name to `OBJECT_STEPS_VLA` / `OBJECT_STEPS_HAND` in `mission.py`.

## Not available yet

- The VLM vs action-expert time split on the Dashboard needs per-stage timing from the policy server; until
  then the close-up shows the chunk-to-chunk time.
- Depth points use TF `base_footprint ← camera` when it exists, else a guessed mount (`--cam-x/--cam-z`).
