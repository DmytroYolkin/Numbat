"""#26 demo: write synthetic bags with known errors + a filled arena.yaml, for the four fit tests.

Usage (dev container): python3 reports/assets/26/make_demo_bags.py OUT_DIR
Then run the commands printed at the end.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
from fit_tests import synth  # noqa: E402

out = Path(sys.argv[1])
cfg = synth.write_arena(ROOT / "config", out / "cfg")
marks, _ = synth.stops_scenario(synth.ARENA_MARKS, [(3.0, 1.0)] * 8 + [(7.0, 0.5), (2.0, 4.0)])
synth.write_pose_bag(out / "amcl_marks", marks)
for name, err in [("loop_1", 0.20), ("loop_2", 0.25), ("loop_3", 0.40)]:
    synth.write_pose_bag(out / name, synth.loop_scenario(err)[0])
for name, amp, off in [("run_1", 0.03, 0.0), ("run_2", 0.02, 0.01), ("run_3", 0.0, 0.06)]:
    poses, paths, cmds, _ = synth.tracking_scenario(amp, off)
    synth.write_pose_bag(out / name, poses, paths=paths, cmd_times=cmds)
dock, _ = synth.stops_scenario(synth.ARENA_DOCKING, [(1.0, 1.0), (1.5, 2.0), (3.0, 1.0), (1.0, 3.5), (0.5, 0.5)])
synth.write_pose_bag(out / "docking", dock)
print(f"""python3 tools/fit_test.py amcl {out}/amcl_marks --config-dir {cfg} --out {out}/res_amcl
python3 tools/fit_test.py drift {out}/loop_1 {out}/loop_2 {out}/loop_3 --out {out}/res_drift
python3 tools/fit_test.py tracking {out}/run_1 {out}/run_2 {out}/run_3 --out {out}/res_tracking
python3 tools/fit_test.py docking {out}/docking --config-dir {cfg} --out {out}/res_docking""")
