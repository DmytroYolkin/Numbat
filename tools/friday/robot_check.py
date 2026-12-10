#!/usr/bin/env python3
"""Import check for robot_shell.sh setup (#208): prints ok / FAIL per module the Friday stack needs in one image."""
import importlib
import warnings
import shutil
import subprocess
import sys

NEED = {
    "nav": ["numpy", "cv2", "yaml", "jsonschema", "onnxruntime", "numbat_config", "numbat_interfaces",
            "numbat_yolo_seg", "numbat_target_memory", "numbat_nav", "nav2_msgs"],
    "arm": ["pymycobot", "numpy", "yaml", "jsonschema", "numbat_config", "numbat_interfaces", "numbat_recording",
            "numbat_kinematics", "numbat_arm_driver"],
}
PKGS = {"nav": ["slam_toolbox", "nav2_bringup", "usb_cam"], "arm": []}


def main() -> int:
    warnings.simplefilter("ignore")
    role = sys.argv[1] if len(sys.argv) > 1 else "nav"
    bad = 0
    for m in NEED[role]:
        try:
            mod = importlib.import_module(m)
            print(f"{role}  ok    {m} {getattr(mod, '__version__', '')}".rstrip())
        except Exception as e:  # report every missing piece, not only the first
            bad += 1
            print(f"{role}  FAIL  {m}: {e}")
    for p in PKGS[role]:
        ok = shutil.which("ros2") and subprocess.run(["ros2", "pkg", "prefix", p], capture_output=True).returncode == 0
        bad += 0 if ok else 1
        print(f"{role}  {'ok  ' if ok else 'FAIL'}  ros2 package {p}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
