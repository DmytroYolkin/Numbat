"""Make the repo's external config package importable during colcon tests."""
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "config"))
os.environ.setdefault("ROS_DOMAIN_ID", "91")
os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
