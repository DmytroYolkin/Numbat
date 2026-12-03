"""SYS-03 / R-03 (#15): the VLA's ML libraries stay out of the ROS workspace and the ROS image.

The VLA runs in its own pinned environment (vla/env/) and reaches ROS only through the adapter (#55).
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Libraries of the VLA environment that must never become ROS dependencies.
VLA_LIBS = ("lerobot", "transformers", "peft", "accelerate", "torch", "torchvision")
PATTERN = re.compile(r"(?<![\w-])(?:python3?-)?(" + "|".join(VLA_LIBS) + r")(?![\w-])", re.IGNORECASE)

ROS_DEPENDENCY_FILES = ("package.xml", "setup.py", "setup.cfg", "requirements.txt", "pyproject.toml")


def ros_dependency_files():
    src = ROOT / "ros2_ws" / "src"
    return sorted(p for name in ROS_DEPENDENCY_FILES for p in src.rglob(name))


def strip_comments(text: str, path: Path) -> str:
    if path.suffix == ".xml":
        return re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def test_ros_packages_do_not_depend_on_vla_libraries():
    files = ros_dependency_files()
    assert any(p.name == "package.xml" for p in files), "no ROS packages found"
    hits = [
        f"{p.relative_to(ROOT).as_posix()}: {m.group(0)}"
        for p in files
        for m in PATTERN.finditer(strip_comments(p.read_text(encoding="utf-8"), p))
    ]
    assert not hits, "VLA libraries in the ROS workspace (use vla/env/ + the adapter):\n" + "\n".join(hits)


def test_ros_image_does_not_install_vla_libraries():
    dockerfile = ROOT / "docker" / "Dockerfile"
    hits = PATTERN.findall(strip_comments(dockerfile.read_text(encoding="utf-8"), dockerfile))
    assert not hits, f"VLA libraries in docker/Dockerfile: {hits}"


def test_vla_folder_is_ignored_by_colcon():
    assert (ROOT / "vla" / "COLCON_IGNORE").is_file()


def test_pattern_catches_the_usual_spellings():
    assert PATTERN.search("<exec_depend>python3-torch</exec_depend>")
    assert PATTERN.search("install_requires=['lerobot==0.7.0']")
    assert PATTERN.search("pip install transformers")
    assert not PATTERN.search("<depend>torch_msgs_unrelated</depend>")
    assert not PATTERN.search("numbat_interfaces")
