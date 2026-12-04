#!/usr/bin/env python3
"""EC-06 environment check for the Numbat lab ROS 2 Jazzy container and Jetson host.

Runs without sudo, never crashes on missing components, marks missing items as
``absent``, and outputs a Markdown table ready for the #19 report.

Usage:
  python3 tools/ec06_env_check.py
  python3 tools/ec06_env_check.py --group-dir /group --output ec06.md
  python3 tools/ec06_env_check.py --json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Literal, Sequence
import xml.etree.ElementTree as ET


Status = Literal["present", "absent"]


@dataclass(frozen=True)
class CheckResult:
    """Single row in the EC-06 environment report."""

    category: str
    item: str
    status: Status
    value: str
    notes: str = ""


def _run_cmd(cmd: Sequence[str], timeout_s: float = 10.0) -> tuple[int | None, str, str]:
    """Run a command without sudo; return (returncode, stdout, stderr) or (None, '', err)."""
    if cmd and Path(cmd[0]).name == "sudo":
        raise ValueError("sudo is forbidden in EC-06 checks")
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (FileNotFoundError, PermissionError, OSError, subprocess.TimeoutExpired) as exc:
        return None, "", str(exc)


def _read_text(path: Path) -> str | None:
    """Read UTF-8 text from a file, returning None if missing or unreadable."""
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _dpkg_version(pkg_name: str) -> str | None:
    """Return installed dpkg version for pkg_name, or None."""
    rc, out, _ = _run_cmd(["dpkg-query", "-W", "-f=${Status}\t${Version}\n", pkg_name], timeout_s=5.0)
    if rc != 0 or not out:
        return None
    parts = out.split("\t", 1)
    if len(parts) == 2 and "install ok installed" in parts[0]:
        return parts[1].strip()
    return None


def _package_xml_version(prefix: str, pkg_name: str) -> str | None:
    """Extract <version> from <prefix>/share/<pkg_name>/package.xml if present."""
    pkg_xml = Path(prefix) / "share" / pkg_name / "package.xml"
    text = _read_text(pkg_xml)
    if not text:
        return None
    try:
        root = ET.fromstring(text)
        ver = root.findtext("version")
        return ver.strip() if ver else None
    except ET.ParseError:
        return None


def _ros_distros() -> list[str]:
    """Discover installed ROS 2 distros under /opt/ros and ROS_DISTRO."""
    found: list[str] = []
    env_distro = os.environ.get("ROS_DISTRO", "").strip()
    if env_distro:
        found.append(env_distro)
    opt_ros = Path("/opt/ros")
    if opt_ros.is_dir():
        for entry in sorted(opt_ros.iterdir()):
            if entry.is_dir() and entry.name not in found:
                found.append(entry.name)
    return found


def _find_ros_package(candidates: Sequence[str], distros: Sequence[str]) -> tuple[str | None, str | None, str]:
    """Probe ROS package candidates via ament_index, ros2 pkg prefix, and dpkg-query.

    Returns (matched_pkg_name, version_or_none, source_note).
    """
    for pkg in candidates:
        try:
            ament_pkgs = importlib.import_module("ament_index_python.packages")
            prefix = ament_pkgs.get_package_prefix(pkg)
            ver = _package_xml_version(prefix, pkg)
            return pkg, ver, f"ament_index ({prefix})"
        except Exception:
            pass

    for pkg in candidates:
        rc, out, _ = _run_cmd(["ros2", "pkg", "prefix", pkg], timeout_s=8.0)
        if rc == 0 and out:
            prefix = out.splitlines()[-1].strip()
            ver = _package_xml_version(prefix, pkg)
            return pkg, ver, f"ros2 pkg prefix ({prefix})"

    for pkg in candidates:
        dashed = pkg.replace("_", "-")
        for distro in distros:
            apt_name = f"ros-{distro}-{dashed}"
            ver = _dpkg_version(apt_name)
            if ver:
                return pkg, ver, f"dpkg ({apt_name})"

    return None, None, f"checked: {', '.join(candidates)}"


def check_ros_distro() -> CheckResult:
    """Check active ROS_DISTRO and /opt/ros installations."""
    env_distro = os.environ.get("ROS_DISTRO", "").strip()
    distros = _ros_distros()
    if not distros:
        return CheckResult("ROS 2", "ROS distro", "absent", "absent", "ROS_DISTRO unset and /opt/ros empty")
    active = env_distro or distros[0]
    notes = f"/opt/ros: {', '.join(distros)}"
    if not env_distro:
        notes += " (ROS_DISTRO not set in env)"
    return CheckResult("ROS 2", "ROS distro", "present", active, notes)


def check_ros_env() -> list[CheckResult]:
    """Report ROS_DOMAIN_ID and RMW_IMPLEMENTATION."""
    domain = os.environ.get("ROS_DOMAIN_ID", "").strip()
    rmw = os.environ.get("RMW_IMPLEMENTATION", "").strip()
    return [
        CheckResult(
            "ROS 2",
            "ROS_DOMAIN_ID",
            "present" if domain else "absent",
            domain or "absent",
            "set in env" if domain else "unset (ROS default 0)",
        ),
        CheckResult(
            "ROS 2",
            "RMW_IMPLEMENTATION",
            "present" if rmw else "absent",
            rmw or "absent",
            "set in env" if rmw else "unset (ROS default)",
        ),
    ]


def check_python_package(category: str, item: str, module_name: str, dist_name: str | None = None) -> CheckResult:
    """Check if a Python package is importable and report its version."""
    try:
        mod = importlib.import_module(module_name)
        ver = getattr(mod, "__version__", None)
        if not ver:
            try:
                ver = importlib.metadata.version(dist_name or module_name)
            except importlib.metadata.PackageNotFoundError:
                ver = "installed (version unknown)"
        return CheckResult(category, item, "present", str(ver), f"import {module_name}")
    except Exception as exc:
        return CheckResult(category, item, "absent", "absent", f"{type(exc).__name__}: {exc}")


def check_ros_packages(distros: Sequence[str]) -> list[CheckResult]:
    """Check all EC-06 ROS 2 packages."""
    specs: list[tuple[str, tuple[str, ...]]] = [
        ("mycobot_280", ("mycobot_280",)),
        ("robot_localization", ("robot_localization",)),
        ("apriltag_ros", ("apriltag_ros",)),
        ("m-explore-ros2", ("explore_lite", "m_explore_ros2", "m-explore-ros2")),
        ("rosbridge_suite", ("rosbridge_suite", "rosbridge_server")),
        ("Nav2 Collision Monitor", ("nav2_collision_monitor",)),
        ("Nav2 docking server", ("opennav_docking", "nav2_docking")),
        ("nav2_bringup", ("nav2_bringup",)),
        ("slam_toolbox", ("slam_toolbox",)),
    ]
    results: list[CheckResult] = []
    for label, candidates in specs:
        matched, ver, note = _find_ros_package(candidates, distros)
        if matched:
            val = ver or "installed"
            if matched != label:
                note = f"pkg={matched}; {note}"
            results.append(CheckResult("ROS 2", label, "present", val, note))
        else:
            results.append(CheckResult("ROS 2", label, "absent", "absent", note))
    return results


def check_host_os() -> CheckResult:
    """Report OS name/version, architecture, and kernel."""
    os_release = _read_text(Path("/etc/os-release"))
    pretty = ""
    if os_release:
        for line in os_release.splitlines():
            if line.startswith("PRETTY_NAME="):
                pretty = line.split("=", 1)[1].strip().strip('"')
                break
    if not pretty:
        pretty = f"{platform.system()} {platform.release()}"
    arch = platform.machine()
    return CheckResult("System & Jetson", "Host OS", "present", f"{pretty} ({arch})", f"kernel {platform.release()}")


def check_jetpack_l4t() -> CheckResult:
    """Report JetPack / L4T version from /etc/nv_tegra_release or dpkg."""
    tegra = _read_text(Path("/etc/nv_tegra_release"))
    jp_ver = _dpkg_version("nvidia-jetpack")
    l4t_ver = _dpkg_version("nvidia-l4t-core")
    if tegra:
        first_line = tegra.splitlines()[0].strip()
        m_rev = re.search(r"#\s*R(\d+)\s*\(release\),\s*REVISION:\s*([\d.]+)", first_line)
        l4t_str = f"L4T R{m_rev.group(1)}.{m_rev.group(2)}" if m_rev else first_line
        if jp_ver:
            return CheckResult("System & Jetson", "JetPack / L4T", "present", f"JetPack {jp_ver} ({l4t_str})", "/etc/nv_tegra_release")
        return CheckResult("System & Jetson", "JetPack / L4T", "present", l4t_str, "/etc/nv_tegra_release")
    if jp_ver or l4t_ver:
        val = f"JetPack {jp_ver}" if jp_ver else f"L4T {l4t_ver}"
        return CheckResult("System & Jetson", "JetPack / L4T", "present", val, "dpkg-query")
    return CheckResult("System & Jetson", "JetPack / L4T", "absent", "absent", "/etc/nv_tegra_release not found")


def check_cuda() -> CheckResult:
    """Report CUDA toolkit or runtime version."""
    rc, out, _ = _run_cmd(["nvcc", "--version"], timeout_s=5.0)
    if rc == 0 and out:
        m = re.search(r"release\s+([\d.]+)", out)
        ver = m.group(1) if m else out.splitlines()[-1]
        return CheckResult("System & Jetson", "CUDA", "present", ver, "nvcc --version")

    cuda_json = _read_text(Path("/usr/local/cuda/version.json"))
    if cuda_json:
        try:
            data = json.loads(cuda_json)
            ver = data.get("cuda", {}).get("version")
            if ver:
                return CheckResult("System & Jetson", "CUDA", "present", str(ver), "/usr/local/cuda/version.json")
        except json.JSONDecodeError:
            pass

    try:
        torch = importlib.import_module("torch")
        if getattr(torch.version, "cuda", None):
            return CheckResult("System & Jetson", "CUDA", "present", str(torch.version.cuda), "torch.version.cuda (no nvcc)")
    except Exception:
        pass

    return CheckResult("System & Jetson", "CUDA", "absent", "absent", "nvcc, version.json, and torch CUDA absent")


def check_tensorrt() -> CheckResult:
    """Report TensorRT version from Python module, dpkg, or trtexec."""
    py_res = check_python_package("System & Jetson", "TensorRT", "tensorrt")
    if py_res.status == "present":
        return py_res
    for pkg in ("tensorrt", "libnvinfer10", "libnvinfer8"):
        ver = _dpkg_version(pkg)
        if ver:
            return CheckResult("System & Jetson", "TensorRT", "present", ver, f"dpkg ({pkg})")
    rc, out, _ = _run_cmd(["trtexec", "--version"], timeout_s=5.0)
    if rc == 0 and out:
        return CheckResult("System & Jetson", "TensorRT", "present", out.splitlines()[0], "trtexec")
    return CheckResult("System & Jetson", "TensorRT", "absent", "absent", "tensorrt module/dpkg/trtexec absent")


def check_pytorch() -> CheckResult:
    """Report PyTorch version and CUDA availability."""
    try:
        torch = importlib.import_module("torch")
        ver = str(getattr(torch, "__version__", "unknown"))
        cuda_ver = getattr(torch.version, "cuda", None)
        note = f"cuda={cuda_ver}" if cuda_ver else "CPU build"
        return CheckResult("System & Jetson", "PyTorch", "present", ver, note)
    except Exception as exc:
        return CheckResult("System & Jetson", "PyTorch", "absent", "absent", f"{type(exc).__name__}: {exc}")


def check_python() -> CheckResult:
    """Report Python version and executable path."""
    return CheckResult("System & Jetson", "Python", "present", platform.python_version(), sys.executable)


def check_nvpmodel() -> CheckResult:
    """Report Jetson nvpmodel power mode without sudo."""
    rc, out, err = _run_cmd(["nvpmodel", "-q"], timeout_s=5.0)
    if rc == 0 and out:
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        summary = "; ".join(lines[:2])
        return CheckResult("System & Jetson", "nvpmodel mode", "present", summary, "nvpmodel -q")
    note = err or f"exit code {rc}"
    return CheckResult("System & Jetson", "nvpmodel mode", "absent", "absent", note)


def check_ram() -> CheckResult:
    """Report available and total RAM from /proc/meminfo."""
    meminfo = _read_text(Path("/proc/meminfo"))
    if meminfo:
        vals: dict[str, int] = {}
        for line in meminfo.splitlines():
            m = re.match(r"^(\w+):\s+(\d+)\s+kB", line)
            if m:
                vals[m.group(1)] = int(m.group(2))
        total_kb = vals.get("MemTotal")
        avail_kb = vals.get("MemAvailable", vals.get("MemFree"))
        if total_kb is not None and avail_kb is not None:
            gib = 1024 * 1024
            return CheckResult(
                "System & Jetson",
                "RAM",
                "present",
                f"{avail_kb / gib:.2f} GiB free / {total_kb / gib:.2f} GiB total",
                "/proc/meminfo",
            )
    return CheckResult("System & Jetson", "RAM", "absent", "absent", "/proc/meminfo unavailable")


def resolve_group_dir(requested: Path | None) -> Path:
    """Resolve the group folder path (/group if present, else current working directory)."""
    if requested is not None:
        return requested
    group_path = Path("/group")
    if group_path.is_dir():
        return group_path
    return Path.cwd()


def check_disk(group_dir: Path) -> CheckResult:
    """Report free and total disk space for group_dir."""
    try:
        usage = shutil.disk_usage(group_dir)
        gib = 1024**3
        return CheckResult(
            "System & Jetson",
            "Free disk (group folder)",
            "present",
            f"{usage.free / gib:.2f} GiB free / {usage.total / gib:.2f} GiB total",
            str(group_dir),
        )
    except OSError as exc:
        return CheckResult("System & Jetson", "Free disk (group folder)", "absent", "absent", f"{group_dir}: {exc}")


def check_gpu_cuda_op() -> CheckResult:
    """Verify GPU access from the container by running a small CUDA tensor op."""
    try:
        torch = importlib.import_module("torch")
    except Exception:
        has_dev = Path("/dev/nvhost-gpu").exists() or Path("/dev/nvidia0").exists()
        hint = "torch absent" + ("; GPU device node present" if has_dev else "; no GPU device node")
        return CheckResult("Runtime Tests", "GPU access (CUDA op)", "absent", "absent", hint)

    try:
        if not torch.cuda.is_available():
            return CheckResult(
                "Runtime Tests",
                "GPU access (CUDA op)",
                "absent",
                "absent",
                "torch.cuda.is_available() is False",
            )
        t0 = time.perf_counter()
        a = torch.ones((16, 16), device="cuda")
        res = float((a @ a).sum().item())
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        dev_name = torch.cuda.get_device_name(0)
        if abs(res - 4096.0) > 1e-3:
            return CheckResult(
                "Runtime Tests",
                "GPU access (CUDA op)",
                "absent",
                "absent",
                f"unexpected matmul sum={res} on {dev_name}",
            )
        return CheckResult(
            "Runtime Tests",
            "GPU access (CUDA op)",
            "present",
            f"ok ({elapsed_ms:.2f} ms)",
            f"device={dev_name}, 16x16 matmul sum=4096",
        )
    except Exception as exc:
        return CheckResult("Runtime Tests", "GPU access (CUDA op)", "absent", "absent", f"{type(exc).__name__}: {exc}")


def check_group_venv(group_dir: Path, skip: bool = False) -> CheckResult:
    """Verify creating a Python venv inside group_dir and clean it up afterward."""
    if skip:
        return CheckResult("Runtime Tests", "Group-folder venv", "absent", "skipped", "--skip-venv")
    if not group_dir.is_dir():
        return CheckResult("Runtime Tests", "Group-folder venv", "absent", "absent", f"{group_dir} does not exist")

    try:
        with tempfile.TemporaryDirectory(prefix=".ec06_venv_test_", dir=str(group_dir)) as tmp_dir:
            venv_dir = Path(tmp_dir) / "venv"
            rc, out, err = _run_cmd([sys.executable, "-m", "venv", str(venv_dir)], timeout_s=60.0)
            note = f"created in {group_dir}"
            if rc != 0:
                combined = f"{out}\n{err}".strip()
                if "ensurepip" in combined:
                    rc2, out2, err2 = _run_cmd(
                        [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
                        timeout_s=60.0,
                    )
                    if rc2 != 0:
                        return CheckResult(
                            "Runtime Tests", "Group-folder venv", "absent", "absent", err2 or out2 or combined
                        )
                    note = f"created with --without-pip in {group_dir} (ensurepip missing)"
                else:
                    return CheckResult(
                        "Runtime Tests", "Group-folder venv", "absent", "absent", combined or f"exit {rc}"
                    )

            venv_py = venv_dir / "bin" / "python"
            rc_py, out_py, err_py = _run_cmd([str(venv_py), "--version"], timeout_s=10.0)
            if rc_py != 0:
                return CheckResult("Runtime Tests", "Group-folder venv", "absent", "absent", err_py or "venv python failed")
            return CheckResult("Runtime Tests", "Group-folder venv", "present", out_py or "ok", note)
    except OSError as exc:
        return CheckResult("Runtime Tests", "Group-folder venv", "absent", "absent", f"{group_dir}: {exc}")


def run_all_checks(group_dir: Path, skip_venv: bool = False) -> list[CheckResult]:
    """Run all EC-06 checks and return ordered results."""
    distros = _ros_distros()
    results: list[CheckResult] = [
        check_ros_distro(),
        *check_ros_env(),
        check_python_package("ROS 2", "pymycobot", "pymycobot"),
        *check_ros_packages(distros),
        check_host_os(),
        check_jetpack_l4t(),
        check_cuda(),
        check_tensorrt(),
        check_pytorch(),
        check_python(),
        check_nvpmodel(),
        check_ram(),
        check_disk(group_dir),
        check_gpu_cuda_op(),
        check_group_venv(group_dir, skip=skip_venv),
    ]
    return results


def _md_escape(text: str) -> str:
    """Escape pipe characters and newlines for Markdown table cells."""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def format_markdown(results: Sequence[CheckResult], group_dir: Path) -> str:
    """Render EC-06 results as a report-ready Markdown table."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    host = socket.gethostname()
    present_cnt = sum(1 for r in results if r.status == "present")
    absent_cnt = sum(1 for r in results if r.status == "absent")
    lines = [
        "### EC-06 Environment Check",
        "",
        f"- **Timestamp:** {now}",
        f"- **Host:** `{host}`",
        f"- **Group folder:** `{group_dir}`",
        f"- **Summary:** {present_cnt} present, {absent_cnt} absent ({len(results)} total)",
        "",
        "| Category | Item | Status | Version / Value | Notes |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {_md_escape(r.category)} | {_md_escape(r.item)} | {r.status} | "
            f"{_md_escape(r.value)} | {_md_escape(r.notes)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group-dir", type=Path, default=None, help="Group folder path (default: /group or cwd)")
    parser.add_argument("--output", type=Path, default=None, help="Optional file path to write the output")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of Markdown")
    parser.add_argument("--skip-venv", action="store_true", help="Skip creating a temporary venv in the group folder")
    args = parser.parse_args(argv)

    group_dir = resolve_group_dir(args.group_dir)
    results = run_all_checks(group_dir, skip_venv=args.skip_venv)

    if args.json:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "host": socket.gethostname(),
            "group_dir": str(group_dir),
            "results": [asdict(r) for r in results],
        }
        rendered = json.dumps(payload, indent=2) + "\n"
    else:
        rendered = format_markdown(results, group_dir)

    sys.stdout.write(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
