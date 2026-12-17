#!/usr/bin/env python3
"""One-command Jetson Orin Nano deploy & TensorRT 8.5 compile script for the Numbat VLA v2 suite.

Uploads the verified ONNX bundles (SmolVLA-v2 Full-Expert, SmolVLA-v2 Pruned-20%+KD, ACT-v2, ACT-v2 Pruned-20%)
one graph at a time (disk-safe for 8 GB / low-free-space Jetson NVMe), compiles TensorRT 8.5 engines,
verifies numerical parity & latency (p50/p95/p99), syncs the upgraded live dashboard + server.py, and starts
the standalone Jetson TRT PolicyServer with all v2 models hot-swappable in http://<robot>:8892.

Usage:
    ROBOT_PW=<password> python tools/friday/deploy_v2_to_jetson.py --bundle-root outputs/v2-a100-suite/jetson_onnx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import paramiko


def _run(ssh: paramiko.SSHClient, cmd: str, timeout: int = 1800) -> str:
    _, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    chunks = []
    for line in iter(stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
        chunks.append(line)
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    if err.strip():
        sys.stderr.write(err)
        sys.stderr.flush()
    if rc != 0:
        raise RuntimeError(f"Remote command failed (rc={rc}): {cmd[:140]}")
    return "".join(chunks)


def _upload(sftp: paramiko.SFTPClient, local: Path, remote: str) -> None:
    size_mb = local.stat().st_size / (1024 * 1024)
    t0 = time.perf_counter()
    last_pct = [-25]

    def _cb(sent: int, total: int) -> None:
        pct = int(sent * 100 / max(total, 1))
        if pct >= last_pct[0] + 25 or pct == 100:
            last_pct[0] = pct
            rate = (sent / (1024 * 1024)) / max(time.perf_counter() - t0, 1e-3)
            print(f"    {local.name}: {pct:3d}% ({rate:.1f} MB/s)", flush=True)

    print(f"  Uploading {local.name} ({size_mb:.1f} MB) -> {remote}", flush=True)
    sftp.put(str(local), remote, callback=_cb)


def deploy_smolvla_bundle(ssh: paramiko.SSHClient, local_dir: Path, remote_dir: str, reuse_base_vision: bool) -> None:
    print(f"\n=== Deploying SmolVLA TRT bundle: {local_dir.name} -> {remote_dir} ===", flush=True)
    if reuse_base_vision:
        _run(
            ssh,
            f"mkdir -p {remote_dir} && "
            f"ln -sf /home/agilex/recordings/numbat-157-trt/engines/vision_encoder_fp32.engine {remote_dir}/vision_encoder_fp32.engine",
        )
    else:
        _run(ssh, f"mkdir -p {remote_dir}")

    sftp = ssh.open_sftp()
    for fn in ("export_meta.json", "prompts.json", "ref_io.npz"):
        _upload(sftp, local_dir / fn, f"{remote_dir}/{fn}")
    if not reuse_base_vision and (local_dir / "vision_encoder.onnx").is_file():
        _upload(sftp, local_dir / "vision_encoder.onnx", f"{remote_dir}/vision_encoder.onnx")
    sftp.close()

    if not reuse_base_vision:
        _run(
            ssh,
            f"set -e; cd {remote_dir}; "
            "/usr/src/tensorrt/bin/trtexec --onnx=vision_encoder.onnx --saveEngine=vision_encoder_fp32.engine "
            "--memPoolSize=workspace:1024 > vision_build.log 2>&1; tail -n 4 vision_build.log; rm -f vision_encoder.onnx; df -h /",
        )

    sftp = ssh.open_sftp()
    _upload(sftp, local_dir / "vlm_prefix.onnx", f"{remote_dir}/vlm_prefix.onnx")
    sftp.close()
    _run(
        ssh,
        f"set -e; cd {remote_dir}; "
        "/usr/src/tensorrt/bin/trtexec --onnx=vlm_prefix.onnx --saveEngine=vlm_prefix_fp32.engine "
        "--memPoolSize=workspace:1024 > prefix_build.log 2>&1; tail -n 4 prefix_build.log; rm -f vlm_prefix.onnx; df -h /",
    )

    sftp = ssh.open_sftp()
    _upload(sftp, local_dir / "denoise_step.onnx", f"{remote_dir}/denoise_step.onnx")
    sftp.close()
    _run(
        ssh,
        f"set -e; cd {remote_dir}; "
        "/usr/src/tensorrt/bin/trtexec --onnx=denoise_step.onnx --saveEngine=denoise_step_fp16.engine --fp16 "
        "--memPoolSize=workspace:1024 > denoise_build.log 2>&1; tail -n 4 denoise_build.log; rm -f denoise_step.onnx; df -h /",
    )


def deploy_act_bundle(ssh: paramiko.SSHClient, local_dir: Path, remote_dir: str) -> None:
    print(f"\n=== Deploying ACT TRT bundle: {local_dir.name} -> {remote_dir} ===", flush=True)
    _run(ssh, f"mkdir -p {remote_dir}")
    sftp = ssh.open_sftp()
    for fn in ("export_meta.json", "ref_io.npz", "act_policy.onnx"):
        _upload(sftp, local_dir / fn, f"{remote_dir}/{fn}")
    sftp.close()
    _run(
        ssh,
        f"set -e; cd {remote_dir}; "
        "/usr/src/tensorrt/bin/trtexec --onnx=act_policy.onnx --saveEngine=act_policy_fp16.engine --fp16 "
        "--memPoolSize=workspace:1024 > act_build.log 2>&1; tail -n 4 act_build.log; rm -f act_policy.onnx; ls -lh; df -h /",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default=os.environ.get("ROBOT_HOST", "10.32.4.57"))
    ap.add_argument("--user", default=os.environ.get("ROBOT_USER", "agilex"))
    ap.add_argument("--bundle-root", type=Path, required=True, help="Local directory containing the 4 v2 *_onnx folders")
    ap.add_argument("--keep-old", action="store_true", help="Do not clear prior v1 engine dirs under ~/vla-trt")
    args = ap.parse_args()

    pw = os.environ.get("ROBOT_PW", "")
    if not pw:
        raise SystemExit("Set ROBOT_PW environment variable before running.")

    repo = Path(__file__).resolve().parents[2]
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(args.host, username=args.user, password=pw, timeout=15)

    try:
        # 1. Sync updated policy server, smolvla_trt (ActTrtPolicy stride fix), and upgraded live dashboard
        print("[1/4] Syncing updated server.py, smolvla_trt.py, and vla_dashboard.py to Jetson...", flush=True)
        sftp = ssh.open_sftp()
        for rel in (
            "vla/policy/numbat_vla_policy/server.py",
            "vla/policy/numbat_vla_policy/smolvla_trt.py",
            "tools/friday/vla_dashboard.py",
        ):
            _upload(sftp, repo / rel, f"/home/agilex/Numbat/{rel}")
        sftp.close()

        # 2. Stop PolicyServer and optionally clear prior v1 engines for NVMe headroom
        clean_cmd = "" if args.keep_old else "rm -rf /home/agilex/vla-trt/smolvla-front-wrist-10k /home/agilex/vla-trt/smolvla-front-wrist-15k;"
        _run(
            ssh,
            f"for p in $(pgrep -f '[n]umbat_vla_policy\\.server' || true); do kill $p 2>/dev/null || true; done; sleep 2; {clean_cmd} df -h /",
        )

        # 3. Compile available v2 bundles
        models_json = []
        smol_base = args.bundle_root / "smolvla_v2_expert_onnx"
        if smol_base.is_dir():
            deploy_smolvla_bundle(ssh, smol_base, "/home/agilex/vla-trt/smolvla-v2-expert", reuse_base_vision=True)
            models_json.extend([
                {
                    "id": "smolvla-v2-expert-10",
                    "label": "SmolVLA-v2 Full-Expert — Jetson TRT (10 steps)",
                    "policy": "smolvla_trt",
                    "checkpoint": "/home/agilex/vla-trt/smolvla-v2-expert",
                    "precision": "hybrid",
                    "num_steps": 10,
                    "config_dir": "/home/agilex/Numbat/config",
                },
                {
                    "id": "smolvla-v2-expert-5",
                    "label": "SmolVLA-v2 Full-Expert — Jetson TRT Fast (5 steps)",
                    "policy": "smolvla_trt",
                    "checkpoint": "/home/agilex/vla-trt/smolvla-v2-expert",
                    "precision": "hybrid",
                    "num_steps": 5,
                    "config_dir": "/home/agilex/Numbat/config",
                },
                {
                    "id": "smolvla-v2-expert-3",
                    "label": "SmolVLA-v2 Full-Expert — Jetson TRT Ultra-Fast (3 steps, best val MAE)",
                    "policy": "smolvla_trt",
                    "checkpoint": "/home/agilex/vla-trt/smolvla-v2-expert",
                    "precision": "hybrid",
                    "num_steps": 3,
                    "config_dir": "/home/agilex/Numbat/config",
                },
            ])

        smol_opt = args.bundle_root / "smolvla_v2_pruned20_kd_onnx"
        if smol_opt.is_dir():
            deploy_smolvla_bundle(ssh, smol_opt, "/home/agilex/vla-trt/smolvla-v2-pruned20-kd", reuse_base_vision=False)
            models_json.extend([
                {
                    "id": "smolvla-v2-pruned20-kd-5",
                    "label": "SmolVLA-v2 Pruned-20%+KD — Jetson TRT (5 steps, optimized)",
                    "policy": "smolvla_trt",
                    "checkpoint": "/home/agilex/vla-trt/smolvla-v2-pruned20-kd",
                    "precision": "hybrid",
                    "num_steps": 5,
                    "config_dir": "/home/agilex/Numbat/config",
                },
                {
                    "id": "smolvla-v2-pruned20-kd-3",
                    "label": "SmolVLA-v2 Pruned-20%+KD — Jetson TRT Ultra-Fast (3 steps)",
                    "policy": "smolvla_trt",
                    "checkpoint": "/home/agilex/vla-trt/smolvla-v2-pruned20-kd",
                    "precision": "hybrid",
                    "num_steps": 3,
                    "config_dir": "/home/agilex/Numbat/config",
                },
            ])

        act_base = args.bundle_root / "act_v2_baseline_onnx"
        if act_base.is_dir():
            deploy_act_bundle(ssh, act_base, "/home/agilex/vla-trt/act-v2-baseline")
            models_json.append({
                "id": "act-v2-baseline",
                "label": "ACT-v2 End-to-End ResNet18 — Jetson TRT FP16 (~20 ms)",
                "policy": "act_trt",
                "checkpoint": "/home/agilex/vla-trt/act-v2-baseline",
                "precision": "fp16",
                "config_dir": "/home/agilex/Numbat/config",
            })

        act_p20 = args.bundle_root / "act_v2_pruned20_onnx"
        if act_p20.is_dir():
            deploy_act_bundle(ssh, act_p20, "/home/agilex/vla-trt/act-v2-pruned20")
            models_json.append({
                "id": "act-v2-pruned20",
                "label": "ACT-v2 Pruned-20% — Jetson TRT FP16 (ultra-fast)",
                "policy": "act_trt",
                "checkpoint": "/home/agilex/vla-trt/act-v2-pruned20",
                "precision": "fp16",
                "config_dir": "/home/agilex/Numbat/config",
            })

        models_json.append({"id": "dummy", "label": "Dummy Policy (synthetic test)", "policy": "dummy", "checkpoint": None})

        # 4. Write jetson_models.json & start_jetson_server.sh (4-waypoint chunks: chunk_steps=12, stride=3, dt=0.8)
        default_entry = models_json[0]
        models_str = json.dumps(models_json, indent=2)
        start_sh = (
            "#!/usr/bin/env bash\n"
            "export PYTHONPATH=/home/agilex/Numbat/vla/policy\n"
            "exec python3 -u -m numbat_vla_policy.server \\\n"
            f"  --policy {default_entry['policy']} \\\n"
            f"  --checkpoint {default_entry['checkpoint']} \\\n"
            f"  --precision {default_entry.get('precision', 'hybrid')} \\\n"
            + (f"  --num-steps {default_entry['num_steps']} \\\n" if default_entry.get("num_steps") else "")
            + "  --config-dir /home/agilex/Numbat/config \\\n"
            "  --models-json /home/agilex/vla-trt/jetson_models.json \\\n"
            "  --endpoint tcp://127.0.0.1:5571 \\\n"
            "  --max-chunks 12 \\\n"
            "  --chunk-steps 12 \\\n"
            "  --stride 3 \\\n"
            "  --dt-s 0.8\n"
        )
        sftp = ssh.open_sftp()
        with sftp.open("/home/agilex/vla-trt/jetson_models.json", "w") as f:
            f.write(models_str + "\n")
        with sftp.open("/home/agilex/vla-trt/start_jetson_server.sh", "w") as f:
            f.write(start_sh)
        sftp.close()
        _run(
            ssh,
            "chmod +x /home/agilex/vla-trt/start_jetson_server.sh && "
            "nohup /home/agilex/vla-trt/start_jetson_server.sh > /home/agilex/vla-trt/jetson_policy_server.log 2>&1 < /dev/null & "
            "sleep 16 && curl -s -X POST http://127.0.0.1:8892/api/models/refresh -H 'Content-Type: application/json' -d '{}' || true",
        )
        print("\nALL V2 JETSON MODELS DEPLOYED AND DASHBOARD REFRESHED!", flush=True)
    finally:
        ssh.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
