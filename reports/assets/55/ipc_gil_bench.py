"""#55 evidence: bare IPC round trip (no ROS) with 0/1/3 busy Python threads in the client process (GIL test).

Run from the repo root:  for b in 0 1 3; do python3 reports/assets/55/ipc_gil_bench.py $b; done
"""
import subprocess, sys, time, os, threading, numpy as np
sys.path.insert(0, "vla/policy")
from numbat_vla_policy import ipc
busy = int(sys.argv[1]); sock = f"/tmp/b{busy}.sock"; ep = "unix://" + sock
if os.path.exists(sock): os.unlink(sock)
p = subprocess.Popen([sys.executable, "-m", "numbat_vla_policy.server", "--endpoint", ep], env=dict(os.environ, PYTHONPATH="vla/policy"), stdout=subprocess.DEVNULL)
while not os.path.exists(sock): time.sleep(0.05)
stop = False
def spin():
    x = 0
    while not stop: x += 1
for _ in range(busy): threading.Thread(target=spin, daemon=True).start()
c = ipc.Client(ep); img = np.zeros((480, 640, 3), np.uint8); o = []
for i in range(200):
    t = time.perf_counter()
    r, _ = c.request({"type": "infer", "goal_id": "g", "phase": 4, "instruction": "x", "joints": [0]*6, "gripper": 1, "image_stamps_ns": {}}, {"wrist": img})
    o.append((time.perf_counter() - t) * 1000 - r["inference_ms"]); time.sleep(0.02)
stop = True; o.sort(); print(f"busy threads {busy}: p50 {o[100]:.2f} p90 {o[180]:.2f} p99 {o[198]:.2f} max {o[-1]:.2f} ms")
p.terminate()
