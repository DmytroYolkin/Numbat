"""vla_policy process: serves a policy over numbat_vla_policy.ipc (runs in the VLA environment, SYS-03).

    python -m numbat_vla_policy.server --policy dummy                      # tests, mock runs
    python -m numbat_vla_policy.server --policy mypkg.mymodule:MyPolicy --endpoint tcp://127.0.0.1:5571

A policy is any object with
    info() -> {"policy": str, "chunk_size": int, "dt_s": float, "units": "rad" | "normalized"}
    reset(goal_id: str, instruction: str) -> None
    infer(obs: dict) -> {"positions": [[6]...], "gripper": [...], "done": bool, "outcome": str, "reason": str}
obs = {"goal_id", "phase", "instruction", "joints" (6 rad), "gripper" (0..1), "images": {"wrist": HxWx3 uint8, ...},
       "image_stamps_ns": {...}}. The server adds inference_ms and dt_s/units to every chunk.
"""
from __future__ import annotations

import argparse
import importlib
import signal
import socket
import sys
import threading
import time

from . import ipc
from .dummy import DummyPolicy


def load_policy(spec: str, **kwargs):
    if spec == "dummy":
        return DummyPolicy(**kwargs)
    if spec == "smolvla":
        spec = "numbat_vla_policy.smolvla:SmolVlaPolicy"
    module, _, name = spec.partition(":")
    cls = getattr(importlib.import_module(module), name)
    return cls(**kwargs)


class PolicyServer:
    def __init__(self, policy, endpoint: str = ipc.DEFAULT_ENDPOINT) -> None:
        self.policy, self.endpoint = policy, endpoint
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()       # one inference at a time (one GPU)
        self.requests = 0

    def handle(self, header: dict, arrays: dict) -> tuple[dict, dict]:
        kind = header.get("type")
        with self._lock:
            if kind == "info":
                return {"type": "info", **self.policy.info()}, {}
            if kind == "reset":
                self.policy.reset(header.get("goal_id", ""), header.get("instruction", ""))
                return {"type": "ok"}, {}
            if kind == "infer":
                obs = {k: header.get(k) for k in ("goal_id", "phase", "instruction", "joints", "gripper", "image_stamps_ns")}
                obs["images"] = arrays
                t0 = time.perf_counter()
                out = self.policy.infer(obs)
                ms = (time.perf_counter() - t0) * 1000.0
                info = self.policy.info()
                return {"type": "chunk", "goal_id": header.get("goal_id", ""), "inference_ms": ms,
                        "dt_s": info["dt_s"], "units": info["units"], "positions": out["positions"],
                        "gripper": out["gripper"], "done": bool(out.get("done", False)),
                        "outcome": out.get("outcome", ""), "reason": out.get("reason", "")}, {}
        return {"type": "error", "reason": f"unknown request type {kind!r}"}, {}

    def _serve_conn(self, conn: socket.socket) -> None:
        with conn:
            while not self._stop.is_set():
                try:
                    header, arrays = ipc.recv_message(conn)
                except (ipc.IPCError, OSError):
                    return
                try:
                    reply, blobs = self.handle(header, arrays)
                except Exception as exc:  # noqa: BLE001 — report policy errors to the adapter
                    reply, blobs = {"type": "error", "reason": f"{type(exc).__name__}: {exc}"}, {}
                self.requests += 1
                try:
                    ipc.send_message(conn, reply, blobs)
                except OSError:
                    return

    def serve_forever(self, ready: threading.Event | None = None) -> None:
        self._sock = ipc.listen(self.endpoint)
        self._sock.settimeout(0.2)
        if ready is not None:
            ready.set()
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.settimeout(None)
            threading.Thread(target=self._serve_conn, args=(conn,), daemon=True).start()
        self._sock.close()

    def start(self) -> threading.Thread:
        """Serve in a background thread (tests); returns once the socket is listening."""
        ready = threading.Event()
        t = threading.Thread(target=self.serve_forever, args=(ready,), daemon=True)
        t.start()
        if not ready.wait(5):
            raise ipc.IPCError(f"policy server did not start on {self.endpoint}")
        return t

    def stop(self) -> None:
        self._stop.set()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="numbat-vla-policy", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="dummy", help="'dummy' or module:Class")
    ap.add_argument("--endpoint", default=ipc.DEFAULT_ENDPOINT)
    ap.add_argument("--dummy-delay-ms", type=float, default=0.0, help="simulated inference time (dummy only)")
    ap.add_argument("--dummy-chunks", type=int, default=3, help="chunks per episode before done (dummy only)")
    ap.add_argument("--dummy-chunk-size", type=int, default=10, help="steps per chunk (dummy only)")
    ap.add_argument("--dummy-dt-s", type=float, default=0.05, help="seconds per step (dummy only)")
    ap.add_argument("--checkpoint", default=None, help="path to pretrained_model dir (smolvla)")
    ap.add_argument("--device", default=None, help="torch device, e.g. cuda or cpu (smolvla)")
    ap.add_argument("--dt-s", type=float, default=0.1, help="seconds per step (smolvla)")
    ap.add_argument("--max-chunks", type=int, default=20, help="max chunks before done; 0 disables (smolvla)")
    ap.add_argument("--chunk-steps", type=int, default=None, help="override action chunk length (smolvla)")
    args = ap.parse_args(argv)
    if args.policy == "dummy":
        kwargs = {"delay_ms": args.dummy_delay_ms, "episode_chunks": args.dummy_chunks,
                  "chunk_size": args.dummy_chunk_size, "dt_s": args.dummy_dt_s}
    elif args.policy == "smolvla" or args.policy.endswith(":SmolVlaPolicy"):
        kwargs = {"checkpoint_path": args.checkpoint, "device": args.device,
                  "dt_s": args.dt_s, "max_chunks": args.max_chunks, "chunk_steps": args.chunk_steps}
    else:
        kwargs = {}
    server = PolicyServer(load_policy(args.policy, **kwargs), args.endpoint)
    signal.signal(signal.SIGTERM, lambda *_: server.stop())
    print(f"vla_policy: {server.policy.info()} on {args.endpoint}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
