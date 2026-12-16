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
import gc
import importlib
import json
import signal
import socket
import sys
import threading
import time
from pathlib import Path

from . import ipc
from .dummy import DummyPolicy


def load_policy(spec: str, **kwargs):
    if spec == "dummy":
        return DummyPolicy(**kwargs)
    if spec == "smolvla":
        spec = "numbat_vla_policy.smolvla:SmolVlaPolicy"
    elif spec == "smolvla_trt":
        spec = "numbat_vla_policy.smolvla_trt:SmolVlaTrtPolicy"
    elif spec == "act_trt":
        spec = "numbat_vla_policy.smolvla_trt:ActTrtPolicy"
    module, _, name = spec.partition(":")
    cls = getattr(importlib.import_module(module), name)
    return cls(**kwargs)


class PolicyServer:
    def __init__(self, policy, endpoint: str = ipc.DEFAULT_ENDPOINT, *,
                 models: list[dict] | None = None, active_model: str = "",
                 loader_defaults: dict | None = None) -> None:
        self.policy, self.endpoint = policy, endpoint
        self.models: list[dict] = list(models or [])
        self.active_model: str = active_model or (self.models[0]["id"] if self.models else str(policy.info().get("policy", "policy")))
        self._loader_defaults: dict = dict(loader_defaults or {})
        self._sock: socket.socket | None = None
        self._stop = threading.Event()
        self._lock = threading.Lock()       # one inference at a time (one GPU)
        self.requests = 0

    def _current_params(self) -> dict:
        p = self.policy
        return {
            "max_chunks": int(getattr(p, "max_chunks", getattr(p, "episode_chunks", 5))),
            "chunk_steps": int(getattr(p, "chunk_size", 24)),
            "stride": int(getattr(p, "stride", 1)),
            "dt_s": float(getattr(p, "dt_s", 0.9)),
        }

    def _select_model(self, header: dict) -> dict:
        target_id = str(header.get("model") or self.active_model)
        entry = next((m for m in self.models if m["id"] == target_id), None)
        if entry is None:
            raise ValueError(f"unknown model {target_id!r}; available: {[m['id'] for m in self.models]}")
        params = self._current_params()
        for k in ("max_chunks", "chunk_steps", "stride"):
            if header.get(k) is not None:
                params[k] = int(header[k])
        if header.get("dt_s") is not None:
            params["dt_s"] = float(header["dt_s"])

        if target_id == self.active_model and not header.get("force_reload"):
            if hasattr(self.policy, "max_chunks"):
                self.policy.max_chunks = params["max_chunks"]
            if hasattr(self.policy, "chunk_size"):
                self.policy.chunk_size = params["chunk_steps"]
            if hasattr(self.policy, "stride"):
                self.policy.stride = max(1, params["stride"])
            if hasattr(self.policy, "dt_s"):
                self.policy.dt_s = params["dt_s"]
            return {"type": "ok", "active": self.active_model, "reloaded": False,
                    "info": self.policy.info(), "params": self._current_params()}

        # Fast-path for smolvla_trt when only num_steps differs on the same engine dir & precision
        cur_entry = next((m for m in self.models if m["id"] == self.active_model), None)
        if (
            cur_entry is not None
            and not header.get("force_reload")
            and entry.get("policy") == "smolvla_trt"
            and cur_entry.get("policy") == "smolvla_trt"
            and entry.get("checkpoint") == cur_entry.get("checkpoint")
            and entry.get("precision", "hybrid") == cur_entry.get("precision", "hybrid")
            and hasattr(self.policy, "num_steps")
        ):
            if entry.get("num_steps") is not None:
                self.policy.num_steps = int(entry["num_steps"])
            self.policy.max_chunks = params["max_chunks"]
            self.policy.chunk_size = params["chunk_steps"]
            self.policy.stride = max(1, params["stride"])
            self.policy.dt_s = params["dt_s"]
            self.active_model = target_id
            print(f"vla_policy: switched {target_id!r} in-place (num_steps={self.policy.num_steps})", flush=True)
            return {"type": "ok", "active": self.active_model, "reloaded": False,
                    "info": self.policy.info(), "params": self._current_params()}

        print(f"vla_policy: switching model {self.active_model!r} -> {target_id!r}...", flush=True)
        old = self.policy
        self.policy = None
        del old
        gc.collect()
        try:
            import torch  # noqa: PLC0415
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

        spec = entry["policy"]
        if spec == "dummy":
            kwargs = {"delay_ms": 0.0, "episode_chunks": max(1, params["max_chunks"]),
                      "chunk_size": max(1, params["chunk_steps"]), "dt_s": params["dt_s"]}
        elif spec == "smolvla_trt":
            kwargs = {
                "model_dir": entry.get("checkpoint"),
                "precision": entry.get("precision", "hybrid"),
                "num_steps": entry.get("num_steps"),
                "dt_s": params["dt_s"],
                "max_chunks": params["max_chunks"],
                "chunk_steps": params["chunk_steps"],
                "stride": params["stride"],
                "config_dir": entry.get("config_dir") or self._loader_defaults.get("config_dir"),
            }
        elif spec == "act_trt":
            kwargs = {
                "model_dir": entry.get("checkpoint"),
                "precision": entry.get("precision", "fp16"),
                "dt_s": params["dt_s"],
                "max_chunks": params["max_chunks"],
                "chunk_steps": params["chunk_steps"],
                "stride": params["stride"],
                "config_dir": entry.get("config_dir") or self._loader_defaults.get("config_dir"),
            }
        else:
            kwargs = {
                "checkpoint_path": entry.get("checkpoint"),
                "device": self._loader_defaults.get("device"),
                "dt_s": params["dt_s"],
                "max_chunks": params["max_chunks"],
                "chunk_steps": params["chunk_steps"],
                "stride": params["stride"],
            }
        self.policy = load_policy(spec, **kwargs)
        self.active_model = target_id
        print(f"vla_policy: loaded {target_id!r}: {self.policy.info()}", flush=True)
        return {"type": "ok", "active": self.active_model, "reloaded": True,
                "info": self.policy.info(), "params": self._current_params()}

    def handle(self, header: dict, arrays: dict) -> tuple[dict, dict]:
        kind = header.get("type")
        with self._lock:
            if kind == "info":
                return {"type": "info", "active_model": self.active_model, **self.policy.info()}, {}
            if kind == "list_models":
                return {"type": "models", "active": self.active_model, "models": self.models,
                        "info": self.policy.info(), "params": self._current_params()}, {}
            if kind == "select_model":
                return self._select_model(header), {}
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
    ap.add_argument("--stride", type=int, default=1, help="subsample chunk every N steps (smolvla)")
    ap.add_argument("--precision", default="hybrid", help="TensorRT precision profile: hybrid or fp32 (smolvla_trt)")
    ap.add_argument("--num-steps", type=int, default=None, help="override flow-matching steps (smolvla_trt)")
    ap.add_argument("--config-dir", default=None, help="config dir for robot.yaml/objects.yaml (smolvla_trt)")
    ap.add_argument("--models-json", default=None, help="JSON file listing selectable models for dashboard hot-swap")
    args = ap.parse_args(argv)
    models: list[dict] = []
    if args.models_json:
        models = json.loads(Path(args.models_json).read_text(encoding="utf-8"))
    if not models:
        models = [{
            "id": Path(args.checkpoint).parent.name if args.checkpoint else args.policy,
            "label": f"{args.policy} ({args.checkpoint})" if args.checkpoint else args.policy,
            "policy": args.policy,
            "checkpoint": args.checkpoint,
        }]
    active_model = models[0]["id"]
    if args.checkpoint:
        ckpt_resolved = str(Path(args.checkpoint).expanduser().resolve())
        for m in models:
            if m.get("checkpoint") and str(Path(m["checkpoint"]).expanduser().resolve()) == ckpt_resolved:
                active_model = m["id"]
                break
    if args.policy == "dummy":
        kwargs = {"delay_ms": args.dummy_delay_ms, "episode_chunks": args.dummy_chunks,
                  "chunk_size": args.dummy_chunk_size, "dt_s": args.dummy_dt_s}
    elif args.policy == "smolvla" or args.policy.endswith(":SmolVlaPolicy"):
        kwargs = {"checkpoint_path": args.checkpoint, "device": args.device,
                  "dt_s": args.dt_s, "max_chunks": args.max_chunks, "chunk_steps": args.chunk_steps,
                  "stride": args.stride}
    elif args.policy == "smolvla_trt" or args.policy.endswith(":SmolVlaTrtPolicy"):
        kwargs = {"model_dir": args.checkpoint, "precision": args.precision, "num_steps": args.num_steps,
                  "dt_s": args.dt_s, "max_chunks": args.max_chunks, "chunk_steps": args.chunk_steps,
                  "stride": args.stride, "config_dir": args.config_dir}
    elif args.policy == "act_trt" or args.policy.endswith(":ActTrtPolicy"):
        kwargs = {"model_dir": args.checkpoint, "precision": args.precision,
                  "dt_s": args.dt_s, "max_chunks": args.max_chunks, "chunk_steps": args.chunk_steps,
                  "stride": args.stride, "config_dir": args.config_dir}
    else:
        kwargs = {}
    server = PolicyServer(
        load_policy(args.policy, **kwargs),
        args.endpoint,
        models=models,
        active_model=active_model,
        loader_defaults={"device": args.device, "config_dir": args.config_dir},
    )
    signal.signal(signal.SIGTERM, lambda *_: server.stop())
    print(f"vla_policy: {server.policy.info()} on {args.endpoint}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
