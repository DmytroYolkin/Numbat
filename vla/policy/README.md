# vla/policy — policy process and local IPC (#55)

`numbat-vla-policy` runs the VLA policy as its own process, in the VLA environment (`vla/env/`). The ROS
adapter (`ros2_ws/src/numbat_vla_adapter`) talks to it over a local stream socket (SYS-03). The package
needs the standard library and numpy only, so the ROS image can import its `ipc` module without any ML
libraries.

```bash
pip install -e vla/policy
numbat-vla-policy --policy dummy                                   # tests, mock runs
numbat-vla-policy --policy mypkg.policy:SmolVlaPolicy --endpoint tcp://127.0.0.1:5571
```

| File | Content |
|---|---|
| `numbat_vla_policy/ipc.py` | Frame format, `Client`, `listen`. Unix socket `unix:///tmp/numbat_vla.sock` by default, or TCP on localhost when adapter and policy run in different containers. |
| `numbat_vla_policy/server.py` | `PolicyServer`: one inference at a time; adds `inference_ms`, `dt_s` and `units` to every chunk. |
| `numbat_vla_policy/dummy.py` | `DummyPolicy`: steps toward a fixed pose, closes the gripper on pick and opens it on place, reports done after N chunks. It checks the observation, so adapter bugs fail the tests. |

**Frame:** `uint32` header length (big-endian), then the JSON header, then raw blobs. Images are sent as raw
bytes, never base64. Size and dtype checks limit headers to 1 MiB and each blob to 64 MiB.

**Messages**

| Request | Reply |
|---|---|
| `info` | `policy`, `chunk_size`, `dt_s`, `units` (`rad` or `normalized`) |
| `reset` with `goal_id`, `instruction` | `ok` |
| `infer` with `goal_id`, `phase` (4 pick / 5 place), `instruction`, `joints` (6 values, rad), `gripper` (0–1), `image_stamps_ns`, and image blobs `wrist` (and optionally `base`) of shape H×W×3 uint8 | `chunk` with `positions` (N × 6), `gripper` (N), `dt_s`, `units`, `inference_ms`, `done`, `outcome`, `reason` |

Any error comes back as `{"type": "error", "reason": ...}`.

**Policy interface:** a policy is any class with `info()`, `reset(goal_id, instruction)` and `infer(obs)`
(see the docstring of `server.py`). The real SmolVLA / X-VLA wrapper is added with the fine-tuned model
(#58 onward) and loaded with `--policy module:Class`.

Tests: `python -m pytest vla/policy/tests` (also run in CI by `tools/ci/pytest_packages.sh`).
