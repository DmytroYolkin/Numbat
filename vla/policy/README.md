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
(see the docstring of `server.py`). `SmolVlaPolicy` (`numbat_vla_policy.smolvla:SmolVlaPolicy`, shorthand
`--policy smolvla`) lazy-imports `torch` and `lerobot` so `numbat_vla_policy.ipc` stays dependency-free in ROS.

Tests: `python -m pytest vla/policy/tests` (also run in CI by `tools/ci/pytest_packages.sh`).

## Running the SmolVLA Pick Pilot (GPU Laptop + Robot)

The Jetson Orin Nano on the robot (`7.3 GiB` RAM, CUDA 11.4) does not have enough free disk/runtime for raw PyTorch
SmolVLA inference, so run `numbat-vla-policy` on a **CUDA GPU laptop** on the same lab Wi-Fi and connect the robot's
ROS `numbat_vla_adapter` over TCP.

### 1. Download the trained checkpoint (never commit weights to Git)
Download `smolvla-pick-wrist-92-20261215-105208-wrist-5k-step005000.zip` from the GitHub Release **`vla-pick-wrist-5k-20261215`**
and extract it into the git-ignored `outputs/` directory (see [the training report](../train/smolvla-pick-2026-12-14-report.md) for metrics):

```powershell
mkdir outputs\smolvla-pick-wrist\20261215-105208-wrist-5k -Force
gh release download vla-pick-wrist-5k-20261215 -p "smolvla-pick-wrist-92-20261215-105208-wrist-5k-step005000.zip" -D outputs\smolvla-pick-wrist\20261215-105208-wrist-5k
Expand-Archive outputs\smolvla-pick-wrist\20261215-105208-wrist-5k\smolvla-pick-wrist-92-20261215-105208-wrist-5k-step005000.zip -DestinationPath outputs\smolvla-pick-wrist\20261215-105208-wrist-5k
```

This should leave `outputs/smolvla-pick-wrist/20261215-105208-wrist-5k/pretrained_model/` containing `adapter_model.safetensors`,
`adapter_config.json`, `config.json`, pre/post-processor configs, `tokenizer/`, and `train_config.json`.

### 2. Start the policy server on the GPU laptop
```bash
uv sync --frozen --extra cu126 --project vla/env/train
uv run --frozen --no-sync --project vla/env/train pip install -e vla/policy --no-deps
uv run --frozen --no-sync --project vla/env/train numbat-vla-policy \
  --policy smolvla \
  --checkpoint outputs/smolvla-pick-wrist/20261215-105208-wrist-5k/pretrained_model \
  --chunk-steps 10 \
  --endpoint tcp://0.0.0.0:5571
```
*(Allow inbound TCP port `5571` in Windows Firewall if prompted.)*

### 3. Start the robot side (`agilex@10.32.4.57`)
Keep someone at **E-STOP** whenever the arm is enabled. On the robot (`export ROS_DOMAIN_ID=2`, repo `/home/agilex/Numbat`):
1. Drivers + wrist camera (`/dev/video2`, `mjpeg2rgb`):
   ```bash
   bash tools/friday/drivers_up.sh
   bash tools/friday/robot_shell.sh nav ros2 run usb_cam usb_cam_node_exe --ros-args \
     -r __node:=wrist_cam -r image_raw:=/wrist_camera/image_raw -r camera_info:=/wrist_camera/camera_info \
     -p video_device:=/dev/video2 -p pixel_format:=mjpeg2rgb -p image_width:=640 -p image_height:=480 -p framerate:=30.0
   ```
2. Base-stopped interlock (`transient_local` QoS required by `arm_driver`):
   ```bash
   bash tools/friday/robot_shell.sh arm ros2 topic pub -r 2 \
     --qos-durability transient_local --qos-reliability reliable \
     /interlock/base_stopped std_msgs/msg/Bool "{data: true}"
   ```
3. Guarded `arm_driver` (start slow with `-p speed:=20` for first test) and `numbat_vla_adapter` pointing at
   `tcp://<gpu-laptop-ip>:5571`.
4. Place a **cube**, **glue stick**, **screwdriver**, or **eraser** in the pick zone (all 4 classes trained in the
   297-episode 10k run, using both `base` and `wrist` cameras) and send a pick goal with the recorded instruction
   (e.g. `"pick up the glue stick"`).
