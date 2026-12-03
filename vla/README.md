# vla/

VLA policy (SmolVLA / X-VLA): pinned environments, recording, fine-tuning, optimization, ROS adapter. Runs in its own environment, never inside the ROS workspace (SYS-03).

- [`env/`](env/): the pinned environments (training on x86-64 GPU/CPU, runtime on the Jetson), their lockfiles and the SmolVLA smoke test (#15).
