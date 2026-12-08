#!/usr/bin/env bash
exec docker run --rm -it --entrypoint python3 --user 1000:1000 --group-add 20 --group-add 44 --group-add 46 --device /dev/ttyACM0 -v /home/agilex/numbat_lab:/lab ros2-jazzy-limo-arm:20261126 /lab/arm_watch.py
