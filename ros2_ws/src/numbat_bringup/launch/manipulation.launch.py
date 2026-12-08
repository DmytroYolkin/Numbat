"""Numbat 'manipulation' layer (DEL-01, #68). Arguments and contents: numbat_bringup/README.md.

  ros2 launch numbat_bringup manipulation.launch.py mock:=true
"""
from numbat_bringup.layers import layer_launch


def generate_launch_description():
    return layer_launch("manipulation")
