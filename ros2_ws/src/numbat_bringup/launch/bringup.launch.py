"""Full Numbat stack: all six layers in one launch (DEL-01, #68); <layer>:=false leaves one out.

  ros2 launch numbat_bringup bringup.launch.py mock:=true
  ros2 launch numbat_bringup bringup.launch.py mock:=true manipulation:=false
"""
from numbat_bringup.layers import bringup_launch


def generate_launch_description():
    return bringup_launch()
