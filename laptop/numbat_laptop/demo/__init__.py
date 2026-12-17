"""Numbat Mission Control: the demo website that runs the whole robot workflow from the laptop.

It talks to the robot only over the existing HTTP pages, so navigation and VLA code stay unchanged:

- navigation page ``tools/live_nav/numbat_live_dashboard.py`` on port 8888,
- VLA page ``tools/friday/vla_dashboard.py`` on port 8892,
- robot agent ``tools/demo/robot_agent.py`` on port 8893 (release, telemetry, depth image).

Run: ``python -m numbat_laptop.demo --robot 10.32.4.57`` (or ``--fake`` to rehearse without the robot).
"""
