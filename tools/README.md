# tools/

Repo tooling and helper scripts (report check, environment checks, fit-test tools).

- [`report_check.py`](report_check.py): CI check requiring `reports/<N>-*.md` for the closed issue.
- [`ec06_env_check.py`](ec06_env_check.py): No-`sudo` EC-06 environment check for the lab Jazzy container and Jetson host (#9).
- [`lab_up.sh`](lab_up.sh): One-command lab bring-up (pull, build, source, launch layer without `sudo`, #10).
- [`bag_presets.sh`](bag_presets.sh), [`record_nav.sh`](record_nav.sh), [`record_perception.sh`](record_perception.sh), [`record_vla.sh`](record_vla.sh): Compressed MCAP rosbag presets (#10).
