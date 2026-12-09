# tools/

Repo tooling and helper scripts (report check, environment checks, fit-test tools).

- [`fit_test.py`](fit_test.py) + [`fit_tests/`](fit_tests/README.md): Navigation fit tests from rosbags (#26), one command each. `amcl` NAV-03 floor-mark error, `drift` NAV-01 loop drift, `tracking` NAV-08 tracking error and controller Hz, `docking` NAV-12 docking error (bag or tape measurements). Output: CSV, plot and successes with a Wilson 95 % CI. Floor marks and docking poses come from `config/arena.yaml` (stops on TBD).
- [`report_check.py`](report_check.py): CI check requiring `reports/<N>-*.md` for the closed issue.
- [`ec06_env_check.py`](ec06_env_check.py): No-`sudo` EC-06 environment check for the lab Jazzy container and Jetson host (#9).
- [`lab_up.sh`](lab_up.sh): One-command lab bring-up (pull, `colcon build --symlink-install`, source, launch layer without `sudo`, #10). Stops if `ROS_DOMAIN_ID` is unset or `0` for `arm`/`record_*`, and for every layer in the lab container (G-15); `--allow-default-domain` overrides.
- [`bag_presets.sh`](bag_presets.sh), [`record_nav.sh`](record_nav.sh), [`record_perception.sh`](record_perception.sh), [`record_vla.sh`](record_vla.sh): Compressed MCAP rosbag presets (#10). Default bag root: `$NUMBAT_BAG_DIR`, else `/group/bags` in the lab container (`/tmp` there is lost when the container is recreated and is not visible from the host), else `/tmp/numbat_bags` (dev container, CI, laptop). Same `ROS_DOMAIN_ID` guard in the lab container.
- [`record_frames.sh`](record_frames.sh): Dataset frame capture (#111) = `bag_presets.sh perception --max-rate 1`. Starts the `numbat_capture` frame_capture node, which keeps colour + depth + camera_info triples with one stamp at most once per second (by capture stamp), and records its `/capture/*` topics instead of the full-rate camera topics. `--max-rate HZ` works on the perception preset too.
- [`capture43/`](capture43/README.md): #43 bulk floor-capture lab helpers (drivers container, deadman web teleop, session recorder with checksums, QA sheets, exclusion manifests, geofenced scripted drive).
- [`lab_common.sh`](lab_common.sh): Shared helpers for the two scripts above. It detects the lab container: `/group` exists but `/etc/numbat/colcon-defaults.yaml` (only in our dev image) does not. Tests override the paths with `NUMBAT_GROUP_DIR` / `NUMBAT_DEV_MARKER`.
