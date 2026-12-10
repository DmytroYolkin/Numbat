# Demo-day runbook and checklist

Step-by-step plan for the live demo, with fallbacks (#86). Context: SAF-02, CTL-05, DEL-08; context/01 §4.2 (exam room), §11.2 (safety).

> **Status: draft.** Written from the tools as they are on main (2026-12-08). Before demo day it needs:
> - a review by all three team members;
> - one rehearsal in the lab that follows it step by step;
> - the open points in §8. **TBD** marks every value the team still has to decide or measure. Durations come from the rehearsal; they are not guessed here.

The general lab rules apply on demo day too ([`lab-runbook.md`](lab-runbook.md)): no `sudo` on the robot, `ROS_DOMAIN_ID` set (G-15), and power-mode snapshot before any timing.

## 1. Roles

One person per role for the whole demo. Nobody swaps roles mid-run.

| Role | Does | Never |
|---|---|---|
| **E-stop** (SAF-02) | Stands next to the robot's **power switch** from power-on to power-off and switches it off on any unsafe motion | leaves the robot or holds the phone |
| **Operator** | Gives the commands (voice, buttons, text), narrates, watches the control page | touches the robot during a run |
| **Tech** | Runs the laptop: bring-up terminals, control server, tunnel, dashboard, fallbacks, backup video | presents while a fallback is being switched |

Names: **TBD** (assign in the review). The presentation itself (DEL-09) is owned personally and not covered here.

## 2. Before demo day

- [ ] **Whole-task runs done and backup video ready (DEL-08, #75).**
  - The video file is stored **locally** on the demo laptop and on a USB stick.
  - Play it once with Wi-Fi off.
  - File name and location: **TBD** (#75).
- [ ] **Software frozen.** The robot and laptop run the commit used in the rehearsal: note its hash here: **TBD**. Build on the robot beforehand (`./tools/lab_up.sh --no-pull …`) so demo day needs no build or download.
- [ ] **Laptop ready:**
  - `pip install -e config -e "laptop[speech]"` done.
  - The speech model is in the local cache, so it isn't downloaded on site.
  - `cloudflared` installed.
  - The self-signed certificate exists in `~/.cache/numbat/tls/` (run `numbat-control --tls` once). **Each phone has accepted it once.**
- [ ] **Charged:** robot battery 100 %, charger packed, laptop and phones charged, power strip packed.
- [ ] **Pack list:**
  - arena wall material and tape;
  - 4 boxes with AprilTags and the home-station tag;
  - floor-mark template;
  - the demo specimens: which ones is **TBD**, see [`config/specimens.yaml`](../config/specimens.yaml);
  - spare tape;
  - HDMI adapter for the projector.
- [ ] **Rehearsal done** with this runbook. Each step's duration is entered in §3.

## 3. Setup on demo day

Do the steps in this order. Record each step's duration in the rehearsal; until then the column says TBD.

| # | Step | How | Done when | Duration |
|---|---|---|---|---|
| 1 | **Rebuild the arena** (§4.2) | 3 × 3 m (± 5 cm, DEC-021), walls ≈ 30 cm high, 1–2 inner walls, corridors ≥ 80 cm. Boxes along one wall with tags facing the robot at camera height; home station near the entrance with ≥ 1 m free floor in front. Positions as in [`config/arena.yaml`](../config/arena.yaml) (#11). Matte floor, no direct sunlight. | Walls, boxes and tags match `arena.yaml` | TBD |
| 2 | **Power on, safety in place** | E-stop person at the power switch. Robot and laptop on one Wi-Fi; the laptop also has internet for the tunnel. `export ROS_DOMAIN_ID=<robot id>` on both. | `ros2 topic list` on the laptop shows the robot's topics | TBD |
| 3 | **Snapshot** | `nvpmodel -q`, `python3 tools/ec06_env_check.py --group-dir /group` ([lab-runbook §3](lab-runbook.md#3-power-mode-check--environment-snapshot)) | Output saved with the day's notes | TBD |
| 4 | **Re-map the arena** (R-10) | SLAM Toolbox mapping run and save the map. Procedure: **TBD** (#31). | New map file saved; walls closed in RViz | TBD |
| 5 | **Bring up the robot** | `./tools/lab_up.sh --no-pull bringup` with the new map (`-- map:=<map.yaml>`). Robot mode is blocked until #68 is verified on the robot. | Every layer running; `ros2 node list` complete | TBD |
| 6 | **Start the control server** | `numbat-control --rosbridge ws://<robot>:9090 --tunnel` prints the HTTPS URL, the access code and a QR code. Open the page on the laptop (`http://127.0.0.1:8080/`) and scan the QR code on the phone. Open `/dashboard` for the projector. | Both pages show **Safety link: on**, link badge green, battery shown | TBD |
| 7 | **Check the command paths** (see §4) | In this order: tunnel → self-signed → dictation → buttons | At least one voice path and the buttons work | TBD |
| 8 | **Dry run** | One short task with one object, then reset | Object in the right box; task report shown | TBD |
| 9 | **Reset for the demo** | Objects on their demo positions, robot on the home station, battery ≥ 20 % ([lab-runbook §1](lab-runbook.md#1-pre-session-checklist)), arm in carry pose | Control page: state `idle`; no error | TBD |

## 4. Command-path checks (CTL-05)

Check each path **without starting a task**, so the robot does not move. Each check has two halves:
- **Speech half:** say or type "pause". With no task running, the laptop's parser answers "No current task: select a task before this command." That proves page → laptop → Whisper → parser, but the command does not reach the robot.
- **Robot half:** link badge green, **Safety link: on**, live battery and state on the page. That proves the laptop ↔ rosbridge ↔ robot link and the heartbeat.

The full command → robot acknowledgement path is exercised by the dry run (§3 step 8).

| Order | Path | Start | Check |
|---|---|---|---|
| 1 | **Cloudflare quick tunnel** (phone mic over HTTPS) | `numbat-control … --tunnel` | On the phone: hold to talk, say "pause". The transcript shows "pause" and the reply is "No current task …". Link badge green |
| 2 | **Self-signed HTTPS on the LAN** (no internet) | Restart with `--tls` instead of `--tunnel`; `--tunnel` already falls back to it by itself when `cloudflared` cannot connect | Phone scans the new QR code: `https://<laptop LAN IP>:<port>/?code=…` (`--port`, default 8080; certificate accepted before demo day). The laptop page is then `https://127.0.0.1:<port>/`. Same check |
| 3 | **Phone dictation** into the page's text box | Any of the above | Dictate "pause" into the text box and send it; same reply |
| 4 | **Buttons** | Any of the above, or the laptop page on `127.0.0.1` | Link badge green and Safety link on; the buttons are used for real in the dry run |

Use the first path that passes for the demo. Note which one in the day's notes.

## 5. During the demo

1. Robot on the home station, state `idle`, E-stop person in place, dashboard on the projector.
2. The operator gives the command: "collect all <class>" or "sort everything", by voice or with the class button. The page shows the reply (`accepted`) and the live phase.
3. Narrate from the control page and the dashboard: phase, objects found, objects per box, retries, battery, achieved rates.
4. **Pause** / **Continue** can be shown at any point. The page shows **Pausing…** until the robot really stands still.
5. At the end the robot returns home and the task report appears (outcome, duration, objects per box, unresolved, interventions). Needs station_align (#30) for the final alignment at home.

Keep at least one control page open the whole time. With no page reaching the robot for 3 s (`robot.yaml timing.contact_loss_pause_s`), the robot pauses and waits for **Continue** (SAF-03).

## 6. Recovery

| Symptom | Action | Then |
|---|---|---|
| **Unsafe motion** (heading for a person, a wall or off the arena) | **E-stop: power switch off.** No discussion first. | Power on, bring up again (§3 steps 5–7), robot back home; restart the task or switch to the video (§7) |
| Control page: link badge red / **Safety link: off** | Robot pauses by itself after 3 s. Reload the page; check the laptop and the tunnel | **Continue** once the link is green |
| Tunnel down during the demo | Keep going on the laptop page (`127.0.0.1`, buttons and text). For phone voice, restart the server with `--tls` (§4 path 2) | Phones reconnect via the self-signed URL |
| Voice rejected or misheard | Repeat closer to the mic, or use the class button / text box | — |
| Pick fails | The coordinator re-parks and retries by itself (`robot.yaml navigation.max_repark_attempts`). After the last retry the object is marked unresolved and the task goes on | Mention it; the report lists the failure cause |
| Robot lost (wrong position on the map, drives oddly) | **Pause**. Re-localise: procedure **TBD** (#33) | **Continue** |
| Arm error or interlock refusal | **Stop**: the robot goes to carry pose and drives home | Restart the manipulation layer; new task |
| Battery below 20 % | **Stop** | Switch to the backup video (§7) |
| Not fixed within **TBD** minutes | Switch to the backup video (§7) | — |

## 7. Backup video (DEL-08)

1. The Tech says so out loud and stops the live run (**Stop**, or the power switch if the robot is in an unsafe state).
2. Play the local video file (§2) full screen, Wi-Fi not needed.
3. The Operator narrates over it using the same phases as the live run.

## 8. Open points before demo day

| Point | Owner / source |
|---|---|
| Role names (§1) | team review |
| Demo specimens and their positions | team decision; [`config/specimens.yaml`](../config/specimens.yaml) |
| Step durations (§3) | rehearsal |
| Time limit before switching to the video (§6) | team decision |
| Re-mapping procedure (§3 step 4) | #31 |
| Robot-mode bring-up (§3 step 5) | #68 (robot part), #32 |
| Re-localisation procedure (§6) | #33 |
| Backup video file and location (§2, §7) | #75 |
| Frozen commit hash (§2) | rehearsal |
| Return home + task report after **Stop** or at the end of a task: needs the `align_station` action (station_align). Without it the coordinator stops with "alignment at home failed" (seen in the desk rehearsal) | #30 |
| Desk rehearsal with the real laptop server on the mock stack: the mock heartbeat must be off, else contact loss is never noticed | #172 |
| Rehearsal date and notes | #86 |

## 9. Printable checklist

**Before demo day:** ☐ backup video local + USB, played offline ☐ commit frozen and built on the robot ☐ laptop installs, speech model cached, `cloudflared`, certificate accepted on each phone ☐ everything charged ☐ pack list ☐ rehearsal done

**Setup:** ☐ arena rebuilt as in `arena.yaml` ☐ E-stop person at the switch ☐ same Wi-Fi, `ROS_DOMAIN_ID` ☐ snapshot saved ☐ re-mapped ☐ bring-up complete ☐ control server: URL, code, QR ☐ laptop + phone pages: Safety link on ☐ dashboard on the projector ☐ command path checked (which one: ____) ☐ dry run ☐ reset: robot home, `idle`, battery ≥ 20 %

**Demo:** ☐ E-stop person in place ☐ one page always open ☐ command → reply `accepted` ☐ report shown at the end

**After:** ☐ robot off, charger in ☐ logs and bags copied ([lab-runbook §7](lab-runbook.md#7-end-of-session-data-copy--teardown)) ☐ notes into the #86 report
