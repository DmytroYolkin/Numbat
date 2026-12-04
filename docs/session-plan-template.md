# Lab Session Plan Template

Copy this template into your session notes or issue comment before each lab session.

## Session Metadata

| Field | Value |
|---|---|
| Date | `<YYYY-MM-DD>` |
| Robot ID / `ROS_DOMAIN_ID` | `<robot-id>` / `<domain-id>` |
| Power mode (`nvpmodel -q`) | `<mode>` |
| Battery start → end (%) | `<100%> → <%>` (charge plan: `<when>`) |
| Team roles | Operator: `<name>` · E-stop (power switch): `<name>` · Logger/Data: `<name>` |

## Ordered Issue Slots

| Slot | Issue # | Task / Goal | Owner | E-stop | Bring-up & Bag Preset | Pass Mark & Data to Bring Back |
|---|---|---|---|---|---|---|
| 1 | `#<N>` | `<e.g. EC-06 check>` | `<name>` | `<name>` | `./tools/lab_up.sh ...` / `record_<preset>.sh` | `<exact metric, logs, bag dir, photos>` |
| 2 | `#<N>` | | | | | |
| 3 | `#<N>` | | | | | |

## End-of-Session Checklist

- [ ] All `ros2 bag record` processes stopped cleanly (`metadata.yaml` present).
- [ ] Arm parked in carry pose; robot powered off and plugged into charger.
- [ ] Bags, logs, and photos copied off the robot via `rsync` (not committed to git).
- [ ] `reports/<N>-*.md` updated with measurements, power mode, and evidence links.
- [ ] Any bugs or spec mismatches logged as separate `type/bug` issues.
