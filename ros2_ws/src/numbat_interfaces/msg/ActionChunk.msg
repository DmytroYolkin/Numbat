# vla adapter -> arm_driver: one chunk of arm targets from the VLA (context/01 §8.3, VLA-04..06).
# The chunk guards (#56) reject it if the source image is too old (> 500 ms at execution start),
# if goal_id or phase is no longer current, or if any target violates joint limits / workspace.

std_msgs/Header header                # stamp = when the policy produced the chunk
string goal_id                        # Manipulate goal this chunk belongs to
uint8 phase                           # TaskStatus.PHASE_PICK or PHASE_PLACE
builtin_interfaces/Time image_stamp   # capture time of the OLDEST image the policy used
uint32 sequence                       # increases per chunk within a goal
float32 inference_ms                  # policy latency for this chunk (dashboard)

# Joint-position targets in rad (de-normalised by the adapter), one point per control step;
# time_from_start = when to reach the point, relative to execution start.
trajectory_msgs/JointTrajectory trajectory

# Gripper target per trajectory point: 0.0 = closed ... 1.0 = fully open.
float32[] gripper
