# Coordinator -> control page at task end (phase 6 done). TSK-02: objects per box, failures, duration.

std_msgs/Header header
string task_id
string action                 # TaskCommand.ACTION_*
string object_class           # empty for sort
bool completed                # all requested objects in their boxes and robot home (TSK-01)
bool stopped_by_user

builtin_interfaces/Time start_time
builtin_interfaces/Time end_time
float32 duration_s

uint16[] objects_per_box      # index 0 = box 1
uint16 objects_unresolved
uint16 interventions          # manual help during the run (TSK-01 reporting)

# Failures by cause (TSK-01): parallel arrays, e.g. ["navigation", "perception", "grasp"], [1, 0, 2]
string[] failure_causes
uint16[] failure_counts
