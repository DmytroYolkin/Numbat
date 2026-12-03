# Coordinator -> control page / dashboard (via rosbridge). Published on change and at >= 1 Hz.
# context/01 §3.1 (status), §6 (phases), CTL-04, TSK-02.

std_msgs/Header header

# Task state. "pausing" -> "paused" only after the robot has stopped (CTL-04).
string STATE_IDLE="idle"
string STATE_RUNNING="running"
string STATE_PAUSING="pausing"
string STATE_PAUSED="paused"
string STATE_STOPPING="stopping"   # Stop received: carry pose, returning home (phase 6)

# Phases of context/01 §6 (valid while state != idle). Also used by ActionChunk.phase.
uint8 PHASE_COMMAND=0
uint8 PHASE_WHERE_AM_I=1
uint8 PHASE_SEARCH=2
uint8 PHASE_APPROACH=3
uint8 PHASE_PICK=4
uint8 PHASE_PLACE=5
uint8 PHASE_RETURN=6

# Answer to the last command received (CTL-02: collect while a task runs -> busy).
string REPLY_ACCEPTED="accepted"
string REPLY_BUSY="busy"
string REPLY_REJECTED="rejected"
string REPLY_DUPLICATE="duplicate"   # command_id already seen: ignored

string task_id
string state                  # STATE_*
bool paused                   # true only after pause is confirmed by the robot
uint8 phase                   # PHASE_*
string action                 # TaskCommand.ACTION_COLLECT / ACTION_SORT of the current task
string object_class           # requested class for collect; empty for sort

uint16[] objects_per_box      # sorted objects, index 0 = box 1
uint16 objects_found          # confirmed targets of the requested classes
uint16 objects_unresolved     # gave up after max re-park attempts
uint16 retries

float32 battery_voltage       # V; NaN if unknown
float32 battery_percentage    # 0..100; NaN if unknown

string last_error             # empty if none
string last_command_id
string last_command_reply     # REPLY_*
string last_command_message   # human-readable reason shown on the control page
