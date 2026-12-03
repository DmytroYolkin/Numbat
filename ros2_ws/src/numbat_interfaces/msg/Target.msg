# One remembered object in target_memory (NAV-06, context/01 §6 phases 2-4).

string STATE_CANDIDATE="candidate"     # seen, not yet confirmed in enough frames
string STATE_CONFIRMED="confirmed"
string STATE_ATTEMPTED="attempted"     # at least one failed pick; see attempts
string STATE_DONE="done"               # released in its box and verified
string STATE_UNRESOLVED="unresolved"   # given up after max re-park attempts

uint32 id                     # unique within a task
string object_class
string state                  # STATE_*
geometry_msgs/PoseStamped pose   # frame_id = map; position = object centre on the floor
float32 position_std_m        # spread of the merged observations; NaN if one observation
float32 size_mm               # longest side from mask + depth (small blocks, PER-06); NaN if unknown
uint8 attempts                # failed pick attempts
uint16 observations
builtin_interfaces/Time last_seen
