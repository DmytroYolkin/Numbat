# Structured command: laptop control server (parser or button) -> rosbridge -> coordinator.
# context/01 §3.2; CTL-02: every command has a unique ID and names the task it applies to,
# so a repeated or late request is never applied twice.

string ACTION_COLLECT="collect"    # collect all <object_class>
string ACTION_SORT="sort"          # sort everything (all classes, each to its own box)
string ACTION_PAUSE="pause"
string ACTION_CONTINUE="continue"  # parser maps "resume" -> continue (CTL-03)
string ACTION_STOP="stop"          # parser maps "cancel" -> stop (CTL-03)

string SCOPE_ALL="all"

string SOURCE_VOICE="voice"
string SOURCE_BUTTON="button"
string SOURCE_TEXT="text"

string command_id         # unique per request (UUID4); duplicates are ignored by the coordinator
string task_id            # task the command applies to; empty for collect/sort = start a new task
string action             # one of ACTION_*
string object_class       # class name from config/objects.yaml ("class" is a reserved word); empty unless collect
string scope              # SCOPE_ALL for collect/sort, else empty
string source             # SOURCE_*
builtin_interfaces/Time stamp   # creation time on the laptop: end of speech or button press (SPE-02 timing)
