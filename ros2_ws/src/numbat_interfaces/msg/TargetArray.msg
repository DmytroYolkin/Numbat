# target_memory -> coordinator, search_planner, dashboard. Latched (transient local): full list on every change.
std_msgs/Header header        # frame_id = map
Target[] targets
