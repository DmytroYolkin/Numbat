# Shared helpers for tools/lab_up.sh and tools/bag_presets.sh (#10). Source it; do not run it.
#
# Lab container vs. dev container: both have /group/ws/src (compose.yaml and CI mount the repo at
# /group/ws/src/numbat, same path as on the robot). Only our dev image (docker/Dockerfile) installs
# /etc/numbat/colcon-defaults.yaml; the lab container has no COLCON_DEFAULTS_FILE.
# NUMBAT_GROUP_DIR and NUMBAT_DEV_MARKER override both paths (used by the tests).

NUMBAT_GROUP_DIR="${NUMBAT_GROUP_DIR:-/group}"
NUMBAT_DEV_MARKER="${NUMBAT_DEV_MARKER:-/etc/numbat/colcon-defaults.yaml}"

# True in the lab container (or on the robot): /group exists and this is not our dev image.
numbat_in_lab() {
  [[ -d "$NUMBAT_GROUP_DIR" && ! -e "$NUMBAT_DEV_MARKER" ]]
}

# Default bag root: NUMBAT_BAG_DIR, else /group/bags in the lab, else /tmp/numbat_bags.
# /tmp inside the lab container is lost when the container is recreated and is not visible
# from the host, so lab bags go to the group folder.
numbat_default_bag_root() {
  if [[ -n "${NUMBAT_BAG_DIR:-}" ]]; then
    echo "$NUMBAT_BAG_DIR"
  elif numbat_in_lab; then
    echo "$NUMBAT_GROUP_DIR/bags"
  else
    echo "/tmp/numbat_bags"
  fi
}

# G-15: each robot has its own ROS_DOMAIN_ID. Exit 2 if it is unset or 0, unless $1 == 1
# (--allow-default-domain).
numbat_require_domain_id() {
  local allow="${1:-0}" why="${2:-}"
  if [[ "$allow" -eq 1 || ! "${ROS_DOMAIN_ID:-}" =~ ^0*$ ]]; then
    return 0
  fi
  {
    echo "error: ROS_DOMAIN_ID is ${ROS_DOMAIN_ID:-unset}${why:+ ($why)}."
    echo "  Each robot has its own domain ID (G-15); 0 would mix with other teams' robots."
    echo "  Fix: export ROS_DOMAIN_ID=<robot_id>, or pass --allow-default-domain if you really mean it."
  } >&2
  exit 2
}
