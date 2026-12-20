# syntax=docker/dockerfile:1
# Numbat dev container: ROS 2 Jazzy + the packages of the lab container (Nav2, SLAM Toolbox) plus
# robot_localization, apriltag_ros, rosbridge_suite (context/01 §10.1, DEC-001, SYS-03).
#
# Pinning: base image by digest + ROS packages from a dated snapshot of packages.ros.org, so a
# rebuild installs the same versions. Bump both together (docs/dev-setup.md → "Updating the pins").
#
# Targets: dev (headless: build, test, CI) · gui (dev + RViz, rqt)

ARG ROS_BASE_IMAGE=ros:jazzy-ros-base-noble@sha256:c7f97b40c5f31c00622bad14535a1fda6cc4d650f3c4c1b21e898cb68e68f75c

FROM ${ROS_BASE_IMAGE} AS dev
ARG ROS_SNAPSHOT=2026-11-16
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ROS_SNAPSHOT=${ROS_SNAPSHOT}

# ROS apt source → dated snapshot (signed with the ROS snapshot key, committed in docker/)
COPY docker/ros-snapshots-archive-key.asc /tmp/ros-snapshots.asc
RUN gpg --dearmor < /tmp/ros-snapshots.asc > /usr/share/keyrings/ros-snapshots.gpg \
 && rm /tmp/ros-snapshots.asc /etc/apt/sources.list.d/ros2.sources \
 && echo "deb [signed-by=/usr/share/keyrings/ros-snapshots.gpg] http://snapshots.ros.org/jazzy/${ROS_SNAPSHOT}/ubuntu noble main" \
      > /etc/apt/sources.list.d/ros2-snapshot.list \
 && apt-mark hold ros2-apt-source

RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-navigation2 \
      ros-jazzy-nav2-bringup \
      ros-jazzy-slam-toolbox \
      ros-jazzy-robot-localization \
      ros-jazzy-apriltag-ros \
      ros-jazzy-rosbridge-suite \
      ros-jazzy-launch-testing-ament-cmake \
      ros-jazzy-ament-cmake-pytest \
      python3-colcon-common-extensions \
      python3-rosdep \
      python3-pip \
      python3-pytest \
      python3-setuptools \
      python3-yaml \
      python3-jsonschema \
      python3-numpy \
      python3-matplotlib \
      git \
 && rm -rf /var/lib/apt/lists/*

# The base image already ran `rosdep init`; refresh the index for package dependencies.
RUN ([ -f /etc/ros/rosdep/sources.list.d/20-default.list ] || rosdep init) \
 && rosdep update --rosdistro jazzy

# Same layout as the robot: repo cloned into /group/ws/src, built from /group/ws (lab rules, §10.1)
ENV COLCON_DEFAULTS_FILE=/etc/numbat/colcon-defaults.yaml
COPY docker/colcon-defaults.yaml /etc/numbat/colcon-defaults.yaml
COPY docker/entrypoint.sh /numbat_entrypoint.sh
RUN chmod +x /numbat_entrypoint.sh \
 && echo 'source /opt/ros/jazzy/setup.bash; [ -f /group/ws/install/setup.bash ] && source /group/ws/install/setup.bash' >> /root/.bashrc
# Lets `colcon test --retest-until-pass` rerun flaky timing tests (pip, so the cached apt layer
# above is reused: the dated ROS snapshot it was built from is no longer served).
RUN pip install --no-cache-dir --break-system-packages pytest-rerunfailures==14.0
WORKDIR /group/ws
ENTRYPOINT ["/numbat_entrypoint.sh"]
CMD ["bash"]

FROM dev AS gui
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-rviz2 \
      ros-jazzy-rqt \
      ros-jazzy-rqt-common-plugins \
      ros-jazzy-rqt-tf-tree \
      ros-jazzy-nav2-rviz-plugins \
      ros-jazzy-teleop-twist-keyboard \
 && rm -rf /var/lib/apt/lists/*
