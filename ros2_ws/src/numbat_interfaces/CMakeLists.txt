cmake_minimum_required(VERSION 3.8)
project(numbat_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(action_msgs REQUIRED)

set(msg_files
  "msg/TaskCommand.msg"
  "msg/TaskStatus.msg"
  "msg/TaskReport.msg"
  "msg/Detection.msg"
  "msg/DetectionArray.msg"
  "msg/Target.msg"
  "msg/TargetArray.msg"
  "msg/ActionChunk.msg"
)
set(srv_files
  "srv/NextLookout.srv"
  "srv/ApproachPose.srv"
  "srv/UpdateTarget.srv"
  "srv/StartRecording.srv"
)
set(action_files
  "action/Manipulate.action"
  "action/AlignStation.action"
)

rosidl_generate_interfaces(${PROJECT_NAME}
  ${msg_files} ${srv_files} ${action_files}
  DEPENDENCIES builtin_interfaces std_msgs geometry_msgs sensor_msgs trajectory_msgs action_msgs
)
ament_export_dependencies(rosidl_default_runtime)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  # Python types importable/constructible; generated C++ headers installed (C++ type support is compiled by rosidl)
  ament_add_pytest_test(test_python_types test/test_python_types.py TIMEOUT 60
    ENV "NUMBAT_INTERFACES_INCLUDE=${CMAKE_INSTALL_PREFIX}/include/${PROJECT_NAME}/${PROJECT_NAME}")
endif()

ament_package()
