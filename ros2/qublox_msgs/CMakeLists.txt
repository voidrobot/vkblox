cmake_minimum_required(VERSION 3.16)
project(qublox_msgs)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Index3D.msg"
  "msg/MeshBlock.msg"
  "msg/Mesh.msg"
  "msg/VoxelBlock.msg"
  "msg/VoxelBlockLayer.msg"
  "msg/DistanceMapSlice.msg"
  "srv/FilePath.srv"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
