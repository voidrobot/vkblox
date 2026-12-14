cmake_minimum_required(VERSION 3.16)
project(vkblox_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(vkblox_core REQUIRED)
find_package(vkblox_msgs REQUIRED)
find_package(vkblox_ros_common REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(vkblox_ros_lib SHARED
  src/vkblox_node.cpp
)

target_include_directories(vkblox_ros_lib
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(vkblox_ros_lib
  PUBLIC
    vkblox_core::vkblox_core
)

ament_target_dependencies(vkblox_ros_lib
  PUBLIC
    vkblox_msgs
    vkblox_ros_common
    rclcpp
    rclcpp_components
    sensor_msgs
    geometry_msgs
    nav_msgs
    visualization_msgs
    tf2
    tf2_ros
)

rclcpp_components_register_nodes(vkblox_ros_lib "vkblox::ros::VkbloxNode")

add_executable(vkblox_node
  src/vkblox_node_main.cpp
)
target_link_libraries(vkblox_node PRIVATE vkblox_ros_lib)

install(TARGETS vkblox_ros_lib
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS vkblox_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_vkblox_node test/test_vkblox_node.cpp)
  if(TARGET test_vkblox_node)
    target_link_libraries(test_vkblox_node vkblox_ros_lib)
  endif()
endif()

ament_package()
