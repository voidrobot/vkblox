cmake_minimum_required(VERSION 3.16)
project(vkblox_nav2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(nav2_costmap_2d REQUIRED)
find_package(pluginlib REQUIRED)
find_package(vkblox_msgs REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/vkblox_costmap_layer.cpp
)

target_include_directories(${PROJECT_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(${PROJECT_NAME}
  rclcpp
  nav2_costmap_2d
  pluginlib
  vkblox_msgs
)

pluginlib_export_plugin_description_file(nav2_costmap_2d vkblox_costmap_layer.xml)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include
)

install(FILES vkblox_costmap_layer.xml
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(rclcpp_lifecycle REQUIRED)
  find_package(tf2_ros REQUIRED)
  ament_add_gtest(test_costmap_layer test/test_costmap_layer.cpp)
  target_link_libraries(test_costmap_layer ${PROJECT_NAME})
  ament_target_dependencies(test_costmap_layer
    rclcpp
    rclcpp_lifecycle
    nav2_costmap_2d
    vkblox_msgs
    tf2_ros
  )
endif()

ament_package()
