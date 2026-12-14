# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

cmake_minimum_required(VERSION 3.20)
project(ventuno_q_segmentation LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(qrb_ros_tensor_list_msgs QUIET)

find_path(TFLITE_C_INCLUDE_DIR NAMES tensorflow/lite/c/c_api.h)
find_path(QNN_TFLITE_DELEGATE_INCLUDE_DIR NAMES QNN/TFLiteDelegate/QnnTFLiteDelegate.h)
find_library(TFLITE_C_LIBRARY NAMES tensorflowlite_c)
find_library(QNN_TFLITE_DELEGATE_LIBRARY NAMES QnnTFLiteDelegate)

# Pure C++ YOLOv8n-seg codec (no ROS dependency)
add_library(yolov8_seg_codec STATIC
  src/yolov8_seg_codec.cpp
)
target_include_directories(yolov8_seg_codec PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(yolov8_seg_codec PUBLIC ${OpenCV_LIBS})
target_compile_options(yolov8_seg_codec PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(yolov8_seg_codec PROPERTIES POSITION_INDEPENDENT_CODE ON)

# rclcpp_components shared library for zero-copy intra-process execution
add_library(ventuno_q_segmentation_component SHARED
  src/segmentation_node.cpp
)
target_include_directories(ventuno_q_segmentation_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ventuno_q_segmentation_component yolov8_seg_codec ${CMAKE_DL_LIBS})
ament_target_dependencies(ventuno_q_segmentation_component
  rclcpp
  rclcpp_components
  sensor_msgs
  std_msgs
)
if(qrb_ros_tensor_list_msgs_FOUND)
  target_compile_definitions(ventuno_q_segmentation_component PUBLIC VKBLOX_HAS_QRB_TENSOR_MSGS=1)
  ament_target_dependencies(ventuno_q_segmentation_component qrb_ros_tensor_list_msgs)
else()
  target_compile_definitions(ventuno_q_segmentation_component PUBLIC VKBLOX_HAS_QRB_TENSOR_MSGS=0)
endif()
if(TFLITE_C_INCLUDE_DIR AND QNN_TFLITE_DELEGATE_INCLUDE_DIR AND TFLITE_C_LIBRARY AND QNN_TFLITE_DELEGATE_LIBRARY)
  target_compile_definitions(ventuno_q_segmentation_component PUBLIC VKBLOX_HAS_TFLITE_QNN=1)
  target_include_directories(ventuno_q_segmentation_component PRIVATE
    ${TFLITE_C_INCLUDE_DIR}
    ${QNN_TFLITE_DELEGATE_INCLUDE_DIR}
  )
  target_link_libraries(ventuno_q_segmentation_component
    ${TFLITE_C_LIBRARY}
    ${QNN_TFLITE_DELEGATE_LIBRARY}
  )
else()
  target_compile_definitions(ventuno_q_segmentation_component PUBLIC VKBLOX_HAS_TFLITE_QNN=0)
endif()
target_compile_options(ventuno_q_segmentation_component PRIVATE -Wall -Wextra -Wpedantic)

rclcpp_components_register_nodes(ventuno_q_segmentation_component
  "ventuno_q_segmentation::SegmentationNode"
)

# Optional standalone executable
add_executable(segmentation_node
  src/segmentation_node_main.cpp
)
target_link_libraries(segmentation_node ventuno_q_segmentation_component)
ament_target_dependencies(segmentation_node rclcpp)
target_compile_options(segmentation_node PRIVATE -Wall -Wextra -Wpedantic)

install(TARGETS ventuno_q_segmentation_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)
install(TARGETS segmentation_node
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY launch/
  DESTINATION share/${PROJECT_NAME}/launch
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_yolov8_seg_codec test/test_yolov8_seg_codec.cpp)
  if(TARGET test_yolov8_seg_codec)
    target_link_libraries(test_yolov8_seg_codec ventuno_q_segmentation_component)
    target_compile_options(test_yolov8_seg_codec PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

ament_export_include_directories(include)
ament_export_libraries(ventuno_q_segmentation_component)
ament_package()
