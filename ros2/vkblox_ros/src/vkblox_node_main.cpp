// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox_ros/vkblox_node.hpp"

#include <rclcpp/rclcpp.hpp>

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<vkblox::ros::VkbloxNode>();
  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 4);
  exec.add_node(node);
  exec.spin();
  rclcpp::shutdown();
  return 0;
}
