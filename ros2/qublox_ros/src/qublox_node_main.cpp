#include "qublox_ros/qublox_node.hpp"

#include <rclcpp/rclcpp.hpp>

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<qublox::ros::QubloxNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
