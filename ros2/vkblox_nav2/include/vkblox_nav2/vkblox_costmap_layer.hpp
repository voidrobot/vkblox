// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <nav2_costmap_2d/costmap_layer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <vkblox_msgs/msg/distance_map_slice.hpp>

#include <mutex>
#include <string>

namespace vkblox::nav2 {

class VkbloxCostmapLayer : public nav2_costmap_2d::CostmapLayer {
 public:
  VkbloxCostmapLayer() = default;
  ~VkbloxCostmapLayer() override = default;

  void onInitialize() override;
  void updateBounds(double robot_x, double robot_y, double robot_yaw, double* min_x, double* min_y,
                    double* max_x, double* max_y) override;
  void updateCosts(nav2_costmap_2d::Costmap2D& master_grid, int min_i, int min_j, int max_i,
                   int max_j) override;
  void reset() override;
  bool isClearable() override { return true; }

 private:
  void on_slice(const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr& msg);
  bool lookup_slice_distance(double wx, double wy, float& dist_out) const;

  std::string slice_topic_ = "/vkblox_node/combined_map_slice";
  std::string nav2_costmap_global_frame_;
  double max_obstacle_distance_ = 1.0;
  double inflation_distance_ = 0.5;
  double cost_scaling_factor_ = 5.0;
  int max_cost_value_ = 252;
  bool convert_to_binary_costmap_ = true;

  rclcpp::Subscription<vkblox_msgs::msg::DistanceMapSlice>::SharedPtr sub_slice_;
  mutable std::mutex slice_mutex_;
  vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr latest_slice_;
};

}  // namespace vkblox::nav2
