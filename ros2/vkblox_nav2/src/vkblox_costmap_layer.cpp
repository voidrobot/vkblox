// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox_nav2/vkblox_costmap_layer.hpp"

#include <tf2/utils.h>
#include <nav2_costmap_2d/cost_values.hpp>
#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <cmath>

namespace vkblox::nav2 {

namespace {

struct Rigid2D {
  double tx = 0.0;
  double ty = 0.0;
  double c = 1.0;
  double s = 0.0;

  void apply(double x, double y, double& ox, double& oy) const {
    ox = c * x - s * y + tx;
    oy = s * x + c * y + ty;
  }
};

// Looks up 2D transform target_frame <- source_frame at stamp (with TimePointZero fallback).
bool lookup_rigid_2d(tf2_ros::Buffer* tf_buf, const std::string& target_frame,
                     const std::string& source_frame, const rclcpp::Time& stamp, Rigid2D& out) {
  out = Rigid2D{};
  if (target_frame.empty() || source_frame.empty() || target_frame == source_frame) {
    return true;
  }
  if (tf_buf == nullptr) {
    return false;
  }
  geometry_msgs::msg::TransformStamped t;
  try {
    t = tf_buf->lookupTransform(target_frame, source_frame, stamp);
  } catch (const tf2::TransformException&) {
    try {
      t = tf_buf->lookupTransform(target_frame, source_frame, tf2::TimePointZero);
    } catch (const tf2::TransformException&) {
      return false;
    }
  }
  const auto& q = t.transform.rotation;
  const double yaw = std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  out.tx = t.transform.translation.x;
  out.ty = t.transform.translation.y;
  out.c = std::cos(yaw);
  out.s = std::sin(yaw);
  return true;
}

}  // namespace

void VkbloxCostmapLayer::onInitialize() {
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error("VkbloxCostmapLayer: failed to lock parent node.");
  }

  declareParameter("enabled", rclcpp::ParameterValue(true));
  declareParameter("vkblox_map_slice_topic", rclcpp::ParameterValue(slice_topic_));
  declareParameter("nav2_costmap_global_frame", rclcpp::ParameterValue(nav2_costmap_global_frame_));
  declareParameter("max_obstacle_distance", rclcpp::ParameterValue(max_obstacle_distance_));
  declareParameter("inflation_distance", rclcpp::ParameterValue(inflation_distance_));
  declareParameter("cost_scaling_factor", rclcpp::ParameterValue(cost_scaling_factor_));
  declareParameter("max_cost_value", rclcpp::ParameterValue(max_cost_value_));
  declareParameter("convert_to_binary_costmap", rclcpp::ParameterValue(convert_to_binary_costmap_));

  node->get_parameter(name_ + ".enabled", enabled_);
  node->get_parameter(name_ + ".vkblox_map_slice_topic", slice_topic_);
  node->get_parameter(name_ + ".nav2_costmap_global_frame", nav2_costmap_global_frame_);
  node->get_parameter(name_ + ".max_obstacle_distance", max_obstacle_distance_);
  node->get_parameter(name_ + ".inflation_distance", inflation_distance_);
  node->get_parameter(name_ + ".cost_scaling_factor", cost_scaling_factor_);
  node->get_parameter(name_ + ".max_cost_value", max_cost_value_);
  node->get_parameter(name_ + ".convert_to_binary_costmap", convert_to_binary_costmap_);

  default_value_ = nav2_costmap_2d::NO_INFORMATION;
  matchSize();

  sub_slice_ = node->create_subscription<vkblox_msgs::msg::DistanceMapSlice>(
      slice_topic_, rclcpp::QoS(1),
      [this](const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr& msg) { on_slice(msg); });
  current_ = true;
}

void VkbloxCostmapLayer::on_slice(const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lock(slice_mutex_);
  latest_slice_ = msg;
}

void VkbloxCostmapLayer::reset() {
  std::lock_guard<std::mutex> lock(slice_mutex_);
  latest_slice_.reset();
}

void VkbloxCostmapLayer::updateBounds(double robot_x, double robot_y, double /*robot_yaw*/,
                                      double* min_x, double* min_y, double* max_x, double* max_y) {
  if (!enabled_)
    return;
  if (layered_costmap_->isRolling()) {
    updateOrigin(robot_x - getSizeInMetersX() / 2.0, robot_y - getSizeInMetersY() / 2.0);
  }
  std::lock_guard<std::mutex> lock(slice_mutex_);
  if (!latest_slice_ || latest_slice_->width == 0u || latest_slice_->height == 0u)
    return;

  const double sx0 = latest_slice_->origin.x;
  const double sy0 = latest_slice_->origin.y;
  const double sx1 = sx0 + static_cast<double>(latest_slice_->width) * latest_slice_->resolution;
  const double sy1 = sy0 + static_cast<double>(latest_slice_->height) * latest_slice_->resolution;

  const std::string global_frame = nav2_costmap_global_frame_.empty()
                                       ? layered_costmap_->getGlobalFrameID()
                                       : nav2_costmap_global_frame_;
  Rigid2D T_global_slice{};
  if (lookup_rigid_2d(tf_, global_frame, latest_slice_->header.frame_id,
                      rclcpp::Time(latest_slice_->header.stamp), T_global_slice)) {
    const double cx[4] = {sx0, sx1, sx0, sx1};
    const double cy[4] = {sy0, sy0, sy1, sy1};
    for (int k = 0; k < 4; ++k) {
      double gx = 0.0, gy = 0.0;
      T_global_slice.apply(cx[k], cy[k], gx, gy);
      *min_x = std::min(*min_x, gx);
      *min_y = std::min(*min_y, gy);
      *max_x = std::max(*max_x, gx);
      *max_y = std::max(*max_y, gy);
    }
  } else {
    *min_x = std::min(*min_x, sx0);
    *min_y = std::min(*min_y, sy0);
    *max_x = std::max(*max_x, sx1);
    *max_y = std::max(*max_y, sy1);
  }
}

bool VkbloxCostmapLayer::lookup_slice_distance(double wx, double wy, float& dist_out) const {
  if (!latest_slice_ || latest_slice_->resolution <= 0.0f)
    return false;
  const int gx =
      static_cast<int>(std::floor((wx - latest_slice_->origin.x) / latest_slice_->resolution));
  const int gy =
      static_cast<int>(std::floor((wy - latest_slice_->origin.y) / latest_slice_->resolution));
  if (gx < 0 || gy < 0 || gx >= static_cast<int>(latest_slice_->width) ||
      gy >= static_cast<int>(latest_slice_->height)) {
    return false;
  }
  const size_t idx =
      static_cast<size_t>(gy) * static_cast<size_t>(latest_slice_->width) + static_cast<size_t>(gx);
  if (idx >= latest_slice_->data.size()) {
    return false;
  }
  const float d = latest_slice_->data[idx];
  if (!std::isfinite(d) || std::abs(d - latest_slice_->unknown_value) < 1e-3f) {
    return false;
  }
  dist_out = d;
  return true;
}

void VkbloxCostmapLayer::updateCosts(nav2_costmap_2d::Costmap2D& master_grid, int min_i, int min_j,
                                     int max_i, int max_j) {
  if (!enabled_)
    return;
  std::lock_guard<std::mutex> lock(slice_mutex_);
  if (!latest_slice_)
    return;

  const std::string global_frame = nav2_costmap_global_frame_.empty()
                                       ? layered_costmap_->getGlobalFrameID()
                                       : nav2_costmap_global_frame_;
  Rigid2D T_slice_global{};
  if (!lookup_rigid_2d(tf_, latest_slice_->header.frame_id, global_frame,
                       rclcpp::Time(latest_slice_->header.stamp), T_slice_global)) {
    return;
  }

  for (int j = min_j; j < max_j; ++j) {
    for (int i = min_i; i < max_i; ++i) {
      double wx = 0.0;
      double wy = 0.0;
      master_grid.mapToWorld(static_cast<unsigned int>(i), static_cast<unsigned int>(j), wx, wy);
      double sx = 0.0;
      double sy = 0.0;
      T_slice_global.apply(wx, wy, sx, sy);

      float dist = 0.0f;
      const auto ui = static_cast<unsigned int>(i);
      const auto uj = static_cast<unsigned int>(j);
      if (!lookup_slice_distance(sx, sy, dist)) {
        if (ui < size_x_ && uj < size_y_) {
          setCost(ui, uj, nav2_costmap_2d::NO_INFORMATION);
        }
        continue;
      }

      uint8_t cost = nav2_costmap_2d::FREE_SPACE;
      if (dist <= 0.0f) {
        cost = nav2_costmap_2d::LETHAL_OBSTACLE;
      } else if (!convert_to_binary_costmap_ && dist < max_obstacle_distance_) {
        // Upstream nvblox_costmap_layer.cpp L204-209:
        // inscribed inside inflation_distance, linear decay [inflation_distance,
        // max_obstacle_distance].
        if (dist < inflation_distance_) {
          cost = nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE;
        } else {
          const double span = std::max(1e-6, max_obstacle_distance_ - inflation_distance_);
          const double ratio = 1.0 - (static_cast<double>(dist) - inflation_distance_) / span;
          const int max_c = std::clamp(max_cost_value_, 1, 252);
          cost = static_cast<uint8_t>(
              std::clamp(static_cast<int>(std::lround(ratio * max_c)), 1, max_c));
        }
      }

      if (ui < size_x_ && uj < size_y_) {
        setCost(ui, uj, cost);
      }
    }
  }
  updateWithMax(master_grid, min_i, min_j, max_i, max_j);
}

}  // namespace vkblox::nav2

PLUGINLIB_EXPORT_CLASS(vkblox::nav2::VkbloxCostmapLayer, nav2_costmap_2d::Layer)
