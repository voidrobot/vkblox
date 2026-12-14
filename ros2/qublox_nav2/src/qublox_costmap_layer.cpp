#include "qublox_nav2/qublox_costmap_layer.hpp"

#include <nav2_costmap_2d/cost_values.hpp>
#include <pluginlib/class_list_macros.hpp>

#include <algorithm>
#include <cmath>

namespace qublox::nav2 {

void QubloxCostmapLayer::onInitialize() {
  auto node = node_.lock();
  if (!node) {
    throw std::runtime_error("QubloxCostmapLayer: failed to lock parent node.");
  }

  declareParameter("enabled", rclcpp::ParameterValue(true));
  declareParameter("qublox_map_slice_topic", rclcpp::ParameterValue(slice_topic_));
  declareParameter("max_obstacle_distance", rclcpp::ParameterValue(max_obstacle_distance_));
  declareParameter("inflation_distance", rclcpp::ParameterValue(inflation_distance_));
  declareParameter("cost_scaling_factor", rclcpp::ParameterValue(cost_scaling_factor_));
  declareParameter("convert_to_binary_costmap", rclcpp::ParameterValue(convert_to_binary_costmap_));

  node->get_parameter(name_ + ".enabled", enabled_);
  node->get_parameter(name_ + ".qublox_map_slice_topic", slice_topic_);
  node->get_parameter(name_ + ".max_obstacle_distance", max_obstacle_distance_);
  node->get_parameter(name_ + ".inflation_distance", inflation_distance_);
  node->get_parameter(name_ + ".cost_scaling_factor", cost_scaling_factor_);
  node->get_parameter(name_ + ".convert_to_binary_costmap", convert_to_binary_costmap_);

  default_value_ = nav2_costmap_2d::NO_INFORMATION;
  matchSize();

  sub_slice_ = node->create_subscription<qublox_msgs::msg::DistanceMapSlice>(
      slice_topic_, rclcpp::SensorDataQoS(),
      std::bind(&QubloxCostmapLayer::on_slice, this, std::placeholders::_1));
  current_ = true;
}

void QubloxCostmapLayer::on_slice(
    const qublox_msgs::msg::DistanceMapSlice::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lock(slice_mutex_);
  latest_slice_ = msg;
}

void QubloxCostmapLayer::reset() {
  std::lock_guard<std::mutex> lock(slice_mutex_);
  latest_slice_.reset();
}

void QubloxCostmapLayer::updateBounds(
    double robot_x, double robot_y, double /*robot_yaw*/,
    double* min_x, double* min_y, double* max_x, double* max_y) {
  if (!enabled_) return;
  if (layered_costmap_->isRolling()) {
    updateOrigin(robot_x - getSizeInMetersX() / 2.0, robot_y - getSizeInMetersY() / 2.0);
  }
  std::lock_guard<std::mutex> lock(slice_mutex_);
  if (!latest_slice_ || latest_slice_->width == 0u || latest_slice_->height == 0u) return;

  const double sx0 = latest_slice_->origin.x;
  const double sy0 = latest_slice_->origin.y;
  const double sx1 = sx0 + static_cast<double>(latest_slice_->width) * latest_slice_->resolution;
  const double sy1 = sy0 + static_cast<double>(latest_slice_->height) * latest_slice_->resolution;

  *min_x = std::min(*min_x, sx0);
  *min_y = std::min(*min_y, sy0);
  *max_x = std::max(*max_x, sx1);
  *max_y = std::max(*max_y, sy1);
}

bool QubloxCostmapLayer::lookup_slice_distance(double wx, double wy, float& dist_out) const {
  if (!latest_slice_ || latest_slice_->resolution <= 0.0f) return false;
  const int gx = static_cast<int>(std::floor((wx - latest_slice_->origin.x) / latest_slice_->resolution));
  const int gy = static_cast<int>(std::floor((wy - latest_slice_->origin.y) / latest_slice_->resolution));
  if (gx < 0 || gy < 0 ||
      gx >= static_cast<int>(latest_slice_->width) ||
      gy >= static_cast<int>(latest_slice_->height)) {
    return false;
  }
  const size_t idx =
      static_cast<size_t>(gy) * static_cast<size_t>(latest_slice_->width) +
      static_cast<size_t>(gx);
  if (idx >= latest_slice_->data.size()) {
    return false;
  }
  const float d = latest_slice_->data[idx];
  if (d <= latest_slice_->unknown_value * 0.5f) {
    return false;
  }
  dist_out = d;
  return true;
}

void QubloxCostmapLayer::updateCosts(
    nav2_costmap_2d::Costmap2D& master_grid,
    int min_i, int min_j, int max_i, int max_j) {
  if (!enabled_) return;
  std::lock_guard<std::mutex> lock(slice_mutex_);
  if (!latest_slice_) return;

  for (int j = min_j; j < max_j; ++j) {
    for (int i = min_i; i < max_i; ++i) {
      double wx = 0.0;
      double wy = 0.0;
      master_grid.mapToWorld(static_cast<unsigned int>(i), static_cast<unsigned int>(j), wx, wy);

      float dist = 0.0f;
      const unsigned int ui = static_cast<unsigned int>(i);
      const unsigned int uj = static_cast<unsigned int>(j);
      if (!lookup_slice_distance(wx, wy, dist)) {
        if (ui < size_x_ && uj < size_y_) {
          setCost(ui, uj, nav2_costmap_2d::NO_INFORMATION);
        }
        continue;
      }

      uint8_t cost = nav2_costmap_2d::FREE_SPACE;
      if (dist <= 0.0f) {
        cost = nav2_costmap_2d::LETHAL_OBSTACLE;
      } else if (!convert_to_binary_costmap_ && dist < max_obstacle_distance_) {
        if (dist <= inflation_distance_) {
          const double factor = std::exp(-cost_scaling_factor_ * dist);
          cost = static_cast<uint8_t>(std::clamp(
              static_cast<int>(std::lround(
                  static_cast<double>(nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE - 1) * factor)),
              1,
              static_cast<int>(nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE - 1)));
        }
      }

      if (ui < size_x_ && uj < size_y_) {
        setCost(ui, uj, cost);
      }
      master_grid.setCost(ui, uj, cost);
    }
  }
}

}  // namespace qublox::nav2

PLUGINLIB_EXPORT_CLASS(qublox::nav2::QubloxCostmapLayer, nav2_costmap_2d::Layer)
