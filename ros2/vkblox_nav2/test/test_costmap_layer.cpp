// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include <gtest/gtest.h>

#include <tf2_ros/buffer.h>
#include <nav2_costmap_2d/cost_values.hpp>
#include <nav2_costmap_2d/costmap_2d.hpp>
#include <nav2_costmap_2d/layered_costmap.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <vkblox_msgs/msg/distance_map_slice.hpp>
#include <vkblox_nav2/vkblox_costmap_layer.hpp>

#include <chrono>
#include <cmath>
#include <memory>
#include <thread>

namespace {

class CostmapLayerFixture : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    if (!rclcpp::ok()) {
      rclcpp::init(0, nullptr);
    }
  }
  static void TearDownTestSuite() {
    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }
  }
};

TEST_F(CostmapLayerFixture, BoundsCostsInflationUnknownAndReset) {
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("test_vkblox_nav2_node");
  tf2_ros::Buffer tf_buffer(node->get_clock());
  nav2_costmap_2d::LayeredCostmap layered("odom", false, false);
  layered.resizeMap(10, 10, 0.5, 0.0, 0.0);

  auto layer = std::make_shared<vkblox::nav2::VkbloxCostmapLayer>();
  ASSERT_TRUE(layer->isClearable());
  layer->initialize(&layered, "vkblox_layer", &tf_buffer, node, nullptr);

  // Publish a 4x4 slice covering [1.0, 3.0) x [1.0, 3.0) at 0.5m resolution (non-zero origin kills
  // - vs +).
  auto pub = node->create_publisher<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/combined_map_slice", rclcpp::QoS(1));
  pub->on_activate();

  vkblox_msgs::msg::DistanceMapSlice slice;
  slice.resolution = 0.5f;
  slice.width = 4;
  slice.height = 4;
  slice.origin.x = 1.0;
  slice.origin.y = 1.0;
  slice.origin.z = 0.2;
  slice.unknown_value = -1000.0f;
  slice.data.assign(16, slice.unknown_value);

  // Slice cell (0,0) -> master cell (2,2): dist = 0.0 -> LETHAL_OBSTACLE
  slice.data[0 * 4 + 0] = 0.0f;
  // Slice cell (1,0) -> master cell (3,2): dist = -0.05 -> LETHAL_OBSTACLE
  slice.data[0 * 4 + 1] = -0.05f;
  // Slice cell (2,0) -> master cell (4,2): dist = 0.2 -> inflated cost
  slice.data[0 * 4 + 2] = 0.2f;
  // Slice cell (3,0) -> master cell (5,2): dist = 0.8 (> inflation_distance 0.5) -> FREE_SPACE
  slice.data[0 * 4 + 3] = 0.8f;
  // Slice cell (0,1) -> master cell (2,3): unknown_value (-1000.0) -> untouched
  slice.data[1 * 4 + 0] = -1000.0f;
  // Slice cell (1,1) -> master cell (3,3): dist = 0.2, master already LETHAL -> must NOT downgrade
  slice.data[1 * 4 + 1] = 0.2f;
  // Slice cell (2,1) -> master cell (4,3): dist = 0.5 (exact inflation_distance) -> inflated (> 0)
  slice.data[1 * 4 + 2] = 0.5f;

  // Deliver message via executor spin
  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  double min_x = 1e6, min_y = 1e6, max_x = -1e6, max_y = -1e6;
  for (int attempt = 0; attempt < 20; ++attempt) {
    pub->publish(slice);
    exec.spin_some(std::chrono::milliseconds(10));
    layer->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y);
    if (min_x < 1e5)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  ASSERT_NEAR(min_x, 1.0, 1e-6);
  ASSERT_NEAR(min_y, 1.0, 1e-6);
  ASSERT_NEAR(max_x, 3.0, 1e-6);
  ASSERT_NEAR(max_y, 3.0, 1e-6);

  // Prepare master costmap initialized to NO_INFORMATION
  nav2_costmap_2d::Costmap2D master(10, 10, 0.5, 0.0, 0.0, nav2_costmap_2d::NO_INFORMATION);
  master.setCost(3, 3, nav2_costmap_2d::LETHAL_OBSTACLE);
  master.setCost(2, 3, 100);  // Pre-existing cost under unknown slice cell

  layer->updateCosts(master, 0, 0, 10, 10);

  EXPECT_EQ(master.getCost(2, 2), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(master.getCost(3, 2), nav2_costmap_2d::LETHAL_OBSTACLE);

  // Default convert_to_binary_costmap=true matches upstream NvbloxCostmapLayer:
  // positive ESDF cells clear to FREE_SPACE (including previously LETHAL dynamic obstacles).
  EXPECT_EQ(master.getCost(4, 2), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(master.getCost(5, 2), nav2_costmap_2d::FREE_SPACE);
  EXPECT_EQ(master.getCost(4, 3), nav2_costmap_2d::FREE_SPACE);

  // Unknown slice cell must preserve existing cost (100)
  EXPECT_EQ(master.getCost(2, 3), 100);
  // Pre-existing LETHAL_OBSTACLE from another layer must not be downgraded under updateWithMax
  EXPECT_EQ(master.getCost(3, 3), nav2_costmap_2d::LETHAL_OBSTACLE);
  // Out-of-slice cells (0, 0) and (8, 8) remain NO_INFORMATION
  EXPECT_EQ(master.getCost(0, 0), nav2_costmap_2d::NO_INFORMATION);
  EXPECT_EQ(master.getCost(8, 8), nav2_costmap_2d::NO_INFORMATION);

  // Reset clears latest slice
  layer->reset();
  double rmin_x = 10.0, rmin_y = 10.0, rmax_x = -10.0, rmax_y = -10.0;
  layer->updateBounds(0.0, 0.0, 0.0, &rmin_x, &rmin_y, &rmax_x, &rmax_y);
  EXPECT_DOUBLE_EQ(rmin_x, 10.0);
  EXPECT_DOUBLE_EQ(rmax_x, -10.0);

  // Malformed slice (width * height > data.size()) must NOT read out of bounds
  vkblox_msgs::msg::DistanceMapSlice truncated;
  truncated.resolution = 0.5f;
  truncated.width = 4;
  truncated.height = 4;
  truncated.origin.x = 1.0;
  truncated.origin.y = 1.0;
  truncated.unknown_value = -1000.0f;
  truncated.data = {0.0f, 0.0f};  // Only 2 elements instead of 16
  for (int attempt = 0; attempt < 20; ++attempt) {
    pub->publish(truncated);
    exec.spin_some(std::chrono::milliseconds(10));
    rmin_x = 10.0;
    layer->updateBounds(0.0, 0.0, 0.0, &rmin_x, &rmin_y, &rmax_x, &rmax_y);
    if (rmin_x < 5.0)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  nav2_costmap_2d::Costmap2D guard_master(10, 10, 0.5, 0.0, 0.0, nav2_costmap_2d::NO_INFORMATION);
  layer->updateCosts(guard_master, 0, 0, 10, 10);
  // First 2 valid cells become LETHAL; truncated cells (e.g. (4,2) -> idx 2) remain NO_INFORMATION
  EXPECT_EQ(guard_master.getCost(2, 2), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(guard_master.getCost(3, 2), nav2_costmap_2d::LETHAL_OBSTACLE);
  EXPECT_EQ(guard_master.getCost(4, 2), nav2_costmap_2d::NO_INFORMATION);
  EXPECT_EQ(guard_master.getCost(5, 5), nav2_costmap_2d::NO_INFORMATION);
}

TEST_F(CostmapLayerFixture, NonBinaryLinearInterpolationAndNonIdentityTf) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"vkblox_layer.convert_to_binary_costmap", false},
      {"vkblox_layer.inflation_distance", 0.2},
      {"vkblox_layer.max_obstacle_distance", 0.6},
      {"vkblox_layer.max_cost_value", 252},
      {"vkblox_layer.nav2_costmap_global_frame", "odom"},
  });
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("test_vkblox_nav2_nonbin", opts);
  tf2_ros::Buffer tf_buffer(node->get_clock());
  tf_buffer.setUsingDedicatedThread(false);

  // Inject static TF odom -> map with translation (1.0, 0.5) and 0 yaw
  geometry_msgs::msg::TransformStamped tf_msg;
  tf_msg.header.stamp = rclcpp::Time(0, 0, RCL_ROS_TIME);
  tf_msg.header.frame_id = "odom";
  tf_msg.child_frame_id = "map";
  tf_msg.transform.translation.x = 1.0;
  tf_msg.transform.translation.y = 0.5;
  tf_msg.transform.rotation.w = 1.0;
  ASSERT_TRUE(tf_buffer.setTransform(tf_msg, "test_authority", true));

  nav2_costmap_2d::LayeredCostmap layered("odom", false, false);
  layered.resizeMap(10, 10, 0.5, 0.0, 0.0);

  auto layer = std::make_shared<vkblox::nav2::VkbloxCostmapLayer>();
  layer->initialize(&layered, "vkblox_layer", &tf_buffer, node, nullptr);

  auto pub = node->create_publisher<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/combined_map_slice", rclcpp::QoS(1));
  pub->on_activate();

  // 5x1 slice in "map" frame at origin (0.0, 0.0) -> in "odom" frame covers x in [1.0, 3.5), y in
  // [0.5, 1.0)
  vkblox_msgs::msg::DistanceMapSlice slice;
  slice.header.frame_id = "map";
  slice.resolution = 0.5f;
  slice.width = 5;
  slice.height = 1;
  slice.origin.x = 0.0;
  slice.origin.y = 0.0;
  slice.unknown_value = 1000.0f;
  slice.data = {0.0f, 0.1f, 0.3f, 0.7f, 1000.0f};

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(node->get_node_base_interface());
  double min_x = 1e6, min_y = 1e6, max_x = -1e6, max_y = -1e6;
  for (int attempt = 0; attempt < 20; ++attempt) {
    pub->publish(slice);
    exec.spin_some(std::chrono::milliseconds(10));
    layer->updateBounds(0.0, 0.0, 0.0, &min_x, &min_y, &max_x, &max_y);
    if (min_x < 1e5)
      break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_NEAR(min_x, 1.0, 1e-4);
  ASSERT_NEAR(min_y, 0.5, 1e-4);
  ASSERT_NEAR(max_x, 3.5, 1e-4);
  ASSERT_NEAR(max_y, 1.0, 1e-4);

  nav2_costmap_2d::Costmap2D master(10, 10, 0.5, 0.0, 0.0, nav2_costmap_2d::NO_INFORMATION);
  master.setCost(6, 1, 77);  // under unknown cell (idx 4) -> must remain 77
  layer->updateCosts(master, 0, 0, 10, 10);

  // cell (2,1) -> slice (0,0) dist=0.0 -> LETHAL_OBSTACLE (254)
  EXPECT_EQ(master.getCost(2, 1), nav2_costmap_2d::LETHAL_OBSTACLE);
  // cell (3,1) -> slice (1,0) dist=0.1 < inflation_distance(0.2) -> INSCRIBED_INFLATED_OBSTACLE
  // (253)
  EXPECT_EQ(master.getCost(3, 1), nav2_costmap_2d::INSCRIBED_INFLATED_OBSTACLE);
  // cell (4,1) -> slice (2,0) dist=0.3 in [0.2, 0.6) -> asymmetric linear (1 - (0.3-0.2)/0.4) * 252
  // = 189
  EXPECT_NEAR(static_cast<int>(master.getCost(4, 1)), 189, 2);
  // cell (5,1) -> slice (3,0) dist=0.7 >= 0.6 -> FREE_SPACE (0)
  EXPECT_EQ(master.getCost(5, 1), nav2_costmap_2d::FREE_SPACE);
  // cell (6,1) -> slice (4,0) unknown_value (1000.0) -> preserved (77)
  EXPECT_EQ(master.getCost(6, 1), 77);
}

}  // namespace
