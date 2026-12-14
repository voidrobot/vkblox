#include <gtest/gtest.h>

#include <nav2_costmap_2d/cost_values.hpp>
#include <nav2_costmap_2d/costmap_2d.hpp>
#include <nav2_costmap_2d/layered_costmap.hpp>
#include <qublox_msgs/msg/distance_map_slice.hpp>
#include <qublox_nav2/qublox_costmap_layer.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>
#include <tf2_ros/buffer.h>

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
  auto node = std::make_shared<rclcpp_lifecycle::LifecycleNode>("test_qublox_nav2_node");
  tf2_ros::Buffer tf_buffer(node->get_clock());
  nav2_costmap_2d::LayeredCostmap layered("odom", false, false);
  layered.resizeMap(10, 10, 0.5, 0.0, 0.0);

  auto layer = std::make_shared<qublox::nav2::QubloxCostmapLayer>();
  ASSERT_TRUE(layer->isClearable());
  layer->initialize(&layered, "qublox_layer", &tf_buffer, node, nullptr);

  // Publish a 4x4 slice covering [1.0, 3.0) x [1.0, 3.0) at 0.5m resolution (non-zero origin kills - vs +).
  auto pub = node->create_publisher<qublox_msgs::msg::DistanceMapSlice>(
      "/qublox_node/combined_map_slice", rclcpp::SensorDataQoS());
  pub->on_activate();

  qublox_msgs::msg::DistanceMapSlice slice;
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
    if (min_x < 1e5) break;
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
  // Cleared dynamic obstacle (dist = 0.2 > 0) must revert from LETHAL_OBSTACLE to FREE_SPACE
  EXPECT_EQ(master.getCost(3, 3), nav2_costmap_2d::FREE_SPACE);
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
  qublox_msgs::msg::DistanceMapSlice truncated;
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
    if (rmin_x < 5.0) break;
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

}  // namespace
