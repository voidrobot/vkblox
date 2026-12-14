// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include <gtest/gtest.h>

#include "vkblox_ros/vkblox_node.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/point_field.hpp>
#include <tf2_msgs/msg/tf_message.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <vkblox_msgs/msg/distance_map_slice.hpp>
#include <vkblox_msgs/msg/mesh.hpp>
#include <vkblox_msgs/msg/voxel_block_layer.hpp>
#include <vkblox_msgs/srv/file_path.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <numbers>
#include <thread>
#include <vector>

namespace {

class VkbloxNodeFixture : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    // Isolate unit tests from any live Isaac Sim / ROS nodes on domain 0.
    setenv("ROS_DOMAIN_ID", "77", 1);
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

sensor_msgs::msg::CameraInfo make_camera_info(uint32_t w, uint32_t h, const std::string& frame,
                                              const rclcpp::Time& stamp) {
  sensor_msgs::msg::CameraInfo info;
  info.header.stamp = stamp;
  info.header.frame_id = frame;
  info.width = w;
  info.height = h;
  info.k = {60.0, 0.0, static_cast<double>(w) * 0.5, 0.0, 60.0, static_cast<double>(h) * 0.5, 0.0,
            0.0,  1.0};
  return info;
}

sensor_msgs::msg::Image make_depth_image(uint32_t w, uint32_t h, float depth_m,
                                         const std::string& frame, const rclcpp::Time& stamp) {
  sensor_msgs::msg::Image img;
  img.header.stamp = stamp;
  img.header.frame_id = frame;
  img.width = w;
  img.height = h;
  img.encoding = "32FC1";
  img.step = w * sizeof(float);
  img.data.resize(static_cast<size_t>(w) * h * sizeof(float));
  for (uint32_t i = 0; i < w * h; ++i) {
    std::memcpy(img.data.data() + i * sizeof(float), &depth_m, sizeof(float));
  }
  return img;
}

sensor_msgs::msg::Image make_color_image(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b,
                                         const std::string& frame, const rclcpp::Time& stamp) {
  sensor_msgs::msg::Image img;
  img.header.stamp = stamp;
  img.header.frame_id = frame;
  img.width = w;
  img.height = h;
  img.encoding = "rgb8";
  img.step = w * 3u;
  img.data.resize(static_cast<size_t>(w) * h * 3u);
  for (uint32_t i = 0; i < w * h; ++i) {
    img.data[i * 3u + 0u] = r;
    img.data[i * 3u + 1u] = g;
    img.data[i * 3u + 2u] = b;
  }
  return img;
}

sensor_msgs::msg::Image make_mask_image(uint32_t w, uint32_t h, uint8_t val,
                                        const std::string& frame, const rclcpp::Time& stamp) {
  sensor_msgs::msg::Image img;
  img.header.stamp = stamp;
  img.header.frame_id = frame;
  img.width = w;
  img.height = h;
  img.encoding = "mono8";
  img.step = w;
  img.data.assign(static_cast<size_t>(w) * h, val);
  return img;
}

tf2_msgs::msg::TFMessage make_tf(const std::string& parent, const std::string& child,
                                 const rclcpp::Time& stamp, double tx = 0.0, double ty = 0.0,
                                 double tz = 0.0, double qx = 0.0, double qw = 1.0) {
  geometry_msgs::msg::TransformStamped tf;
  tf.header.stamp = stamp;
  tf.header.frame_id = parent;
  tf.child_frame_id = child;
  tf.transform.translation.x = tx;
  tf.transform.translation.y = ty;
  tf.transform.translation.z = tz;
  tf.transform.rotation.x = qx;
  tf.transform.rotation.w = qw;
  tf2_msgs::msg::TFMessage msg;
  msg.transforms.push_back(tf);
  return msg;
}

sensor_msgs::msg::PointCloud2 make_lidar_ring(const std::string& frame, const rclcpp::Time& stamp,
                                              float radius_m = 2.0f) {
  sensor_msgs::msg::PointCloud2 pc;
  pc.header.stamp = stamp;
  pc.header.frame_id = frame;
  pc.height = 1;
  pc.width = 72;
  pc.is_dense = true;
  pc.point_step = 12;
  pc.row_step = pc.width * pc.point_step;
  const char* names[3] = {"x", "y", "z"};
  for (int i = 0; i < 3; ++i) {
    sensor_msgs::msg::PointField f;
    f.name = names[i];
    f.offset = static_cast<uint32_t>(i * 4);
    f.datatype = sensor_msgs::msg::PointField::FLOAT32;
    f.count = 1;
    pc.fields.push_back(f);
  }
  pc.data.resize(pc.row_step);
  for (uint32_t i = 0; i < pc.width; ++i) {
    const float az =
        (2.0f * std::numbers::pi_v<float> * static_cast<float>(i)) / static_cast<float>(pc.width);
    const float xyz[3] = {radius_m * std::cos(az), radius_m * std::sin(az), 0.1f};
    std::memcpy(pc.data.data() + i * 12u, xyz, 12u);
  }
  return pc;
}

TEST_F(VkbloxNodeFixture, StrictTimestampTfNoFallbackAndStaticIntegration) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"global_frame", "odom"},
      {"map_clearing_frame_id", "base_link"},
      {"mapping_type", "static_tsdf"},
      {"esdf_mode", "2d"},
      {"voxel_size", 0.1},
      {"esdf_slice_min_height", -0.5},
      {"esdf_slice_max_height", 0.5},
      {"esdf_slice_height", 0.0},
      {"update_esdf_rate_hz", 25.0},
      {"update_mesh_rate_hz", 25.0},
      {"decay_tsdf_rate_hz", 10.0},
      {"clear_map_outside_radius_rate_hz", 10.0},
      {"decay_radius_m", 15.0},
  });

  auto qnode = std::make_shared<vkblox::ros::VkbloxNode>(opts);
  auto harness = std::make_shared<rclcpp::Node>("test_vkblox_static_harness");

  auto pub_tf = harness->create_publisher<tf2_msgs::msg::TFMessage>("/tf", 10);
  auto pub_info =
      harness->create_publisher<sensor_msgs::msg::CameraInfo>("camera_0/depth/camera_info", 10);
  auto pub_depth = harness->create_publisher<sensor_msgs::msg::Image>("camera_0/depth/image", 10);
  auto pub_color = harness->create_publisher<sensor_msgs::msg::Image>("camera_0/color/image", 10);

  std::atomic<int> slice_count{0};
  std::atomic<int> mesh_count{0};
  std::atomic<int> grid_count{0};
  std::atomic<int> color_layer_count{0};
  std::atomic<int> bounds_count{0};
  std::atomic<int> backproj_count{0};
  std::mutex rx_mutex;
  vkblox_msgs::msg::DistanceMapSlice last_slice;
  vkblox_msgs::msg::Mesh last_mesh;

  auto sub_slice = harness->create_subscription<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/combined_map_slice", 10,
      [&](const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr& msg) {
        {
          std::lock_guard<std::mutex> lk(rx_mutex);
          last_slice = *msg;
        }
        slice_count.fetch_add(1);
      });
  auto sub_mesh = harness->create_subscription<vkblox_msgs::msg::Mesh>(
      "/vkblox_node/mesh", 10, [&](const vkblox_msgs::msg::Mesh::ConstSharedPtr& msg) {
        {
          std::lock_guard<std::mutex> lk(rx_mutex);
          last_mesh = *msg;
        }
        mesh_count.fetch_add(1);
      });
  auto sub_grid = harness->create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/vkblox_node/static_occupancy_grid", 10,
      [&](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr&) { grid_count.fetch_add(1); });
  auto sub_color_layer = harness->create_subscription<vkblox_msgs::msg::VoxelBlockLayer>(
      "/vkblox_node/color_layer", 10,
      [&](const vkblox_msgs::msg::VoxelBlockLayer::ConstSharedPtr&) {
        color_layer_count.fetch_add(1);
      });
  auto sub_bounds = harness->create_subscription<visualization_msgs::msg::Marker>(
      "/vkblox_node/esdf_slice_bounds", 10,
      [&](const visualization_msgs::msg::Marker::ConstSharedPtr&) { bounds_count.fetch_add(1); });
  auto sub_backproj = harness->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/vkblox_node/back_projected_depth", 10,
      [&](const sensor_msgs::msg::PointCloud2::ConstSharedPtr&) { backproj_count.fetch_add(1); });

  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
  exec.add_node(qnode);
  exec.add_node(harness);
  std::thread spin_thread([&]() { exec.spin(); });
  struct SpinGuard {
    rclcpp::executors::MultiThreadedExecutor& e;
    std::thread& t;
    ~SpinGuard() {
      e.cancel();
      if (t.joinable())
        t.join();
    }
  } guard{exec, spin_thread};

  // Wait for DDS discovery between harness publishers and VkbloxNode subscribers
  const auto disc_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (std::chrono::steady_clock::now() < disc_end &&
         (pub_info->get_subscription_count() == 0 || pub_depth->get_subscription_count() == 0 ||
          pub_color->get_subscription_count() == 0 || pub_tf->get_subscription_count() == 0 ||
          sub_slice->get_publisher_count() == 0 || sub_mesh->get_publisher_count() == 0)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  // 1) Publish an older TF (t_frame - 5s) and depth/color at t_frame -> strict TF lookup must NOT
  // fallback!
  const rclcpp::Time t_frame = qnode->get_clock()->now();
  const rclcpp::Time t_old = t_frame - rclcpp::Duration::from_seconds(5.0);
  pub_tf->publish(make_tf("odom", "cam0", t_old));
  pub_info->publish(make_camera_info(64, 48, "cam0", t_frame));
  pub_depth->publish(make_depth_image(64, 48, 2.0f, "cam0", t_frame));
  pub_color->publish(make_color_image(64, 48, 200, 100, 50, "cam0", t_frame));

  std::this_thread::sleep_for(std::chrono::milliseconds(180));
  EXPECT_EQ(slice_count.load(), 0)
      << "Depth must NOT integrate via TimePointZero fallback without exact TF";
  EXPECT_EQ(mesh_count.load(), 0) << "Mesh must NOT publish before any valid TF-matched frame";

  // 2) Now publish exact-timestamp TF for t_frame (camera pitched horizontal: +Z -> world +Y)
  constexpr double kInvSqrt2 = 0.7071067811865476;
  pub_tf->publish(make_tf("odom", "cam0", t_frame, 0.0, 0.0, 0.0, -kInvSqrt2, kInvSqrt2));
  pub_tf->publish(make_tf("odom", "base_link", t_frame));
  pub_depth->publish(make_depth_image(64, 48, 2.0f, "cam0", t_frame));
  pub_color->publish(make_color_image(64, 48, 200, 100, 50, "cam0", t_frame));

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (std::chrono::steady_clock::now() < deadline &&
         (slice_count.load() == 0 || mesh_count.load() == 0 || grid_count.load() == 0 ||
          color_layer_count.load() == 0 || bounds_count.load() == 0)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  ASSERT_GT(slice_count.load(), 0);
  ASSERT_GT(mesh_count.load(), 0);
  EXPECT_GT(grid_count.load(), 0);
  EXPECT_GT(color_layer_count.load(), 0);
  EXPECT_GT(bounds_count.load(), 0);
  EXPECT_GT(backproj_count.load(), 0);

  vkblox_msgs::msg::DistanceMapSlice snap_slice;
  vkblox_msgs::msg::Mesh snap_mesh;
  {
    std::lock_guard<std::mutex> lk(rx_mutex);
    snap_slice = last_slice;
    snap_mesh = last_mesh;
  }

  // Verify optimistic unknown_value (+1000.0f) and valid ESDF slice dimensions
  EXPECT_FLOAT_EQ(snap_slice.unknown_value, 1000.0f);
  EXPECT_GT(snap_slice.width, 0u);
  EXPECT_GT(snap_slice.height, 0u);
  EXPECT_EQ(snap_slice.data.size(), static_cast<size_t>(snap_slice.width) * snap_slice.height);

  bool found_surface = false;
  size_t obs_cells = 0;
  float min_d = 1e9f, max_d = -1e9f;
  for (float d : snap_slice.data) {
    if (d != snap_slice.unknown_value) {
      ++obs_cells;
      min_d = std::min(min_d, d);
      max_d = std::max(max_d, d);
      if (std::abs(d) <= 0.15f) {
        found_surface = true;
      }
    }
  }
  EXPECT_TRUE(found_surface)
      << "ESDF slice should contain surface cells near the integrated plane (obs=" << obs_cells
      << ", min_d=" << min_d << ", max_d=" << max_d << ", w=" << snap_slice.width
      << ", h=" << snap_slice.height << ")";

  // Verify mesh contains non-empty blocks with welded vertices/triangles
  ASSERT_FALSE(snap_mesh.blocks.empty());
  size_t total_tris = 0;
  for (const auto& blk : snap_mesh.blocks) {
    total_tris += blk.triangles.size() / 3u;
  }
  EXPECT_GT(total_tris, 0u);
}

TEST_F(VkbloxNodeFixture, DynamicModeMultiCameraAndLidarIntegration) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"global_frame", "odom"},
      {"mapping_type", "dynamic"},
      {"num_cameras", 2},
      {"use_lidar", true},
      {"voxel_size", 0.1},
      {"esdf_slice_min_height", -0.5},
      {"esdf_slice_max_height", 0.5},
      {"esdf_slice_height", 0.1},
      {"update_esdf_rate_hz", 25.0},
      {"update_mesh_rate_hz", 25.0},
      {"decay_dynamic_occupancy_rate_hz", 25.0},
  });

  auto qnode = std::make_shared<vkblox::ros::VkbloxNode>(opts);
  auto harness = std::make_shared<rclcpp::Node>("test_vkblox_dyn_harness");

  // Verify multi-camera & LiDAR subscriptions are registered on the node
  EXPECT_GT(qnode->count_subscribers("camera_0/depth/image"), 0u);
  EXPECT_GT(qnode->count_subscribers("camera_1/depth/image"), 0u);
  EXPECT_GT(qnode->count_subscribers("pointcloud"), 0u);

  auto pub_tf = harness->create_publisher<tf2_msgs::msg::TFMessage>("/tf", 10);
  auto pub_lidar = harness->create_publisher<sensor_msgs::msg::PointCloud2>("pointcloud", 10);
  auto pub_info0 =
      harness->create_publisher<sensor_msgs::msg::CameraInfo>("camera_0/depth/camera_info", 10);
  auto pub_depth0 = harness->create_publisher<sensor_msgs::msg::Image>("camera_0/depth/image", 10);
  auto pub_mask0 = harness->create_publisher<sensor_msgs::msg::Image>("camera_0/mask/image", 10);
  auto pub_color0 = harness->create_publisher<sensor_msgs::msg::Image>("camera_0/color/image", 10);

  std::atomic<int> combined_slice_count{0};
  std::atomic<int> dyn_slice_count{0};
  std::atomic<int> dyn_overlay_count{0};
  std::atomic<int> dyn_color_overlay_count{0};
  std::atomic<int> dyn_points_count{0};
  std::atomic<int> dyn_grid_count{0};

  auto sub_combined = harness->create_subscription<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/combined_map_slice", 10,
      [&](const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr&) {
        combined_slice_count.fetch_add(1);
      });
  auto sub_dyn_slice = harness->create_subscription<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/dynamic_map_slice", 10,
      [&](const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr&) {
        dyn_slice_count.fetch_add(1);
      });
  auto sub_dyn_ov = harness->create_subscription<sensor_msgs::msg::Image>(
      "/vkblox_node/dynamic_depth_frame_overlay", 10,
      [&](const sensor_msgs::msg::Image::ConstSharedPtr&) { dyn_overlay_count.fetch_add(1); });
  auto sub_dyn_cov = harness->create_subscription<sensor_msgs::msg::Image>(
      "/vkblox_node/dynamic_color_frame_overlay", 10,
      [&](const sensor_msgs::msg::Image::ConstSharedPtr&) {
        dyn_color_overlay_count.fetch_add(1);
      });
  auto sub_dyn_pts = harness->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/vkblox_node/dynamic_points", 10,
      [&](const sensor_msgs::msg::PointCloud2::ConstSharedPtr&) { dyn_points_count.fetch_add(1); });
  auto sub_dyn_grid = harness->create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/vkblox_node/dynamic_occupancy_grid", 10,
      [&](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr&) { dyn_grid_count.fetch_add(1); });

  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
  exec.add_node(qnode);
  exec.add_node(harness);
  std::thread spin_thread([&]() { exec.spin(); });
  struct SpinGuard {
    rclcpp::executors::MultiThreadedExecutor& e;
    std::thread& t;
    ~SpinGuard() {
      e.cancel();
      if (t.joinable())
        t.join();
    }
  } guard{exec, spin_thread};

  const auto disc_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (std::chrono::steady_clock::now() < disc_end &&
         (pub_lidar->get_subscription_count() == 0 || pub_info0->get_subscription_count() == 0 ||
          pub_depth0->get_subscription_count() == 0 || pub_mask0->get_subscription_count() == 0 ||
          pub_tf->get_subscription_count() == 0 || sub_combined->get_publisher_count() == 0)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  const rclcpp::Time t1 = qnode->get_clock()->now();
  pub_tf->publish(make_tf("odom", "lidar_link", t1));
  pub_tf->publish(make_tf("odom", "cam0", t1));
  pub_lidar->publish(make_lidar_ring("lidar_link", t1, 2.0f));
  pub_info0->publish(make_camera_info(64, 48, "cam0", t1));
  pub_mask0->publish(make_mask_image(64, 48, 255, "cam0", t1));
  pub_depth0->publish(make_depth_image(64, 48, 1.8f, "cam0", t1));
  pub_color0->publish(make_color_image(64, 48, 50, 200, 50, "cam0", t1));

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (std::chrono::steady_clock::now() < deadline &&
         (combined_slice_count.load() == 0 || dyn_overlay_count.load() == 0 ||
          dyn_color_overlay_count.load() == 0)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  EXPECT_GT(combined_slice_count.load(), 0);
  EXPECT_GT(dyn_overlay_count.load(), 0);
  EXPECT_GT(dyn_color_overlay_count.load(), 0);
  EXPECT_GT(dyn_slice_count.load() + dyn_points_count.load() + dyn_grid_count.load(), 0);
}

TEST_F(VkbloxNodeFixture, Esdf3dModeAndSavePlyService) {
  rclcpp::NodeOptions opts;
  opts.parameter_overrides({
      {"global_frame", "odom"},
      {"mapping_type", "dynamic"},
      {"esdf_mode", "3d"},
      {"voxel_size", 0.1},
      {"esdf_slice_min_height", -0.5},
      {"esdf_slice_max_height", 0.5},
      {"esdf_slice_height", 0.0},
      {"update_esdf_rate_hz", 25.0},
      {"update_mesh_rate_hz", 25.0},
      {"decay_dynamic_occupancy_rate_hz", 25.0},
  });

  auto qnode = std::make_shared<vkblox::ros::VkbloxNode>(opts);
  auto harness = std::make_shared<rclcpp::Node>("test_vkblox_3d_harness");

  auto pub_tf = harness->create_publisher<tf2_msgs::msg::TFMessage>("/tf", 10);
  auto pub_info =
      harness->create_publisher<sensor_msgs::msg::CameraInfo>("camera_0/depth/camera_info", 10);
  auto pub_depth = harness->create_publisher<sensor_msgs::msg::Image>("camera_0/depth/image", 10);
  auto srv_client = harness->create_client<vkblox_msgs::srv::FilePath>("/vkblox_node/save_ply");

  std::atomic<int> static_slice_count{0};
  std::atomic<int> combined_slice_count{0};
  std::atomic<int> esdf_grid_count{0};
  std::atomic<int> static_pc_count{0};
  std::atomic<int> combined_pc_count{0};
  std::atomic<int> dyn_layer_count{0};
  std::atomic<int> combined_grid_count{0};

  auto sub_static = harness->create_subscription<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/static_map_slice", 10,
      [&](const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr&) {
        static_slice_count.fetch_add(1);
      });
  auto sub_combined = harness->create_subscription<vkblox_msgs::msg::DistanceMapSlice>(
      "/vkblox_node/combined_map_slice", 10,
      [&](const vkblox_msgs::msg::DistanceMapSlice::ConstSharedPtr&) {
        combined_slice_count.fetch_add(1);
      });
  auto sub_grid = harness->create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/vkblox_node/esdf_map_grid", 10,
      [&](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr&) { esdf_grid_count.fetch_add(1); });
  auto sub_spc = harness->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/vkblox_node/static_esdf_pointcloud", 10,
      [&](const sensor_msgs::msg::PointCloud2::ConstSharedPtr&) { static_pc_count.fetch_add(1); });
  auto sub_cpc = harness->create_subscription<sensor_msgs::msg::PointCloud2>(
      "/vkblox_node/combined_esdf_pointcloud", 10,
      [&](const sensor_msgs::msg::PointCloud2::ConstSharedPtr&) {
        combined_pc_count.fetch_add(1);
      });
  auto sub_dlayer = harness->create_subscription<vkblox_msgs::msg::VoxelBlockLayer>(
      "/vkblox_node/dynamic_occupancy_layer", 10,
      [&](const vkblox_msgs::msg::VoxelBlockLayer::ConstSharedPtr&) {
        dyn_layer_count.fetch_add(1);
      });
  auto sub_cgrid = harness->create_subscription<nav_msgs::msg::OccupancyGrid>(
      "/vkblox_node/combined_occupancy_grid", 10,
      [&](const nav_msgs::msg::OccupancyGrid::ConstSharedPtr&) {
        combined_grid_count.fetch_add(1);
      });

  rclcpp::executors::MultiThreadedExecutor exec(rclcpp::ExecutorOptions(), 2);
  exec.add_node(qnode);
  exec.add_node(harness);
  std::thread spin_thread([&]() { exec.spin(); });
  struct SpinGuard {
    rclcpp::executors::MultiThreadedExecutor& e;
    std::thread& t;
    ~SpinGuard() {
      e.cancel();
      if (t.joinable())
        t.join();
    }
  } guard{exec, spin_thread};

  const auto disc_end = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  while (std::chrono::steady_clock::now() < disc_end &&
         (pub_info->get_subscription_count() == 0 || pub_depth->get_subscription_count() == 0 ||
          pub_tf->get_subscription_count() == 0 || sub_combined->get_publisher_count() == 0 ||
          !srv_client->service_is_ready())) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  constexpr double kInvSqrt2 = 0.7071067811865476;
  const rclcpp::Time t1 = qnode->get_clock()->now();
  pub_tf->publish(make_tf("odom", "cam0", t1, 0.0, 0.0, 0.0, -kInvSqrt2, kInvSqrt2));
  pub_info->publish(make_camera_info(64, 48, "cam0", t1));
  pub_depth->publish(make_depth_image(64, 48, 2.0f, "cam0", t1));

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
  while (std::chrono::steady_clock::now() < deadline &&
         (static_slice_count.load() == 0 || combined_slice_count.load() == 0 ||
          esdf_grid_count.load() == 0 || static_pc_count.load() == 0 ||
          combined_pc_count.load() == 0 || combined_grid_count.load() == 0)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  EXPECT_GT(static_slice_count.load(), 0);
  EXPECT_GT(combined_slice_count.load(), 0);
  EXPECT_GT(esdf_grid_count.load(), 0);
  EXPECT_GT(static_pc_count.load(), 0);
  EXPECT_GT(combined_pc_count.load(), 0);
  EXPECT_GT(combined_grid_count.load(), 0);

  // Exercise ~/save_ply service and verify non-empty PLY export
  const auto ply_path = std::filesystem::temp_directory_path() / "vkblox_test_node_mesh.ply";
  std::filesystem::remove(ply_path);
  auto req = std::make_shared<vkblox_msgs::srv::FilePath::Request>();
  req->file_path = ply_path.string();
  auto fut = srv_client->async_send_request(req);
  ASSERT_EQ(fut.wait_for(std::chrono::seconds(3)), std::future_status::ready);
  const auto res = fut.get();
  EXPECT_TRUE(res->success);
  EXPECT_TRUE(std::filesystem::exists(ply_path));
  EXPECT_GT(std::filesystem::file_size(ply_path), 0u);
  std::filesystem::remove(ply_path);
}

}  // namespace
