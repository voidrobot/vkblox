// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox_ros/vkblox_node.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <numbers>

#include <rclcpp_components/register_node_macro.hpp>

#include <chrono>

namespace vkblox::ros {

namespace {

uint64_t pack_mesh_block_key(const Index3D& b) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(b.x + 1048576)) << 42u) |
         (static_cast<uint64_t>(static_cast<uint32_t>(b.y + 1048576)) << 21u) |
         static_cast<uint64_t>(static_cast<uint32_t>(b.z + 1048576));
}

}  // namespace

VkbloxNode::VkbloxNode(const rclcpp::NodeOptions& options) : rclcpp::Node("vkblox_node", options) {
  global_frame_ = this->declare_parameter<std::string>("global_frame", "odom");
  map_clearing_frame_id_ =
      this->declare_parameter<std::string>("map_clearing_frame_id", "base_link");
  mapping_type_ = this->declare_parameter<std::string>("mapping_type", "static_tsdf");
  esdf_mode_ = this->declare_parameter<std::string>("esdf_mode", "2d");
  num_cameras_ = std::clamp(static_cast<int>(this->declare_parameter<int>("num_cameras", 1)), 1, 4);
  use_lidar_ = this->declare_parameter<bool>("use_lidar", false);
  voxel_size_ = static_cast<float>(this->declare_parameter<double>("voxel_size", 0.05));
  max_integration_distance_m_ =
      static_cast<float>(this->declare_parameter<double>("max_integration_distance_m", 5.0));
  lidar_max_integration_distance_m_ =
      static_cast<float>(this->declare_parameter<double>("lidar_max_integration_distance_m", 10.0));
  esdf_slice_min_height_ =
      static_cast<float>(this->declare_parameter<double>("esdf_slice_min_height", 0.0));
  esdf_slice_max_height_ =
      static_cast<float>(this->declare_parameter<double>("esdf_slice_max_height", 1.0));
  esdf_slice_height_ =
      static_cast<float>(this->declare_parameter<double>("esdf_slice_height", 0.5));
  esdf_integrator_min_weight_ =
      static_cast<float>(this->declare_parameter<double>("esdf_integrator_min_weight", 0.1));
  esdf_integrator_max_site_distance_vox_ = static_cast<float>(
      this->declare_parameter<double>("esdf_integrator_max_site_distance_vox", 2.0));
  mesh_integrator_min_weight_ =
      static_cast<float>(this->declare_parameter<double>("mesh_integrator_min_weight", 0.1));
  mesh_integrator_weld_vertices_ =
      this->declare_parameter<bool>("mesh_integrator_weld_vertices", true);
  update_esdf_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("update_esdf_rate_hz", 10.0));
  update_mesh_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("update_mesh_rate_hz", 5.0));
  integrate_color_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("integrate_color_rate_hz", 5.0));
  integrate_lidar_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("integrate_lidar_rate_hz", 40.0));
  decay_tsdf_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("decay_tsdf_rate_hz", 5.0));
  tsdf_decay_factor_ =
      static_cast<float>(this->declare_parameter<double>("tsdf_decay_factor", 0.95));
  tsdf_decayed_weight_threshold_ =
      static_cast<float>(this->declare_parameter<double>("tsdf_decayed_weight_threshold", 0.001));
  decay_dynamic_occupancy_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("decay_dynamic_occupancy_rate_hz", 10.0));
  clear_map_outside_radius_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("clear_map_outside_radius_rate_hz", 1.0));
  decay_radius_m_ = static_cast<float>(this->declare_parameter<double>("decay_radius_m", 15.0));
  max_age_frames_ = static_cast<int>(this->declare_parameter<int>("max_age_frames", 0));
  max_input_queue_length_ =
      std::max(1, static_cast<int>(this->declare_parameter<int>("maximum_input_queue_length", 10)));
  input_qos_ = this->declare_parameter<std::string>("input_qos", "DEFAULT");

  lidar_model_.num_azimuth_divisions =
      std::max(16, static_cast<int>(this->declare_parameter<int>("lidar_width", 1024)));
  lidar_model_.num_elevation_divisions =
      std::max(1, static_cast<int>(this->declare_parameter<int>("lidar_height", 16)));
  const double vfov_deg = this->declare_parameter<double>("lidar_vertical_fov_deg", 30.0);
  lidar_model_.vertical_fov_rad = static_cast<float>(vfov_deg * std::numbers::pi / 180.0);

  const int max_blocks = static_cast<int>(this->declare_parameter<int>("max_blocks", 0));

  vk::ContextOptions ctx_opts{};
  ctx_opts.enable_validation = false;
  vk_ctx_ = std::make_unique<vk::VulkanContext>(ctx_opts);

  gpu::VulkanTsdfMapperConfig mcfg{};
  mcfg.voxel_size_m = voxel_size_;
  mcfg.max_blocks = (max_blocks > 0) ? static_cast<uint32_t>(max_blocks) : 0u;
  mcfg.initial_blocks =
      (mcfg.max_blocks > 0u) ? std::min(mcfg.max_blocks, vk::kBlocksPerChunk) : vk::kBlocksPerChunk;
  mcfg.hash_capacity = 0u;  // Auto power-of-two, grows dynamically via GPU hash_rehash.comp
  mcfg.integrator.max_integration_distance_m = max_integration_distance_m_;

  mapper_ = std::make_unique<gpu::VulkanTsdfMapper>(*vk_ctx_, mcfg);
  if (esdf_mode_ == "3d") {
    esdf_int_ = std::make_unique<gpu::VulkanEsdfIntegrator>(*vk_ctx_, mapper_->capacity_blocks());
  }
  mesh_ext_ =
      std::make_unique<gpu::VulkanMeshExtractor>(*vk_ctx_, mapper_->capacity_blocks(), 524288u);
  dyn_layer_ = std::make_unique<gpu::VulkanDynamicLayer>(*vk_ctx_, mapper_->capacity_blocks());

  RCLCPP_INFO(
      get_logger(),
      "vkblox_node initialized on Vulkan device [%s] (voxel=%.3fm, max_blocks=%u [0=unlimited], "
      "initial_blocks=%u, mode=%s, esdf=%s, cams=%d, lidar=%s, global_frame=%s)",
      vk_ctx_->device_info().device_name.c_str(), voxel_size_, mcfg.max_blocks,
      mapper_->capacity_blocks(), mapping_type_.c_str(), esdf_mode_.c_str(), num_cameras_,
      use_lidar_ ? "ON" : "OFF", global_frame_.c_str());

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  cb_group_sensor_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  cb_group_process_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  cb_group_esdf_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  cb_group_mesh_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  rclcpp::SubscriptionOptions sensor_sub_opts;
  sensor_sub_opts.callback_group = cb_group_sensor_;

  // Matches upstream nvblox_node.cpp (kQueueSize = 10) and nvblox_sim.yaml (input_qos="DEFAULT").
  const auto qos_depth = static_cast<size_t>(max_input_queue_length_);
  rclcpp::QoS sensor_qos = (input_qos_ == "SENSOR_DATA")
                               ? rclcpp::SensorDataQoS().keep_last(qos_depth)
                               : rclcpp::QoS(rclcpp::KeepLast(qos_depth)).reliable();

  camera_streams_.resize(static_cast<size_t>(num_cameras_));
  for (size_t ci = 0; ci < camera_streams_.size(); ++ci) {
    const std::string prefix = "camera_" + std::to_string(ci);
    auto& st = camera_streams_[ci];
    st.sub_cam_info = this->create_subscription<sensor_msgs::msg::CameraInfo>(
        prefix + "/depth/camera_info", sensor_qos,
        [this, ci](const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
          on_camera_info(ci, msg);
        },
        sensor_sub_opts);
    st.sub_depth = this->create_subscription<sensor_msgs::msg::Image>(
        prefix + "/depth/image", sensor_qos,
        [this, ci](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { on_depth_image(ci, msg); },
        sensor_sub_opts);
    st.sub_color = this->create_subscription<sensor_msgs::msg::Image>(
        prefix + "/color/image", sensor_qos,
        [this, ci](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { on_color_image(ci, msg); },
        sensor_sub_opts);
    st.sub_mask = this->create_subscription<sensor_msgs::msg::Image>(
        prefix + "/mask/image", sensor_qos,
        [this, ci](const sensor_msgs::msg::Image::ConstSharedPtr& msg) { on_mask_image(ci, msg); },
        sensor_sub_opts);
  }

  if (use_lidar_) {
    sub_lidar_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
        "pointcloud", sensor_qos,
        [this](const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) {
          on_lidar_pointcloud(msg);
        },
        sensor_sub_opts);
  }

  pub_static_slice_ =
      this->create_publisher<vkblox_msgs::msg::DistanceMapSlice>("~/static_map_slice", 10);
  pub_combined_slice_ =
      this->create_publisher<vkblox_msgs::msg::DistanceMapSlice>("~/combined_map_slice", 10);
  pub_esdf_grid_ = this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/esdf_map_grid", 10);
  pub_static_esdf_pc_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/static_esdf_pointcloud", 10);
  pub_dynamic_esdf_pc_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/dynamic_esdf_pointcloud", 10);
  pub_combined_esdf_pc_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/combined_esdf_pointcloud", 10);
  pub_dynamic_occ_layer_ =
      this->create_publisher<vkblox_msgs::msg::VoxelBlockLayer>("~/dynamic_occupancy_layer", 10);
  pub_depth_overlay_ =
      this->create_publisher<sensor_msgs::msg::Image>("~/dynamic_depth_frame_overlay", 10);
  pub_mesh_ = this->create_publisher<vkblox_msgs::msg::Mesh>("~/mesh", 10);
  pub_mesh_marker_ = this->create_publisher<visualization_msgs::msg::Marker>("~/mesh_marker", 10);
  // Tier 2 subscriber-gated publishers matching upstream nvblox_node
  pub_color_layer_ = this->create_publisher<vkblox_msgs::msg::VoxelBlockLayer>("~/color_layer", 10);
  pub_tsdf_layer_ = this->create_publisher<vkblox_msgs::msg::VoxelBlockLayer>("~/tsdf_layer", 10);
  pub_esdf_slice_bounds_ =
      this->create_publisher<visualization_msgs::msg::Marker>("~/esdf_slice_bounds", 10);
  pub_back_projected_depth_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/back_projected_depth", 10);
  pub_dynamic_points_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/dynamic_points", 10);
  pub_color_overlay_ =
      this->create_publisher<sensor_msgs::msg::Image>("~/dynamic_color_frame_overlay", 10);
  pub_dynamic_slice_ =
      this->create_publisher<vkblox_msgs::msg::DistanceMapSlice>("~/dynamic_map_slice", 10);
  pub_static_occ_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/static_occupancy_grid", 10);
  pub_dynamic_occ_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/dynamic_occupancy_grid", 10);
  pub_combined_occ_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/combined_occupancy_grid", 10);

  srv_save_ply_ = this->create_service<vkblox_msgs::srv::FilePath>(
      "~/save_ply", [this](const std::shared_ptr<vkblox_msgs::srv::FilePath::Request>& req,
                           const std::shared_ptr<vkblox_msgs::srv::FilePath::Response>& res) {
        on_save_ply(req, res);
      });

  // Upstream nvblox_node.cpp tick() equivalent: 10 ms queue processor in its own callback group.
  timer_process_queues_ = this->create_wall_timer(
      std::chrono::milliseconds(10), [this]() { on_process_queues_timer(); }, cb_group_process_);

  if (update_esdf_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / update_esdf_rate_hz_);
    timer_esdf_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        [this]() { on_esdf_timer(); }, cb_group_esdf_);
  }
  if (update_mesh_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / update_mesh_rate_hz_);
    timer_mesh_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        [this]() { on_mesh_timer(); }, cb_group_mesh_);
  }
  if (decay_tsdf_rate_hz_ > 0.0f && tsdf_decay_factor_ > 0.0f && tsdf_decay_factor_ < 1.0f) {
    const auto period = std::chrono::duration<double>(1.0 / decay_tsdf_rate_hz_);
    timer_tsdf_decay_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        [this]() { on_tsdf_decay_timer(); }, cb_group_process_);
  }
  if (mapping_type_ == "dynamic" && decay_dynamic_occupancy_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / decay_dynamic_occupancy_rate_hz_);
    timer_dyn_decay_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        [this]() { on_dyn_decay_timer(); }, cb_group_esdf_);
  }
  if (clear_map_outside_radius_rate_hz_ > 0.0f && (decay_radius_m_ > 0.0f || max_age_frames_ > 0)) {
    const auto period = std::chrono::duration<double>(1.0 / clear_map_outside_radius_rate_hz_);
    timer_clear_map_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        [this]() { on_clear_map_timer(); }, cb_group_process_);
  }
}

void VkbloxNode::on_camera_info(size_t cam_idx,
                                const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  camera_streams_[cam_idx].latest_camera = camera_from_ros(*msg);
}

void VkbloxNode::on_color_image(size_t cam_idx,
                                const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  auto color = std::make_shared<ColorImage>();
  if (!color_image_from_ros(*msg, *color)) {
    return;
  }
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  auto& q = camera_streams_[cam_idx].color_queue;
  q.push_back(TimedColor{rclcpp::Time(msg->header.stamp), msg->header.frame_id, std::move(color)});
  while (static_cast<int>(q.size()) > max_input_queue_length_ * 2) {
    q.pop_front();
  }
}

void VkbloxNode::on_mask_image(size_t cam_idx, const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  auto mask = std::make_shared<MaskImage>();
  if (!mask_image_from_ros(*msg, *mask)) {
    return;
  }
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  auto& q = camera_streams_[cam_idx].mask_queue;
  q.push_back(TimedMask{rclcpp::Time(msg->header.stamp), std::move(mask)});
  while (static_cast<int>(q.size()) > max_input_queue_length_ * 2) {
    q.pop_front();
  }
}

void VkbloxNode::on_depth_image(size_t cam_idx,
                                const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  auto depth = std::make_shared<DepthImage>();
  if (!depth_image_from_ros(*msg, *depth)) {
    RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Unsupported depth encoding: %s",
                         msg->encoding.c_str());
    return;
  }
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  auto& q = camera_streams_[cam_idx].depth_queue;
  q.push_back(TimedDepth{rclcpp::Time(msg->header.stamp), msg->header.frame_id, std::move(depth)});
  while (static_cast<int>(q.size()) > max_input_queue_length_) {
    q.pop_front();
  }
}

void VkbloxNode::on_lidar_pointcloud(const sensor_msgs::msg::PointCloud2::ConstSharedPtr& msg) {
  auto pts = std::make_shared<std::vector<Vec3f>>();
  if (!pointcloud2_to_xyz(*msg, *pts)) {
    return;
  }
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  lidar_queue_.push_back(
      TimedLidar{rclcpp::Time(msg->header.stamp), msg->header.frame_id, std::move(pts)});
  while (static_cast<int>(lidar_queue_.size()) > max_input_queue_length_) {
    lidar_queue_.pop_front();
  }
}

std::shared_ptr<const MaskImage> VkbloxNode::find_matching_mask_locked(
    const CameraStream& stream, const rclcpp::Time& stamp) const {
  std::shared_ptr<const MaskImage> best;
  double best_dt = 0.02;
  for (const auto& m : stream.mask_queue) {
    const double dt = std::abs((m.stamp - stamp).seconds());
    if (dt <= best_dt) {
      best_dt = dt;
      best = m.image;
    }
  }
  return best;
}

std::shared_ptr<const DepthImage> VkbloxNode::find_matching_depth_locked(
    const CameraStream& stream, const rclcpp::Time& stamp) const {
  std::shared_ptr<const DepthImage> best;
  double best_dt = 0.03;
  for (const auto& d : stream.recent_depths) {
    const double dt = std::abs((d.stamp - stamp).seconds());
    if (dt <= best_dt) {
      best_dt = dt;
      best = d.image;
    }
  }
  return best;
}

void VkbloxNode::on_process_queues_timer() {
  const bool is_dynamic = (mapping_type_ == "dynamic");

  for (size_t ci = 0; ci < camera_streams_.size(); ++ci) {
    std::optional<Camera> cam_opt;
    {
      std::lock_guard<std::mutex> slock(sensor_mutex_);
      cam_opt = camera_streams_[ci].latest_camera;
    }
    if (!cam_opt.has_value()) {
      continue;
    }
    const Camera cam = *cam_opt;

    // 1. Single-lock snapshot-drain of BOTH ready depth and ready color frames.
    // Extracting both under the same sensor_mutex_ lock (before running GPU depth integration)
    // prevents newly arriving color frames from evicting matching depth-paired colors while
    // GPU depth integration is in flight.
    struct ReadyDepth {
      TimedDepth item;
      std::shared_ptr<const MaskImage> mask_ref;
      geometry_msgs::msg::TransformStamped tf_stamped;
    };
    struct ReadyColor {
      TimedColor item;
      std::shared_ptr<const DepthImage> depth_ref;
      std::shared_ptr<const MaskImage> mask_ref;
      geometry_msgs::msg::TransformStamped tf_stamped;
    };
    std::vector<ReadyDepth> ready_depths;
    std::vector<ReadyColor> ready_colors;
    {
      std::lock_guard<std::mutex> slock(sensor_mutex_);
      auto& st = camera_streams_[ci];
      const bool mask_active =
          is_dynamic && (st.sub_mask && st.sub_mask->get_publisher_count() > 0u);
      const bool has_any_mask = !st.mask_queue.empty();
      const rclcpp::Time newest_mask_stamp =
          has_any_mask ? st.mask_queue.back().stamp : rclcpp::Time(0, 0, RCL_ROS_TIME);
      ready_depths.reserve(st.depth_queue.size());
      for (auto it = st.depth_queue.begin(); it != st.depth_queue.end();) {
        if (!tf_buffer_->canTransform(global_frame_, it->frame_id, it->stamp,
                                      tf2::durationFromSec(0.0))) {
          ++it;
          continue;
        }
        std::shared_ptr<const MaskImage> mask_ref;
        if (is_dynamic) {
          auto m = find_matching_mask_locked(st, it->stamp);
          if (m && m->width == it->image->width && m->height == it->image->height) {
            mask_ref = std::move(m);
          } else if (mask_active) {
            if (has_any_mask && (newest_mask_stamp - it->stamp).seconds() > 0.02) {
              // A newer mask already arrived; drop this unmasked depth frame instead of
              // baking unmasked dynamic objects into the static TSDF.
              it = st.depth_queue.erase(it);
            } else {
              // Wait for NPU segmentation mask with matching timestamp to arrive.
              ++it;
            }
            continue;
          }
        }
        geometry_msgs::msg::TransformStamped tf_stamped;
        try {
          tf_stamped = tf_buffer_->lookupTransform(global_frame_, it->frame_id, it->stamp);
        } catch (const tf2::TransformException&) {
          ++it;
          continue;
        }
        TimedDepth item = std::move(*it);
        it = st.depth_queue.erase(it);
        st.recent_depths.push_back(item);
        while (static_cast<int>(st.recent_depths.size()) > max_input_queue_length_ * 2) {
          st.recent_depths.pop_front();
        }
        ready_depths.push_back(ReadyDepth{std::move(item), std::move(mask_ref), tf_stamped});
      }

      if (integrate_color_rate_hz_ > 0.0f) {
        ready_colors.reserve(st.color_queue.size());
        for (auto it = st.color_queue.begin(); it != st.color_queue.end();) {
          if (!tf_buffer_->canTransform(global_frame_, it->frame_id, it->stamp,
                                        tf2::durationFromSec(0.0))) {
            ++it;
            continue;
          }
          auto d = find_matching_depth_locked(st, it->stamp);
          if (!d || d->width != it->image->width || d->height != it->image->height) {
            // If a newer depth has already been integrated, this color frame's depth was dropped.
            if (!st.recent_depths.empty() &&
                (st.recent_depths.back().stamp - it->stamp).seconds() > 0.05) {
              it = st.color_queue.erase(it);
            } else {
              ++it;
            }
            continue;
          }
          std::shared_ptr<const MaskImage> mask_ref;
          if (is_dynamic) {
            auto m = find_matching_mask_locked(st, it->stamp);
            if (m && m->width == it->image->width && m->height == it->image->height) {
              mask_ref = std::move(m);
            } else if (mask_active) {
              if (has_any_mask && (newest_mask_stamp - it->stamp).seconds() > 0.02) {
                it = st.color_queue.erase(it);
              } else {
                ++it;
              }
              continue;
            }
          }
          geometry_msgs::msg::TransformStamped tf_stamped;
          try {
            tf_stamped = tf_buffer_->lookupTransform(global_frame_, it->frame_id, it->stamp);
          } catch (const tf2::TransformException&) {
            ++it;
            continue;
          }
          TimedColor item = std::move(*it);
          it = st.color_queue.erase(it);
          ready_colors.push_back(
              ReadyColor{std::move(item), std::move(d), std::move(mask_ref), tf_stamped});
        }
      }
    }

    for (const auto& rd : ready_depths) {
      const auto& item = rd.item;
      const Transform T_L_C = transform_from_ros(rd.tf_stamped);
      const DepthImage& depth = *item.image;
      const MaskImage* mask_ptr = rd.mask_ref.get();

      {
        std::lock_guard<std::mutex> lock(gpu_mutex_);
        mapper_->integrate_depth(depth, cam, T_L_C, mask_ptr);
        if (is_dynamic) {
          dyn_layer_->integrate_dynamic_occupancy(*mapper_, true);
        }
        ++integrated_frames_;
      }

      if (ci == 0u) {
        if (pub_depth_overlay_->get_subscription_count() > 0u) {
          std_msgs::msg::Header ovl_hdr{};
          ovl_hdr.stamp = item.stamp;
          ovl_hdr.frame_id = item.frame_id;
          pub_depth_overlay_->publish(depth_mask_overlay_to_ros(depth, mask_ptr, ovl_hdr, 20.0f));
        }
        if (pub_back_projected_depth_->get_subscription_count() > 0u) {
          std_msgs::msg::Header world_hdr{};
          world_hdr.stamp = item.stamp;
          world_hdr.frame_id = global_frame_;
          pub_back_projected_depth_->publish(depth_to_pointcloud2(
              depth, cam, T_L_C, world_hdr, 0.1f, max_integration_distance_m_, 4u, nullptr, false));
        }
        if (is_dynamic && mask_ptr != nullptr &&
            pub_dynamic_points_->get_subscription_count() > 0u) {
          std_msgs::msg::Header world_hdr{};
          world_hdr.stamp = item.stamp;
          world_hdr.frame_id = global_frame_;
          pub_dynamic_points_->publish(depth_to_pointcloud2(
              depth, cam, T_L_C, world_hdr, 0.1f, max_integration_distance_m_, 2u, mask_ptr, true));
        }
      }
    }

    // 2. Integrate snapshot-drained color frames (rate-limited by integrate_color_rate_hz_).
    if (integrate_color_rate_hz_ > 0.0f && !ready_colors.empty()) {
      const double min_period_s = 1.0 / static_cast<double>(integrate_color_rate_hz_);
      auto& st = camera_streams_[ci];
      for (const auto& rc : ready_colors) {
        const auto& item = rc.item;
        if (st.has_last_color_integ_stamp) {
          const double dt_s = (item.stamp - st.last_color_integ_stamp).seconds();
          if (dt_s >= 0.0 && dt_s < min_period_s) {
            continue;
          }
        }

        const Transform T_L_C = transform_from_ros(rc.tf_stamped);
        const MaskImage* mask_ptr = rc.mask_ref.get();
        {
          std::lock_guard<std::mutex> lock(gpu_mutex_);
          mapper_->integrate_color(*item.image, *rc.depth_ref, cam, T_L_C, mask_ptr);
        }
        st.last_color_integ_stamp = item.stamp;
        st.has_last_color_integ_stamp = true;

        if (ci == 0u && pub_color_overlay_->get_subscription_count() > 0u) {
          std_msgs::msg::Header ovl_hdr{};
          ovl_hdr.stamp = item.stamp;
          ovl_hdr.frame_id = item.frame_id;
          pub_color_overlay_->publish(color_mask_overlay_to_ros(*item.image, mask_ptr, ovl_hdr));
        }
      }
    }
  }

  // 3. Snapshot-drain ready 3D LiDAR point clouds with exact-timestamp TF gating.
  if (use_lidar_ && integrate_lidar_rate_hz_ > 0.0f) {
    const double min_period_s = 1.0 / static_cast<double>(integrate_lidar_rate_hz_);
    struct ReadyLidar {
      TimedLidar item;
      geometry_msgs::msg::TransformStamped tf_stamped;
    };
    std::vector<ReadyLidar> ready_lidars;
    {
      std::lock_guard<std::mutex> slock(sensor_mutex_);
      ready_lidars.reserve(lidar_queue_.size());
      for (auto it = lidar_queue_.begin(); it != lidar_queue_.end();) {
        if (!tf_buffer_->canTransform(global_frame_, it->frame_id, it->stamp,
                                      tf2::durationFromSec(0.0))) {
          ++it;
          continue;
        }
        geometry_msgs::msg::TransformStamped tf_stamped;
        try {
          tf_stamped = tf_buffer_->lookupTransform(global_frame_, it->frame_id, it->stamp);
        } catch (const tf2::TransformException&) {
          ++it;
          continue;
        }
        TimedLidar item = std::move(*it);
        it = lidar_queue_.erase(it);
        ready_lidars.push_back(ReadyLidar{std::move(item), tf_stamped});
      }
    }

    for (const auto& rl : ready_lidars) {
      const auto& item = rl.item;
      if (has_last_lidar_integ_stamp_) {
        const double dt_s = (item.stamp - last_lidar_integ_stamp_).seconds();
        if (dt_s >= 0.0 && dt_s < min_period_s) {
          continue;
        }
      }

      const Transform T_L_C = transform_from_ros(rl.tf_stamped);
      const DepthImage range_img = lidar_model_.pointcloud_to_depth_image(*item.points);
      {
        std::lock_guard<std::mutex> lock(gpu_mutex_);
        mapper_->integrate_lidar(range_img, lidar_model_, T_L_C, lidar_max_integration_distance_m_);
        ++integrated_frames_;
      }
      last_lidar_integ_stamp_ = item.stamp;
      has_last_lidar_integ_stamp_ = true;
    }
  }
}

void VkbloxNode::on_tsdf_decay_timer() {
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
    return;
  }
  const uint32_t evicted =
      mapper_->decay_tsdf(tsdf_decay_factor_, tsdf_decayed_weight_threshold_, true);
  if (evicted > 0u) {
    dyn_layer_->clear_slots(mapper_->last_evicted_slots());
  }
}

void VkbloxNode::on_dyn_decay_timer() {
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
    return;
  }
  dyn_layer_->decay_dynamic_occupancy(*mapper_);
}

void VkbloxNode::on_clear_map_timer() {
  geometry_msgs::msg::TransformStamped tf_stamped;
  try {
    tf_stamped =
        tf_buffer_->lookupTransform(global_frame_, map_clearing_frame_id_, tf2::TimePointZero);
  } catch (const tf2::TransformException&) {
    return;
  }
  const Vec3f center{
      static_cast<float>(tf_stamped.transform.translation.x),
      static_cast<float>(tf_stamped.transform.translation.y),
      static_cast<float>(tf_stamped.transform.translation.z),
  };
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
    return;
  }
  const uint32_t evicted =
      mapper_->decay_blocks(center, decay_radius_m_, static_cast<uint32_t>(max_age_frames_));
  if (evicted > 0u) {
    dyn_layer_->clear_slots(mapper_->last_evicted_slots());
  }
}

void VkbloxNode::on_esdf_timer() {
  cpu_ref::EsdfIntegratorConfig ecfg{};
  ecfg.min_tsdf_weight = esdf_integrator_min_weight_;
  ecfg.max_site_distance_vox = esdf_integrator_max_site_distance_vox_;
  ecfg.slice_min_z_m = esdf_slice_min_height_;
  ecfg.slice_max_z_m = esdf_slice_max_height_;

  const bool use_dyn = (mapping_type_ == "dynamic");
  const bool need_static = (pub_static_slice_->get_subscription_count() > 0u ||
                            pub_static_esdf_pc_->get_subscription_count() > 0u ||
                            pub_static_occ_grid_->get_subscription_count() > 0u);
  const bool need_dyn_layer = (use_dyn && pub_dynamic_occ_layer_->get_subscription_count() > 0u);
  const bool need_dyn_esdf = (use_dyn && (pub_dynamic_esdf_pc_->get_subscription_count() > 0u ||
                                          pub_dynamic_slice_->get_subscription_count() > 0u ||
                                          pub_dynamic_occ_grid_->get_subscription_count() > 0u));

  EsdfSlice2D static_slice{};
  EsdfSlice2D combined_slice{};
  EsdfSlice2D dynamic_slice{};
  std::vector<Vec3f> dyn_pts;
  bool has_static = false;
  bool has_dynamic_slice = false;
  const bool need_dyn_slice_or_grid =
      (use_dyn && (pub_dynamic_slice_->get_subscription_count() > 0u ||
                   pub_dynamic_occ_grid_->get_subscription_count() > 0u));
  constexpr float kUnkOpt = kEsdfUnknownDistanceOptimistic;

  {
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
      return;
    }
    if (esdf_mode_ == "3d") {
      if (use_dyn) {
        dyn_layer_->compute_combined_esdf_3d(*mapper_, *esdf_int_, ecfg, 12u);
      } else {
        esdf_int_->compute_esdf_3d(*mapper_, ecfg, 12u);
      }
      combined_slice = esdf_int_->extract_slice_2d(*mapper_, ecfg, kUnkOpt);
      if (need_static) {
        static_slice = combined_slice;
        has_static = true;
      }
    } else {
      if (use_dyn) {
        if (need_static) {
          static_slice = dyn_layer_->compute_fast_slice_2d(
              *mapper_, ecfg, gpu::Slice2DMode::kStaticOnly, nullptr, kUnkOpt);
          has_static = true;
        }
        combined_slice = dyn_layer_->compute_fast_slice_2d(
            *mapper_, ecfg, gpu::Slice2DMode::kCombined, nullptr, kUnkOpt);
      } else {
        combined_slice = dyn_layer_->compute_fast_slice_2d(
            *mapper_, ecfg, gpu::Slice2DMode::kStaticOnly, nullptr, kUnkOpt);
        if (need_static) {
          static_slice = combined_slice;
          has_static = true;
        }
      }
    }
    if (need_dyn_layer || need_dyn_esdf) {
      dyn_layer_->extract_dynamic_occupied_points(*mapper_, dyn_pts);
    }
    if (need_dyn_slice_or_grid && !dyn_pts.empty()) {
      dynamic_slice = dyn_layer_->compute_fast_slice_2d(
          *mapper_, ecfg, gpu::Slice2DMode::kDynamicOnly, nullptr, kUnkOpt);
      has_dynamic_slice = true;
    }
  }

  std_msgs::msg::Header header{};
  header.stamp = this->now();
  header.frame_id = global_frame_;

  if (combined_slice.width > 0 && combined_slice.height > 0) {
    if (pub_combined_slice_->get_subscription_count() > 0u) {
      pub_combined_slice_->publish(
          slice_to_ros(combined_slice, header, esdf_slice_height_, kUnkOpt));
    }
    if (pub_esdf_grid_->get_subscription_count() > 0u ||
        pub_combined_occ_grid_->get_subscription_count() > 0u) {
      const auto grid_msg =
          slice_to_occupancy_grid(combined_slice, header, esdf_slice_height_, 1.0f, kUnkOpt);
      if (pub_esdf_grid_->get_subscription_count() > 0u) {
        pub_esdf_grid_->publish(grid_msg);
      }
      if (pub_combined_occ_grid_->get_subscription_count() > 0u) {
        pub_combined_occ_grid_->publish(grid_msg);
      }
    }
    if (pub_combined_esdf_pc_->get_subscription_count() > 0u) {
      pub_combined_esdf_pc_->publish(
          slice_to_pointcloud2(combined_slice, header, esdf_slice_height_, kUnkOpt));
    }
    if (pub_esdf_slice_bounds_->get_subscription_count() > 0u) {
      pub_esdf_slice_bounds_->publish(slice_bounds_to_marker(combined_slice, esdf_slice_min_height_,
                                                             esdf_slice_max_height_, header));
    }
  }
  if (has_static && static_slice.width > 0 && static_slice.height > 0) {
    if (pub_static_slice_->get_subscription_count() > 0u) {
      pub_static_slice_->publish(slice_to_ros(static_slice, header, esdf_slice_height_, kUnkOpt));
    }
    if (pub_static_esdf_pc_->get_subscription_count() > 0u) {
      pub_static_esdf_pc_->publish(
          slice_to_pointcloud2(static_slice, header, esdf_slice_height_, kUnkOpt));
    }
    if (pub_static_occ_grid_->get_subscription_count() > 0u) {
      pub_static_occ_grid_->publish(
          slice_to_occupancy_grid(static_slice, header, esdf_slice_height_, 1.0f, kUnkOpt));
    }
  }
  if (need_dyn_layer) {
    pub_dynamic_occ_layer_->publish(dynamic_voxels_to_layer(
        dyn_pts, voxel_size_, block_size_from_voxel_size(voxel_size_), header));
  }
  if (has_dynamic_slice && dynamic_slice.width > 0 && dynamic_slice.height > 0) {
    if (pub_dynamic_slice_->get_subscription_count() > 0u) {
      pub_dynamic_slice_->publish(slice_to_ros(dynamic_slice, header, esdf_slice_height_, kUnkOpt));
    }
    if (pub_dynamic_occ_grid_->get_subscription_count() > 0u) {
      pub_dynamic_occ_grid_->publish(
          slice_to_occupancy_grid(dynamic_slice, header, esdf_slice_height_, 1.0f, kUnkOpt));
    }
  } else if (need_dyn_slice_or_grid && combined_slice.width > 0 && combined_slice.height > 0) {
    EsdfSlice2D empty_dyn = combined_slice;
    std::fill(empty_dyn.distances.begin(), empty_dyn.distances.end(), kUnkOpt);
    if (pub_dynamic_slice_->get_subscription_count() > 0u) {
      pub_dynamic_slice_->publish(slice_to_ros(empty_dyn, header, esdf_slice_height_, kUnkOpt));
    }
    if (pub_dynamic_occ_grid_->get_subscription_count() > 0u) {
      pub_dynamic_occ_grid_->publish(
          slice_to_occupancy_grid(empty_dyn, header, esdf_slice_height_, 1.0f, kUnkOpt));
    }
  }
  if (pub_dynamic_esdf_pc_->get_subscription_count() > 0u) {
    pub_dynamic_esdf_pc_->publish(
        dynamic_points_to_esdf_pointcloud2(dyn_pts, header, esdf_slice_height_));
  }
}

void VkbloxNode::on_mesh_timer() {
  const size_t mesh_subs = pub_mesh_->get_subscription_count();
  const bool has_any_sub = (mesh_subs > 0u || pub_mesh_marker_->get_subscription_count() > 0u ||
                            pub_color_layer_->get_subscription_count() > 0u ||
                            pub_tsdf_layer_->get_subscription_count() > 0u);
  if (!has_any_sub) {
    last_mesh_sub_count_ = 0u;
    return;
  }

  std::vector<gpu::MeshBlockData> dirty_blocks;
  std::vector<Index3D> cleared_blocks;
  io::TriangleMesh full_mesh{};
  bool new_sub = false;
  bool emit_marker = false;

  {
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
      return;
    }

    new_sub = (mesh_subs > last_mesh_sub_count_);
    last_mesh_sub_count_ = mesh_subs;

    cleared_blocks = mapper_->consume_cleared_block_indices();

    std::vector<uint32_t> target_slots;
    if (new_sub) {
      RCLCPP_INFO(get_logger(), "Got a new mesh subscriber, sending entire map.");
      mapper_->consume_mesh_dirty_slots();
      target_slots = mapper_->collect_active_slots();
    } else {
      target_slots = mapper_->consume_mesh_dirty_slots();
    }

    if (!target_slots.empty()) {
      mesh_ext_->extract_blocks_incremental(*mapper_, target_slots, dirty_blocks,
                                            mesh_integrator_min_weight_,
                                            mesh_integrator_weld_vertices_);
    }

    if (pub_mesh_marker_->get_subscription_count() > 0u) {
      mesh_ext_->extract_mesh(*mapper_, full_mesh, mesh_integrator_min_weight_, false);
      emit_marker = !full_mesh.vertices.empty();
    }
  }

  std_msgs::msg::Header header{};
  header.stamp = this->now();
  header.frame_id = global_frame_;

  std::vector<gpu::MeshBlockData> publish_blocks;
  publish_blocks.reserve(dirty_blocks.size() + cleared_blocks.size());
  if (new_sub) {
    published_mesh_blocks_.clear();
  }

  // Emit empty MeshBlocks for blocks evicted by decay_blocks() / decay_tsdf() (upstream
  // getClearedBlocks).
  if (!new_sub) {
    for (const auto& cb : cleared_blocks) {
      const uint64_t key = pack_mesh_block_key(cb);
      if (published_mesh_blocks_.erase(key) > 0u) {
        gpu::MeshBlockData empty_blk{};
        empty_blk.block_index = cb;
        publish_blocks.push_back(std::move(empty_blk));
      }
    }
  }

  for (auto& blk : dirty_blocks) {
    const uint64_t key = pack_mesh_block_key(blk.block_index);
    if (!blk.mesh.vertices.empty()) {
      published_mesh_blocks_.insert(key);
      publish_blocks.push_back(std::move(blk));
    } else if (!new_sub && published_mesh_blocks_.erase(key) > 0u) {
      publish_blocks.push_back(std::move(blk));
    }
  }

  if (!publish_blocks.empty() || new_sub) {
    const float bs = block_size_from_voxel_size(voxel_size_);
    pub_mesh_->publish(mesh_blocks_to_ros(publish_blocks, header, bs, new_sub));
    if (pub_color_layer_->get_subscription_count() > 0u) {
      pub_color_layer_->publish(
          mesh_blocks_to_voxel_layer(publish_blocks, voxel_size_, bs, header, true));
    }
    if (pub_tsdf_layer_->get_subscription_count() > 0u) {
      pub_tsdf_layer_->publish(
          mesh_blocks_to_voxel_layer(publish_blocks, voxel_size_, bs, header, false));
    }
  }

  if (emit_marker) {
    pub_mesh_marker_->publish(mesh_to_marker(full_mesh, header));
  }
}

void VkbloxNode::on_save_ply(const std::shared_ptr<vkblox_msgs::srv::FilePath::Request>& req,
                             const std::shared_ptr<vkblox_msgs::srv::FilePath::Response>& res) {
  try {
    io::TriangleMesh mesh{};
    {
      std::lock_guard<std::mutex> lock(gpu_mutex_);
      mesh_ext_->extract_mesh(*mapper_, mesh, mesh_integrator_min_weight_, false);
    }
    io::write_triangle_mesh_ply(mesh, req->file_path);
    res->success = true;
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_logger(), "Failed to save PLY (%s): %s", req->file_path.c_str(), e.what());
    res->success = false;
  }
}

}  // namespace vkblox::ros

RCLCPP_COMPONENTS_REGISTER_NODE(vkblox::ros::VkbloxNode)
