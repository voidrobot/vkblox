#include "qublox_ros/qublox_node.hpp"

#include <rclcpp_components/register_node_macro.hpp>

#include <chrono>

namespace qublox::ros {

QubloxNode::QubloxNode(const rclcpp::NodeOptions& options)
    : rclcpp::Node("qublox_node", options) {
  global_frame_ = this->declare_parameter<std::string>("global_frame", "odom");
  mapping_type_ = this->declare_parameter<std::string>("mapping_type", "static_tsdf");
  esdf_mode_ = this->declare_parameter<std::string>("esdf_mode", "2d");
  voxel_size_ = static_cast<float>(this->declare_parameter<double>("voxel_size", 0.05));
  max_integration_distance_m_ =
      static_cast<float>(this->declare_parameter<double>("max_integration_distance_m", 5.0));
  esdf_slice_min_height_ =
      static_cast<float>(this->declare_parameter<double>("esdf_slice_min_height", 0.0));
  esdf_slice_max_height_ =
      static_cast<float>(this->declare_parameter<double>("esdf_slice_max_height", 1.0));
  esdf_slice_height_ =
      static_cast<float>(this->declare_parameter<double>("esdf_slice_height", 0.5));
  update_esdf_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("update_esdf_rate_hz", 10.0));
  update_mesh_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("update_mesh_rate_hz", 5.0));
  integrate_color_rate_hz_ =
      static_cast<float>(this->declare_parameter<double>("integrate_color_rate_hz", 5.0));
  decay_radius_m_ = static_cast<float>(this->declare_parameter<double>("decay_radius_m", 15.0));
  max_age_frames_ = this->declare_parameter<int>("max_age_frames", 0);
  input_qos_ = this->declare_parameter<std::string>("input_qos", "DEFAULT");

  const int max_blocks = this->declare_parameter<int>("max_blocks", 8192);

  vk::ContextOptions ctx_opts{};
  ctx_opts.enable_validation = false;
  vk_ctx_ = std::make_unique<vk::VulkanContext>(ctx_opts);

  gpu::VulkanTsdfMapperConfig mcfg{};
  mcfg.voxel_size_m = voxel_size_;
  mcfg.max_blocks = static_cast<uint32_t>(max_blocks);
  mcfg.hash_capacity = static_cast<uint32_t>(max_blocks) * 4u;
  mcfg.integrator.max_integration_distance_m = max_integration_distance_m_;

  mapper_ = std::make_unique<gpu::VulkanTsdfMapper>(*vk_ctx_, mcfg);
  esdf_int_ = std::make_unique<gpu::VulkanEsdfIntegrator>(*vk_ctx_, mcfg.max_blocks);
  mesh_ext_ = std::make_unique<gpu::VulkanMeshExtractor>(*vk_ctx_, mcfg.max_blocks, 524288u);
  dyn_layer_ = std::make_unique<gpu::VulkanDynamicLayer>(*vk_ctx_, mcfg.max_blocks);

  RCLCPP_INFO(
      get_logger(),
      "qublox_node initialized on Vulkan device [%s] (voxel=%.3fm, mode=%s, esdf=%s, global_frame=%s)",
      vk_ctx_->device_info().device_name.c_str(),
      voxel_size_,
      mapping_type_.c_str(),
      esdf_mode_.c_str(),
      global_frame_.c_str());

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  // Matches upstream nvblox_sim.yaml: input_qos="DEFAULT" (RELIABLE) for Isaac Sim,
  // or "SENSOR_DATA" (BEST_EFFORT) for real cameras; keep_last(1) prevents stale queue buildup.
  rclcpp::QoS sensor_qos =
      (input_qos_ == "SENSOR_DATA")
          ? rclcpp::SensorDataQoS().keep_last(1)
          : rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
  sub_cam_info_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
      "camera_0/depth/camera_info", sensor_qos,
      std::bind(&QubloxNode::on_camera_info, this, std::placeholders::_1));
  sub_depth_ = this->create_subscription<sensor_msgs::msg::Image>(
      "camera_0/depth/image", sensor_qos,
      std::bind(&QubloxNode::on_depth_image, this, std::placeholders::_1));
  sub_color_ = this->create_subscription<sensor_msgs::msg::Image>(
      "camera_0/color/image", sensor_qos,
      std::bind(&QubloxNode::on_color_image, this, std::placeholders::_1));
  sub_mask_ = this->create_subscription<sensor_msgs::msg::Image>(
      "camera_0/mask/image", sensor_qos,
      std::bind(&QubloxNode::on_mask_image, this, std::placeholders::_1));

  pub_static_slice_ =
      this->create_publisher<qublox_msgs::msg::DistanceMapSlice>("~/static_map_slice", 10);
  pub_combined_slice_ =
      this->create_publisher<qublox_msgs::msg::DistanceMapSlice>("~/combined_map_slice", 10);
  pub_esdf_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/esdf_map_grid", 10);
  pub_static_esdf_pc_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/static_esdf_pointcloud", 10);
  pub_dynamic_esdf_pc_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/dynamic_esdf_pointcloud", 10);
  pub_combined_esdf_pc_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/combined_esdf_pointcloud", 10);
  pub_dynamic_occ_layer_ =
      this->create_publisher<qublox_msgs::msg::VoxelBlockLayer>("~/dynamic_occupancy_layer", 10);
  pub_depth_overlay_ =
      this->create_publisher<sensor_msgs::msg::Image>("~/dynamic_depth_frame_overlay", 10);
  pub_mesh_ = this->create_publisher<qublox_msgs::msg::Mesh>("~/mesh", 10);
  pub_mesh_marker_ = this->create_publisher<visualization_msgs::msg::Marker>("~/mesh_marker", 10);

  srv_save_ply_ = this->create_service<qublox_msgs::srv::FilePath>(
      "~/save_ply",
      std::bind(&QubloxNode::on_save_ply, this, std::placeholders::_1, std::placeholders::_2));

  if (update_esdf_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / update_esdf_rate_hz_);
    timer_esdf_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&QubloxNode::on_esdf_timer, this));
  }
  if (update_mesh_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / update_mesh_rate_hz_);
    timer_mesh_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&QubloxNode::on_mesh_timer, this));
  }
}

void QubloxNode::on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  latest_camera_ = camera_from_ros(*msg);
}

void QubloxNode::on_color_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  ColorImage color{};
  if (!color_image_from_ros(*msg, color)) {
    return;
  }
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  latest_color_ = std::move(color);
}

void QubloxNode::on_mask_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  MaskImage mask{};
  if (!mask_image_from_ros(*msg, mask)) {
    return;
  }
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  latest_mask_ = std::move(mask);
}

void QubloxNode::on_depth_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  DepthImage depth{};
  if (!depth_image_from_ros(*msg, depth)) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "Unsupported depth encoding: %s", msg->encoding.c_str());
    return;
  }

  geometry_msgs::msg::TransformStamped tf_stamped;
  try {
    tf_stamped = tf_buffer_->lookupTransform(
        global_frame_, msg->header.frame_id, msg->header.stamp, rclcpp::Duration::from_seconds(0.05));
  } catch (const tf2::TransformException&) {
    try {
      tf_stamped = tf_buffer_->lookupTransform(
          global_frame_, msg->header.frame_id, tf2::TimePointZero);
    } catch (const tf2::TransformException& ex) {
      RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000, "TF lookup failed (%s -> %s): %s",
          global_frame_.c_str(), msg->header.frame_id.c_str(), ex.what());
      return;
    }
  }

  const Transform T_L_C = transform_from_ros(tf_stamped);

  std::lock_guard<std::mutex> lock(gpu_mutex_);
  if (!latest_camera_.has_value()) {
    return;
  }
  const Camera cam = *latest_camera_;
  const bool is_dynamic = (mapping_type_ == "dynamic");
  const MaskImage* mask_ptr =
      (is_dynamic && latest_mask_.has_value() &&
       latest_mask_->width == depth.width && latest_mask_->height == depth.height)
          ? &(*latest_mask_)
          : nullptr;

  mapper_->integrate_depth(depth, cam, T_L_C, mask_ptr);

  // Throttle color integration to integrate_color_rate_hz_ (upstream nvblox_base.yaml: 5.0 Hz).
  if (integrate_color_rate_hz_ > 0.0f && latest_color_.has_value() &&
      latest_color_->width == depth.width && latest_color_->height == depth.height) {
    const auto now_tp = std::chrono::steady_clock::now();
    const double dt_s = std::chrono::duration<double>(now_tp - last_color_integ_time_).count();
    if (last_color_integ_time_.time_since_epoch().count() == 0 ||
        dt_s >= (1.0 / static_cast<double>(integrate_color_rate_hz_))) {
      mapper_->integrate_color(*latest_color_, depth, cam, T_L_C, mask_ptr);
      last_color_integ_time_ = now_tp;
    }
  }

  if (is_dynamic) {
    dyn_layer_->integrate_dynamic_occupancy(*mapper_, true);
  }

  if (pub_depth_overlay_->get_subscription_count() > 0u) {
    pub_depth_overlay_->publish(
        depth_mask_overlay_to_ros(depth, mask_ptr, msg->header, max_integration_distance_m_));
  }

  ++integrated_frames_;
  if ((decay_radius_m_ > 0.0f || max_age_frames_ > 0) && (integrated_frames_ % 30 == 0)) {
    mapper_->decay_blocks(T_L_C.t, decay_radius_m_, static_cast<uint32_t>(max_age_frames_));
  }
}

void QubloxNode::on_esdf_timer() {
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
    return;
  }

  cpu_ref::EsdfIntegratorConfig ecfg{};
  ecfg.slice_min_z_m = esdf_slice_min_height_;
  ecfg.slice_max_z_m = esdf_slice_max_height_;

  std_msgs::msg::Header header{};
  header.stamp = this->now();
  header.frame_id = global_frame_;

  const bool use_dyn = (mapping_type_ == "dynamic");
  if (use_dyn) {
    dyn_layer_->decay_dynamic_occupancy(*mapper_);
  }
  EsdfSlice2D combined_slice{};
  if (esdf_mode_ == "3d") {
    if (use_dyn) {
      dyn_layer_->compute_combined_esdf_3d(*mapper_, *esdf_int_, ecfg, 12u);
    } else {
      esdf_int_->compute_esdf_3d(*mapper_, ecfg, 12u);
    }
    combined_slice = esdf_int_->extract_slice_2d(*mapper_, ecfg);
    auto msg = slice_to_ros(combined_slice, header, esdf_slice_height_);
    pub_static_slice_->publish(msg);
    pub_combined_slice_->publish(msg);
  } else {
    if (use_dyn) {
      if (pub_static_slice_->get_subscription_count() > 0u ||
          pub_static_esdf_pc_->get_subscription_count() > 0u) {
        const auto static_slice = dyn_layer_->compute_fast_slice_2d(*mapper_, ecfg, false);
        if (pub_static_slice_->get_subscription_count() > 0u) {
          pub_static_slice_->publish(slice_to_ros(static_slice, header, esdf_slice_height_));
        }
        if (pub_static_esdf_pc_->get_subscription_count() > 0u) {
          pub_static_esdf_pc_->publish(
              slice_to_pointcloud2(static_slice, header, esdf_slice_height_));
        }
      }
      combined_slice = dyn_layer_->compute_fast_slice_2d(*mapper_, ecfg, true);
      pub_combined_slice_->publish(slice_to_ros(combined_slice, header, esdf_slice_height_));
    } else {
      combined_slice = dyn_layer_->compute_fast_slice_2d(*mapper_, ecfg, false);
      if (pub_static_slice_->get_subscription_count() > 0u) {
        pub_static_slice_->publish(slice_to_ros(combined_slice, header, esdf_slice_height_));
      }
      if (pub_static_esdf_pc_->get_subscription_count() > 0u) {
        pub_static_esdf_pc_->publish(
            slice_to_pointcloud2(combined_slice, header, esdf_slice_height_));
      }
      pub_combined_slice_->publish(slice_to_ros(combined_slice, header, esdf_slice_height_));
    }
  }

  if (pub_esdf_grid_->get_subscription_count() > 0u) {
    pub_esdf_grid_->publish(slice_to_occupancy_grid(combined_slice, header, esdf_slice_height_));
  }
  if (pub_combined_esdf_pc_->get_subscription_count() > 0u) {
    pub_combined_esdf_pc_->publish(
        slice_to_pointcloud2(combined_slice, header, esdf_slice_height_));
  }
  if (use_dyn && pub_dynamic_occ_layer_->get_subscription_count() > 0u) {
    std::vector<Vec3f> dyn_pts;
    dyn_layer_->extract_dynamic_occupied_points(*mapper_, dyn_pts);
    pub_dynamic_occ_layer_->publish(dynamic_voxels_to_layer(
        dyn_pts, voxel_size_, block_size_from_voxel_size(voxel_size_), header));
  }
}

void QubloxNode::on_mesh_timer() {
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
    return;
  }

  // Incremental block-wise meshing (upstream nvblox BlocksToUpdateTracker + integrateBlocksGPU).
  const auto dirty_slots = mapper_->consume_mesh_dirty_slots();
  if (dirty_slots.empty()) {
    return;
  }

  std::vector<gpu::MeshBlockData> dirty_blocks;
  const auto stats = mesh_ext_->extract_blocks_incremental(*mapper_, dirty_slots, dirty_blocks);
  if (stats.active_blocks == 0u) {
    return;
  }

  std_msgs::msg::Header header{};
  header.stamp = this->now();
  header.frame_id = global_frame_;

  pub_mesh_->publish(
      mesh_blocks_to_ros(dirty_blocks, header, block_size_from_voxel_size(voxel_size_), false));

  if (pub_mesh_marker_->get_subscription_count() > 0u) {
    io::TriangleMesh full_mesh{};
    mesh_ext_->extract_mesh(*mapper_, full_mesh);
    if (!full_mesh.vertices.empty()) {
      pub_mesh_marker_->publish(mesh_to_marker(full_mesh, header));
    }
  }
}

void QubloxNode::on_save_ply(
    const std::shared_ptr<qublox_msgs::srv::FilePath::Request> req,
    std::shared_ptr<qublox_msgs::srv::FilePath::Response> res) {
  std::lock_guard<std::mutex> lock(gpu_mutex_);
  try {
    io::TriangleMesh mesh{};
    mesh_ext_->extract_mesh(*mapper_, mesh);
    io::write_triangle_mesh_ply(mesh, req->file_path);
    res->success = true;
  } catch (const std::exception& e) {
    RCLCPP_ERROR(get_logger(), "Failed to save PLY (%s): %s", req->file_path.c_str(), e.what());
    res->success = false;
  }
}

}  // namespace qublox::ros

RCLCPP_COMPONENTS_REGISTER_NODE(qublox::ros::QubloxNode)
