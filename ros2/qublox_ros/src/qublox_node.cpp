#include <cstring>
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

  const int max_blocks = this->declare_parameter<int>("max_blocks", 32768);
  if (esdf_mode_ == "3d" && max_blocks > 8192) {
    RCLCPP_WARN(
        get_logger(),
        "esdf_mode='3d' with max_blocks=%d requires %d MiB for 3D ESDF pool (may exceed 128 MiB "
        "maxStorageBufferRange on Adreno A623; consider max_blocks<=8192 for 3D ESDF).",
        max_blocks,
        static_cast<int>((static_cast<int64_t>(max_blocks) * 8192LL) / (1024LL * 1024LL)));
  }

  vk::ContextOptions ctx_opts{};
  ctx_opts.enable_validation = false;
  vk_ctx_ = std::make_unique<vk::VulkanContext>(ctx_opts);

  gpu::VulkanTsdfMapperConfig mcfg{};
  mcfg.voxel_size_m = voxel_size_;
  mcfg.max_blocks = static_cast<uint32_t>(max_blocks);
  mcfg.hash_capacity = static_cast<uint32_t>(max_blocks) * 4u;
  mcfg.integrator.max_integration_distance_m = max_integration_distance_m_;

  mapper_ = std::make_unique<gpu::VulkanTsdfMapper>(*vk_ctx_, mcfg);
  if (esdf_mode_ == "3d") {
    esdf_int_ = std::make_unique<gpu::VulkanEsdfIntegrator>(*vk_ctx_, mcfg.max_blocks);
  }
  mesh_ext_ = std::make_unique<gpu::VulkanMeshExtractor>(*vk_ctx_, mcfg.max_blocks, 524288u);
  dyn_layer_ = std::make_unique<gpu::VulkanDynamicLayer>(*vk_ctx_, mcfg.max_blocks);

  RCLCPP_INFO(
      get_logger(),
      "qublox_node initialized on Vulkan device [%s] (voxel=%.3fm, max_blocks=%u, mode=%s, esdf=%s, global_frame=%s)",
      vk_ctx_->device_info().device_name.c_str(),
      voxel_size_,
      mcfg.max_blocks,
      mapping_type_.c_str(),
      esdf_mode_.c_str(),
      global_frame_.c_str());

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(this->get_clock());
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

  cb_group_sensor_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  cb_group_esdf_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  cb_group_mesh_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  rclcpp::SubscriptionOptions sensor_sub_opts;
  sensor_sub_opts.callback_group = cb_group_sensor_;

  // Matches upstream nvblox_sim.yaml: input_qos="DEFAULT" (RELIABLE) for Isaac Sim,
  // or "SENSOR_DATA" (BEST_EFFORT) for real cameras; keep_last(1) prevents stale queue buildup.
  rclcpp::QoS sensor_qos =
      (input_qos_ == "SENSOR_DATA")
          ? rclcpp::SensorDataQoS().keep_last(1)
          : rclcpp::QoS(rclcpp::KeepLast(1)).reliable();
  sub_cam_info_ = this->create_subscription<sensor_msgs::msg::CameraInfo>(
      "camera_0/depth/camera_info", sensor_qos,
      std::bind(&QubloxNode::on_camera_info, this, std::placeholders::_1), sensor_sub_opts);
  sub_depth_ = this->create_subscription<sensor_msgs::msg::Image>(
      "camera_0/depth/image", sensor_qos,
      std::bind(&QubloxNode::on_depth_image, this, std::placeholders::_1), sensor_sub_opts);
  sub_color_ = this->create_subscription<sensor_msgs::msg::Image>(
      "camera_0/color/image", sensor_qos,
      std::bind(&QubloxNode::on_color_image, this, std::placeholders::_1), sensor_sub_opts);
  sub_mask_ = this->create_subscription<sensor_msgs::msg::Image>(
      "camera_0/mask/image", sensor_qos,
      std::bind(&QubloxNode::on_mask_image, this, std::placeholders::_1), sensor_sub_opts);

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
  // Tier 2 subscriber-gated publishers matching upstream nvblox_node
  pub_color_layer_ =
      this->create_publisher<qublox_msgs::msg::VoxelBlockLayer>("~/color_layer", 10);
  pub_tsdf_layer_ =
      this->create_publisher<qublox_msgs::msg::VoxelBlockLayer>("~/tsdf_layer", 10);
  pub_esdf_slice_bounds_ =
      this->create_publisher<visualization_msgs::msg::Marker>("~/esdf_slice_bounds", 10);
  pub_back_projected_depth_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/back_projected_depth", 10);
  pub_dynamic_points_ =
      this->create_publisher<sensor_msgs::msg::PointCloud2>("~/dynamic_points", 10);
  pub_color_overlay_ =
      this->create_publisher<sensor_msgs::msg::Image>("~/dynamic_color_frame_overlay", 10);
  pub_dynamic_slice_ =
      this->create_publisher<qublox_msgs::msg::DistanceMapSlice>("~/dynamic_map_slice", 10);
  pub_static_occ_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/static_occupancy_grid", 10);
  pub_dynamic_occ_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/dynamic_occupancy_grid", 10);
  pub_combined_occ_grid_ =
      this->create_publisher<nav_msgs::msg::OccupancyGrid>("~/combined_occupancy_grid", 10);

  srv_save_ply_ = this->create_service<qublox_msgs::srv::FilePath>(
      "~/save_ply",
      std::bind(&QubloxNode::on_save_ply, this, std::placeholders::_1, std::placeholders::_2));

  if (update_esdf_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / update_esdf_rate_hz_);
    timer_esdf_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&QubloxNode::on_esdf_timer, this),
        cb_group_esdf_);
  }
  if (update_mesh_rate_hz_ > 0.0f) {
    const auto period = std::chrono::duration<double>(1.0 / update_mesh_rate_hz_);
    timer_mesh_ = this->create_wall_timer(
        std::chrono::duration_cast<std::chrono::milliseconds>(period),
        std::bind(&QubloxNode::on_mesh_timer, this),
        cb_group_mesh_);
  }
}

void QubloxNode::on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg) {
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  latest_camera_ = camera_from_ros(*msg);
}

void QubloxNode::on_color_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  ColorImage color{};
  if (!color_image_from_ros(*msg, color)) {
    return;
  }
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  latest_color_ = std::move(color);
}

void QubloxNode::on_mask_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  MaskImage mask{};
  if (!mask_image_from_ros(*msg, mask)) {
    return;
  }
  std::lock_guard<std::mutex> lock(sensor_mutex_);
  latest_mask_ = std::move(mask);
}

void QubloxNode::on_depth_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg) {
  DepthImage depth{};
  if (!depth_image_from_ros(*msg, depth)) {
    RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 5000, "Unsupported depth encoding: %s", msg->encoding.c_str());
    return;
  }

  // Non-blocking TF lookup (0ms timeout) so depth callback never stalls the executor;
  // falls back immediately to latest available transform (TimePointZero).
  geometry_msgs::msg::TransformStamped tf_stamped;
  try {
    tf_stamped = tf_buffer_->lookupTransform(
        global_frame_, msg->header.frame_id, msg->header.stamp);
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

  // Snapshot latest camera/color/mask without blocking on gpu_mutex_.
  std::optional<Camera> cam_opt;
  std::optional<ColorImage> color_copy;
  std::optional<MaskImage> mask_copy;
  {
    std::lock_guard<std::mutex> slock(sensor_mutex_);
    cam_opt = latest_camera_;
    if (latest_color_.has_value() &&
        latest_color_->width == depth.width && latest_color_->height == depth.height) {
      color_copy = latest_color_;
    }
    if (mapping_type_ == "dynamic" && latest_mask_.has_value() &&
        latest_mask_->width == depth.width && latest_mask_->height == depth.height) {
      mask_copy = latest_mask_;
    }
  }
  if (!cam_opt.has_value()) {
    return;
  }

  const Camera cam = *cam_opt;
  const bool is_dynamic = (mapping_type_ == "dynamic");
  const MaskImage* mask_ptr = mask_copy.has_value() ? &(*mask_copy) : nullptr;

  {
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    mapper_->integrate_depth(depth, cam, T_L_C, mask_ptr);

    // Throttle color integration to integrate_color_rate_hz_ (upstream nvblox_base.yaml: 5.0 Hz).
    if (integrate_color_rate_hz_ > 0.0f && color_copy.has_value()) {
      const auto now_tp = std::chrono::steady_clock::now();
      const double dt_s = std::chrono::duration<double>(now_tp - last_color_integ_time_).count();
      if (last_color_integ_time_.time_since_epoch().count() == 0 ||
          dt_s >= (1.0 / static_cast<double>(integrate_color_rate_hz_))) {
        mapper_->integrate_color(*color_copy, depth, cam, T_L_C, mask_ptr);
        last_color_integ_time_ = now_tp;
      }
    }

    if (is_dynamic) {
      dyn_layer_->integrate_dynamic_occupancy(*mapper_, true);
    }

    ++integrated_frames_;
    if ((decay_radius_m_ > 0.0f || max_age_frames_ > 0) && (integrated_frames_ % 30 == 0)) {
      mapper_->decay_blocks(T_L_C.t, decay_radius_m_, static_cast<uint32_t>(max_age_frames_));
    }
  }

  if (pub_depth_overlay_->get_subscription_count() > 0u) {
    // Upstream nvblox image_masker.cu L158: max_depth_display_m = 20.0f
    pub_depth_overlay_->publish(depth_mask_overlay_to_ros(
        depth, mask_ptr, msg->header, 20.0f));
  }
  if (color_copy.has_value() && pub_color_overlay_->get_subscription_count() > 0u) {
    pub_color_overlay_->publish(color_mask_overlay_to_ros(*color_copy, mask_ptr, msg->header));
  }
  if (pub_back_projected_depth_->get_subscription_count() > 0u) {
    std_msgs::msg::Header world_hdr = msg->header;
    world_hdr.frame_id = global_frame_;
    pub_back_projected_depth_->publish(depth_to_pointcloud2(
        depth, cam, T_L_C, world_hdr, 0.1f, max_integration_distance_m_, 4u,
        nullptr, false));
  }
  if (is_dynamic && mask_ptr != nullptr && pub_dynamic_points_->get_subscription_count() > 0u) {
    std_msgs::msg::Header world_hdr = msg->header;
    world_hdr.frame_id = global_frame_;
    pub_dynamic_points_->publish(depth_to_pointcloud2(
        depth, cam, T_L_C, world_hdr, 0.1f, max_integration_distance_m_, 2u,
        mask_ptr, true));
  }
}

void QubloxNode::on_esdf_timer() {
  cpu_ref::EsdfIntegratorConfig ecfg{};
  ecfg.slice_min_z_m = esdf_slice_min_height_;
  ecfg.slice_max_z_m = esdf_slice_max_height_;

  const bool use_dyn = (mapping_type_ == "dynamic");
  const bool need_static =
      (pub_static_slice_->get_subscription_count() > 0u ||
       pub_static_esdf_pc_->get_subscription_count() > 0u ||
       pub_static_occ_grid_->get_subscription_count() > 0u);
  const bool need_dyn_layer = (use_dyn && pub_dynamic_occ_layer_->get_subscription_count() > 0u);
  const bool need_dyn_esdf =
      (use_dyn &&
       (pub_dynamic_esdf_pc_->get_subscription_count() > 0u ||
        pub_dynamic_slice_->get_subscription_count() > 0u ||
        pub_dynamic_occ_grid_->get_subscription_count() > 0u));

  EsdfSlice2D static_slice{};
  EsdfSlice2D combined_slice{};
  std::vector<Vec3f> dyn_pts;
  bool has_static = false;

  {
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
      return;
    }
    if (use_dyn) {
      dyn_layer_->decay_dynamic_occupancy(*mapper_);
    }
    if (esdf_mode_ == "3d") {
      if (use_dyn) {
        dyn_layer_->compute_combined_esdf_3d(*mapper_, *esdf_int_, ecfg, 12u);
      } else {
        esdf_int_->compute_esdf_3d(*mapper_, ecfg, 12u);
      }
      combined_slice = esdf_int_->extract_slice_2d(*mapper_, ecfg);
      if (need_static) {
        static_slice = combined_slice;
        has_static = true;
      }
    } else {
      if (use_dyn) {
        if (need_static) {
          static_slice = dyn_layer_->compute_fast_slice_2d(*mapper_, ecfg, false);
          has_static = true;
        }
        combined_slice = dyn_layer_->compute_fast_slice_2d(*mapper_, ecfg, true);
      } else {
        combined_slice = dyn_layer_->compute_fast_slice_2d(*mapper_, ecfg, false);
        if (need_static) {
          static_slice = combined_slice;
          has_static = true;
        }
      }
    }
    if (need_dyn_layer || need_dyn_esdf) {
      dyn_layer_->extract_dynamic_occupied_points(*mapper_, dyn_pts);
    }
    last_esdf_frame_ = integrated_frames_;
  }

  // Serialize and publish outside gpu_mutex_ so depth integration never starves!
  std_msgs::msg::Header header{};
  header.stamp = this->now();
  header.frame_id = global_frame_;

  if (has_static) {
    if (pub_static_slice_->get_subscription_count() > 0u) {
      pub_static_slice_->publish(slice_to_ros(static_slice, header, esdf_slice_height_));
    }
    if (pub_static_esdf_pc_->get_subscription_count() > 0u) {
      pub_static_esdf_pc_->publish(
          slice_to_pointcloud2(static_slice, header, esdf_slice_height_));
    }
    if (pub_static_occ_grid_->get_subscription_count() > 0u) {
      pub_static_occ_grid_->publish(
          slice_to_occupancy_grid(static_slice, header, esdf_slice_height_));
    }
  }
  pub_combined_slice_->publish(slice_to_ros(combined_slice, header, esdf_slice_height_));
  if (pub_esdf_grid_->get_subscription_count() > 0u) {
    pub_esdf_grid_->publish(slice_to_occupancy_grid(combined_slice, header, esdf_slice_height_));
  }
  if (pub_combined_occ_grid_->get_subscription_count() > 0u) {
    pub_combined_occ_grid_->publish(
        slice_to_occupancy_grid(combined_slice, header, esdf_slice_height_));
  }
  if (pub_combined_esdf_pc_->get_subscription_count() > 0u) {
    pub_combined_esdf_pc_->publish(
        slice_to_pointcloud2(combined_slice, header, esdf_slice_height_));
  }
  if (pub_esdf_slice_bounds_->get_subscription_count() > 0u) {
    pub_esdf_slice_bounds_->publish(slice_bounds_to_marker(
        combined_slice, esdf_slice_min_height_, esdf_slice_max_height_, header));
  }
  if (need_dyn_layer) {
    pub_dynamic_occ_layer_->publish(dynamic_voxels_to_layer(
        dyn_pts, voxel_size_, block_size_from_voxel_size(voxel_size_), header));
  }
  if (pub_dynamic_slice_->get_subscription_count() > 0u) {
    if (dyn_pts.empty()) {
      qublox_msgs::msg::DistanceMapSlice empty_slice{};
      empty_slice.header = header;
      empty_slice.resolution = voxel_size_;
      empty_slice.unknown_value = kEsdfUnknownDistance;
      pub_dynamic_slice_->publish(empty_slice);
    } else {
      pub_dynamic_slice_->publish(slice_to_ros(combined_slice, header, esdf_slice_height_));
    }
  }
  if (pub_dynamic_occ_grid_->get_subscription_count() > 0u && !dyn_pts.empty()) {
    pub_dynamic_occ_grid_->publish(
        slice_to_occupancy_grid(combined_slice, header, esdf_slice_height_));
  }
  if (pub_dynamic_esdf_pc_->get_subscription_count() > 0u) {
    sensor_msgs::msg::PointCloud2 dyn_pc{};
    dyn_pc.header = header;
    dyn_pc.height = 1u;
    dyn_pc.width = static_cast<uint32_t>(dyn_pts.size());
    dyn_pc.is_bigendian = false;
    dyn_pc.is_dense = true;
    dyn_pc.point_step = 16u;
    dyn_pc.row_step = dyn_pc.point_step * dyn_pc.width;
    dyn_pc.fields.resize(4);
    const char* fnames[4] = {"x", "y", "z", "intensity"};
    for (uint32_t fi = 0; fi < 4u; ++fi) {
      dyn_pc.fields[fi].name = fnames[fi];
      dyn_pc.fields[fi].offset = fi * 4u;
      dyn_pc.fields[fi].datatype = sensor_msgs::msg::PointField::FLOAT32;
      dyn_pc.fields[fi].count = 1u;
    }
    dyn_pc.data.resize(static_cast<size_t>(dyn_pc.row_step));
    for (size_t i = 0; i < dyn_pts.size(); ++i) {
      const float vals[4] = {dyn_pts[i].x, dyn_pts[i].y, esdf_slice_height_, 0.0f};
      std::memcpy(dyn_pc.data.data() + i * 16u, vals, 16u);
    }
    pub_dynamic_esdf_pc_->publish(dyn_pc);
  }
}

void QubloxNode::on_mesh_timer() {
  std::vector<gpu::MeshBlockData> dirty_blocks;
  io::TriangleMesh full_mesh{};
  bool new_sub = false;
  bool emit_marker = false;

  {
    std::lock_guard<std::mutex> lock(gpu_mutex_);
    if (integrated_frames_ == 0 || mapper_->allocated_block_count() == 0u) {
      return;
    }

    const size_t mesh_subs = pub_mesh_->get_subscription_count();
    new_sub = (mesh_subs > last_mesh_sub_count_);
    last_mesh_sub_count_ = mesh_subs;

    std::vector<uint32_t> target_slots;
    if (new_sub) {
      RCLCPP_INFO(get_logger(), "Got a new mesh subscriber, sending entire map.");
      mapper_->consume_mesh_dirty_slots();
      target_slots = mapper_->collect_active_slots();
    } else {
      target_slots = mapper_->consume_mesh_dirty_slots();
    }
    if (target_slots.empty()) {
      return;
    }

    const auto stats = mesh_ext_->extract_blocks_incremental(*mapper_, target_slots, dirty_blocks);
    if (stats.active_blocks == 0u) {
      return;
    }

    if (pub_mesh_marker_->get_subscription_count() > 0u) {
      mesh_ext_->extract_mesh(*mapper_, full_mesh);
      emit_marker = !full_mesh.vertices.empty();
    }
  }

  // Serialize and publish outside gpu_mutex_!
  std_msgs::msg::Header header{};
  header.stamp = this->now();
  header.frame_id = global_frame_;

  // Skip never-meshed empty blocks (e.g. pure free-space blocks) to avoid flooding DDS
  // while still sending an empty MeshBlock once when a previously populated block clears.
  std::vector<gpu::MeshBlockData> publish_blocks;
  publish_blocks.reserve(dirty_blocks.size());
  if (new_sub) {
    published_mesh_blocks_.clear();
  }
  for (auto& blk : dirty_blocks) {
    const uint64_t key =
        (static_cast<uint64_t>(static_cast<uint32_t>(blk.block_index.x + 1048576)) << 42u) |
        (static_cast<uint64_t>(static_cast<uint32_t>(blk.block_index.y + 1048576)) << 21u) |
        static_cast<uint64_t>(static_cast<uint32_t>(blk.block_index.z + 1048576));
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
