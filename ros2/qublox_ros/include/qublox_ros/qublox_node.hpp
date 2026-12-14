#pragma once

#include "qublox/gpu/vk_dynamic_mapper.hpp"
#include "qublox/gpu/vk_esdf_mesh.hpp"
#include "qublox/gpu/vk_tsdf_mapper.hpp"
#include "qublox/vulkan/vk_context.hpp"
#include "qublox_ros_common/conversions.hpp"

#include <nav_msgs/msg/occupancy_grid.hpp>
#include <qublox_msgs/msg/distance_map_slice.hpp>
#include <qublox_msgs/msg/mesh.hpp>
#include <qublox_msgs/msg/voxel_block_layer.hpp>
#include <qublox_msgs/srv/file_path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <visualization_msgs/msg/marker.hpp>

#include <chrono>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>

namespace qublox::ros {

class QubloxNode : public rclcpp::Node {
 public:
  explicit QubloxNode(const rclcpp::NodeOptions& options = rclcpp::NodeOptions());
  ~QubloxNode() override = default;

 private:
  struct TimedDepth {
    rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
    std::string frame_id;
    std::shared_ptr<DepthImage> image;
  };
  struct TimedColor {
    rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
    std::string frame_id;
    std::shared_ptr<ColorImage> image;
  };
  struct TimedMask {
    rclcpp::Time stamp{0, 0, RCL_ROS_TIME};
    std::shared_ptr<MaskImage> image;
  };

  void on_camera_info(const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg);
  void on_color_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void on_mask_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void on_depth_image(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
  void on_process_queues_timer();

  std::shared_ptr<const MaskImage> find_matching_mask_locked(const rclcpp::Time& stamp) const;
  std::shared_ptr<const DepthImage> find_matching_depth_locked(const rclcpp::Time& stamp) const;

  void on_esdf_timer();
  void on_mesh_timer();
  void on_save_ply(
      const std::shared_ptr<qublox_msgs::srv::FilePath::Request> req,
      std::shared_ptr<qublox_msgs::srv::FilePath::Response> res);

  // Parameters (aligned with upstream isaac_ros_nvblox node_params.hpp & nvblox_base.yaml)
  std::string global_frame_ = "odom";
  std::string mapping_type_ = "static_tsdf";  // "static_tsdf" or "dynamic"
  std::string esdf_mode_ = "2d";              // "2d" or "3d"
  float voxel_size_ = 0.05f;
  float max_integration_distance_m_ = 5.0f;
  float esdf_slice_min_height_ = 0.0f;
  float esdf_slice_max_height_ = 1.0f;
  float esdf_slice_height_ = 0.5f;
  float esdf_integrator_min_weight_ = 0.1f;
  float esdf_integrator_max_site_distance_vox_ = 2.0f;
  float mesh_integrator_min_weight_ = 0.1f;
  float integrate_color_rate_hz_ = 5.0f;
  float update_esdf_rate_hz_ = 10.0f;
  float update_mesh_rate_hz_ = 5.0f;
  float decay_radius_m_ = 15.0f;
  int max_age_frames_ = 0;
  int max_input_queue_length_ = 10;
  std::string input_qos_ = "DEFAULT";
  rclcpp::Time last_color_integ_stamp_{0, 0, RCL_ROS_TIME};
  bool has_last_color_integ_stamp_ = false;

  // Vulkan core components (protected by gpu_mutex_)
  std::mutex gpu_mutex_;
  std::unique_ptr<vk::VulkanContext> vk_ctx_;
  std::unique_ptr<gpu::VulkanTsdfMapper> mapper_;
  std::unique_ptr<gpu::VulkanEsdfIntegrator> esdf_int_;
  std::unique_ptr<gpu::VulkanMeshExtractor> mesh_ext_;
  std::unique_ptr<gpu::VulkanDynamicLayer> dyn_layer_;
  uint64_t integrated_frames_ = 0;

  // Cached sensor state & bounded timestamped queues (protected by sensor_mutex_)
  std::mutex sensor_mutex_;
  std::optional<Camera> latest_camera_;
  std::deque<TimedDepth> depth_queue_;
  std::deque<TimedColor> color_queue_;
  std::deque<TimedMask> mask_queue_;
  std::deque<TimedDepth> recent_depths_;  // For matching color frames to same-timestamp depth

  // ROS 2 interfaces
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;

  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr sub_cam_info_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_depth_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_color_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_mask_;

  rclcpp::Publisher<qublox_msgs::msg::DistanceMapSlice>::SharedPtr pub_static_slice_;
  rclcpp::Publisher<qublox_msgs::msg::DistanceMapSlice>::SharedPtr pub_combined_slice_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_esdf_grid_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_static_esdf_pc_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_dynamic_esdf_pc_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_combined_esdf_pc_;
  rclcpp::Publisher<qublox_msgs::msg::VoxelBlockLayer>::SharedPtr pub_dynamic_occ_layer_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_depth_overlay_;
  rclcpp::Publisher<qublox_msgs::msg::Mesh>::SharedPtr pub_mesh_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr pub_mesh_marker_;
  // Tier 2 subscriber-gated debug/auxiliary publishers (upstream nvblox parity)
  rclcpp::Publisher<qublox_msgs::msg::VoxelBlockLayer>::SharedPtr pub_color_layer_;
  rclcpp::Publisher<qublox_msgs::msg::VoxelBlockLayer>::SharedPtr pub_tsdf_layer_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr pub_esdf_slice_bounds_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_back_projected_depth_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr pub_dynamic_points_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_color_overlay_;
  rclcpp::Publisher<qublox_msgs::msg::DistanceMapSlice>::SharedPtr pub_dynamic_slice_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_static_occ_grid_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_dynamic_occ_grid_;
  rclcpp::Publisher<nav_msgs::msg::OccupancyGrid>::SharedPtr pub_combined_occ_grid_;

  rclcpp::CallbackGroup::SharedPtr cb_group_sensor_;
  rclcpp::CallbackGroup::SharedPtr cb_group_process_;
  rclcpp::CallbackGroup::SharedPtr cb_group_esdf_;
  rclcpp::CallbackGroup::SharedPtr cb_group_mesh_;
  size_t last_mesh_sub_count_ = 0u;
  std::unordered_set<uint64_t> published_mesh_blocks_;

  rclcpp::Service<qublox_msgs::srv::FilePath>::SharedPtr srv_save_ply_;
  rclcpp::TimerBase::SharedPtr timer_process_queues_;
  rclcpp::TimerBase::SharedPtr timer_esdf_;
  rclcpp::TimerBase::SharedPtr timer_mesh_;
};

}  // namespace qublox::ros
