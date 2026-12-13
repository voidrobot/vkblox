#pragma once

#include "qublox/core/types.hpp"
#include "qublox/gpu/vk_esdf_mesh.hpp"
#include "qublox/io/ply_writer.hpp"
#include "qublox/map/layer.hpp"
#include "qublox/sensors/camera.hpp"
#include "qublox/sensors/image.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <qublox_msgs/msg/distance_map_slice.hpp>
#include <qublox_msgs/msg/mesh.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <visualization_msgs/msg/marker.hpp>

#include <vector>

namespace qublox::ros {

bool depth_image_from_ros(const sensor_msgs::msg::Image& msg, DepthImage& out);
bool color_image_from_ros(const sensor_msgs::msg::Image& msg, ColorImage& out);
bool mask_image_from_ros(const sensor_msgs::msg::Image& msg, MaskImage& out);
Camera camera_from_ros(const sensor_msgs::msg::CameraInfo& msg);
Transform transform_from_ros(const geometry_msgs::msg::TransformStamped& msg);

qublox_msgs::msg::DistanceMapSlice slice_to_ros(
    const EsdfSlice2D& slice,
    const std_msgs::msg::Header& header,
    float slice_height_m = 0.0f);

nav_msgs::msg::OccupancyGrid slice_to_occupancy_grid(
    const EsdfSlice2D& slice,
    const std_msgs::msg::Header& header,
    float slice_height_m = 0.0f,
    float max_cost_distance_m = 1.0f);

qublox_msgs::msg::Mesh mesh_to_ros(
    const io::TriangleMesh& mesh,
    const std_msgs::msg::Header& header,
    float block_size_m);

// Converts per-block incremental meshes into qublox_msgs/Mesh (clear=false by default).
qublox_msgs::msg::Mesh mesh_blocks_to_ros(
    const std::vector<gpu::MeshBlockData>& blocks,
    const std_msgs::msg::Header& header,
    float block_size_m,
    bool clear = false);

visualization_msgs::msg::Marker mesh_to_marker(
    const io::TriangleMesh& mesh,
    const std_msgs::msg::Header& header);

}  // namespace qublox::ros
