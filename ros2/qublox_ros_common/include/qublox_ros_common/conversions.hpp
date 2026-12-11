#pragma once

#include "qublox/core/types.hpp"
#include "qublox/io/ply_writer.hpp"
#include "qublox/map/layer.hpp"
#include "qublox/sensors/camera.hpp"
#include "qublox/sensors/image.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <qublox_msgs/msg/distance_map_slice.hpp>
#include <qublox_msgs/msg/mesh.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>
#include <visualization_msgs/msg/marker.hpp>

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

qublox_msgs::msg::Mesh mesh_to_ros(
    const io::TriangleMesh& mesh,
    const std_msgs::msg::Header& header,
    float block_size_m);

visualization_msgs::msg::Marker mesh_to_marker(
    const io::TriangleMesh& mesh,
    const std_msgs::msg::Header& header);

}  // namespace qublox::ros
