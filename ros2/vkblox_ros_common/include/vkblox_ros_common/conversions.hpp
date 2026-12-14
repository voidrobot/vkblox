// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "vkblox/core/types.hpp"
#include "vkblox/gpu/vk_esdf_mesh.hpp"
#include "vkblox/io/ply_writer.hpp"
#include "vkblox/map/layer.hpp"
#include "vkblox/sensors/camera.hpp"
#include "vkblox/sensors/image.hpp"

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/occupancy_grid.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>
#include <visualization_msgs/msg/marker.hpp>
#include <vkblox_msgs/msg/distance_map_slice.hpp>
#include <vkblox_msgs/msg/mesh.hpp>
#include <vkblox_msgs/msg/voxel_block_layer.hpp>

#include <vector>

namespace vkblox::ros {

bool depth_image_from_ros(const sensor_msgs::msg::Image& msg, DepthImage& out);
bool color_image_from_ros(const sensor_msgs::msg::Image& msg, ColorImage& out);
bool mask_image_from_ros(const sensor_msgs::msg::Image& msg, MaskImage& out);
bool pointcloud2_to_xyz(const sensor_msgs::msg::PointCloud2& msg, std::vector<Vec3f>& out_points);
Camera camera_from_ros(const sensor_msgs::msg::CameraInfo& msg);
Transform transform_from_ros(const geometry_msgs::msg::TransformStamped& msg);

vkblox_msgs::msg::DistanceMapSlice slice_to_ros(const EsdfSlice2D& slice,
                                                const std_msgs::msg::Header& header,
                                                float slice_height_m = 0.0f,
                                                float unknown_value = kEsdfUnknownDistance);

nav_msgs::msg::OccupancyGrid slice_to_occupancy_grid(const EsdfSlice2D& slice,
                                                     const std_msgs::msg::Header& header,
                                                     float slice_height_m = 0.0f,
                                                     float max_cost_distance_m = 1.0f,
                                                     float unknown_value = kEsdfUnknownDistance);

vkblox_msgs::msg::Mesh mesh_to_ros(const io::TriangleMesh& mesh,
                                   const std_msgs::msg::Header& header, float block_size_m);

// Converts per-block incremental meshes into vkblox_msgs/Mesh (clear=false by default).
vkblox_msgs::msg::Mesh mesh_blocks_to_ros(const std::vector<gpu::MeshBlockData>& blocks,
                                          const std_msgs::msg::Header& header, float block_size_m,
                                          bool clear = false);

visualization_msgs::msg::Marker mesh_to_marker(const io::TriangleMesh& mesh,
                                               const std_msgs::msg::Header& header);

sensor_msgs::msg::PointCloud2 slice_to_pointcloud2(const EsdfSlice2D& slice,
                                                   const std_msgs::msg::Header& header,
                                                   float slice_height_m = 0.25f,
                                                   float unknown_value = kEsdfUnknownDistance);

sensor_msgs::msg::PointCloud2 dynamic_points_to_esdf_pointcloud2(
    const std::vector<Vec3f>& points, const std_msgs::msg::Header& header,
    float slice_height_m = 0.09f);

vkblox_msgs::msg::VoxelBlockLayer dynamic_voxels_to_layer(const std::vector<Vec3f>& points,
                                                          float voxel_size_m, float block_size_m,
                                                          const std_msgs::msg::Header& header);

sensor_msgs::msg::Image depth_mask_overlay_to_ros(const DepthImage& depth, const MaskImage* mask,
                                                  const std_msgs::msg::Header& header,
                                                  float max_depth_m = 20.0f);

sensor_msgs::msg::Image color_mask_overlay_to_ros(const ColorImage& color, const MaskImage* mask,
                                                  const std_msgs::msg::Header& header);

sensor_msgs::msg::PointCloud2 depth_to_pointcloud2(
    const DepthImage& depth, const Camera& cam, const Transform& T_L_C,
    const std_msgs::msg::Header& header, float min_depth_m, float max_depth_m, uint32_t stride = 4u,
    const MaskImage* mask = nullptr, bool only_masked = false);

visualization_msgs::msg::Marker slice_bounds_to_marker(const EsdfSlice2D& slice, float min_z_m,
                                                       float max_z_m,
                                                       const std_msgs::msg::Header& header);

vkblox_msgs::msg::VoxelBlockLayer mesh_blocks_to_voxel_layer(
    const std::vector<gpu::MeshBlockData>& blocks, float voxel_size_m, float block_size_m,
    const std_msgs::msg::Header& header, bool use_vertex_color = true);

}  // namespace vkblox::ros
