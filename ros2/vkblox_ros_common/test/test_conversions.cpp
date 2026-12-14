// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox_ros_common/conversions.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>

namespace {

TEST(VkbloxConversions, DepthImage32FC1And16UC1AndInvalid) {
  // 1. 32FC1 2x2 (tests multi-row y*step and y*w indexing + negative/NaN/Inf/zero)
  sensor_msgs::msg::Image msg{};
  msg.width = 2;
  msg.height = 2;
  msg.encoding = "32FC1";
  msg.step = 2 * sizeof(float);
  msg.data.resize(msg.step * 2);
  const float vals[4] = {1.5f, -0.2f, std::numeric_limits<float>::quiet_NaN(), 3.25f};
  std::memcpy(msg.data.data(), vals, sizeof(vals));

  vkblox::DepthImage depth{};
  ASSERT_TRUE(vkblox::ros::depth_image_from_ros(msg, depth));
  EXPECT_EQ(depth.width, 2);
  EXPECT_EQ(depth.height, 2);
  ASSERT_EQ(depth.data.size(), 4u);
  EXPECT_FLOAT_EQ(depth.at(0, 0), 1.5f);
  EXPECT_FLOAT_EQ(depth.at(1, 0), 0.0f);
  EXPECT_FLOAT_EQ(depth.at(0, 1), 0.0f);
  EXPECT_FLOAT_EQ(depth.at(1, 1), 3.25f);

  // Also test +Inf -> 0.0f
  const float inf_vals[4] = {std::numeric_limits<float>::infinity(), 0.0f, 0.5f, 2.0f};
  std::memcpy(msg.data.data(), inf_vals, sizeof(inf_vals));
  ASSERT_TRUE(vkblox::ros::depth_image_from_ros(msg, depth));
  EXPECT_FLOAT_EQ(depth.at(0, 0), 0.0f);
  EXPECT_FLOAT_EQ(depth.at(1, 0), 0.0f);
  EXPECT_FLOAT_EQ(depth.at(0, 1), 0.5f);
  EXPECT_FLOAT_EQ(depth.at(1, 1), 2.0f);

  // 2. 16UC1 2x2 (mm -> m, 0 and 65535 -> 0.0f)
  sensor_msgs::msg::Image msg16{};
  msg16.width = 2;
  msg16.height = 2;
  msg16.encoding = "16UC1";
  msg16.step = 2 * sizeof(uint16_t);
  msg16.data.resize(msg16.step * 2);
  const uint16_t raw16[4] = {0u, 2500u, 65535u, 4200u};
  std::memcpy(msg16.data.data(), raw16, sizeof(raw16));

  ASSERT_TRUE(vkblox::ros::depth_image_from_ros(msg16, depth));
  EXPECT_FLOAT_EQ(depth.at(0, 0), 0.0f);
  EXPECT_NEAR(depth.at(1, 0), 2.5f, 1e-5f);
  EXPECT_FLOAT_EQ(depth.at(0, 1), 0.0f);
  EXPECT_NEAR(depth.at(1, 1), 4.2f, 1e-5f);

  // 3. Unsupported encoding, zero width, zero height
  msg.encoding = "rgb8";
  EXPECT_FALSE(vkblox::ros::depth_image_from_ros(msg, depth));
  msg.encoding = "32FC1";
  msg.width = 0;
  EXPECT_FALSE(vkblox::ros::depth_image_from_ros(msg, depth));
  msg.width = 2;
  msg.height = 0;
  EXPECT_FALSE(vkblox::ros::depth_image_from_ros(msg, depth));
}

TEST(VkbloxConversions, ColorAndMaskEncodingsMultiRow) {
  vkblox::ColorImage col{};
  uint8_t r = 0, g = 0, b = 0, a = 0;

  // RGB8 2x2
  sensor_msgs::msg::Image rgb{};
  rgb.width = 2;
  rgb.height = 2;
  rgb.encoding = "rgb8";
  rgb.step = 6;
  rgb.data = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  ASSERT_TRUE(vkblox::ros::color_image_from_ros(rgb, col));
  ASSERT_EQ(col.data.size(), 4u);
  vkblox::unpack_rgba8(col.at(1, 1), r, g, b, a);
  EXPECT_EQ(r, 100u);
  EXPECT_EQ(g, 110u);
  EXPECT_EQ(b, 120u);
  EXPECT_EQ(a, 255u);

  // RGBA8 2x2
  sensor_msgs::msg::Image rgba{};
  rgba.width = 2;
  rgba.height = 2;
  rgba.encoding = "rgba8";
  rgba.step = 8;
  rgba.data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 200};
  ASSERT_TRUE(vkblox::ros::color_image_from_ros(rgba, col));
  vkblox::unpack_rgba8(col.at(1, 1), r, g, b, a);
  EXPECT_EQ(r, 13u);
  EXPECT_EQ(g, 14u);
  EXPECT_EQ(b, 15u);
  EXPECT_EQ(a, 200u);

  // BGR8 2x2 -> RGBA8
  sensor_msgs::msg::Image bgr{};
  bgr.width = 2;
  bgr.height = 2;
  bgr.encoding = "bgr8";
  bgr.step = 6;
  bgr.data = {30, 20, 10, 60, 50, 40, 90, 80, 70, 120, 110, 100};
  ASSERT_TRUE(vkblox::ros::color_image_from_ros(bgr, col));
  vkblox::unpack_rgba8(col.at(0, 0), r, g, b, a);
  EXPECT_EQ(r, 10u);
  EXPECT_EQ(g, 20u);
  EXPECT_EQ(b, 30u);
  EXPECT_EQ(a, 255u);
  vkblox::unpack_rgba8(col.at(1, 1), r, g, b, a);
  EXPECT_EQ(r, 100u);
  EXPECT_EQ(g, 110u);
  EXPECT_EQ(b, 120u);
  EXPECT_EQ(a, 255u);

  // BGRA8 2x2 -> RGBA8
  sensor_msgs::msg::Image bgra{};
  bgra.width = 2;
  bgra.height = 2;
  bgra.encoding = "bgra8";
  bgra.step = 8;
  bgra.data = {50, 40, 30, 128, 1, 2, 3, 4, 5, 6, 7, 8, 90, 80, 70, 64};
  ASSERT_TRUE(vkblox::ros::color_image_from_ros(bgra, col));
  vkblox::unpack_rgba8(col.at(1, 1), r, g, b, a);
  EXPECT_EQ(r, 70u);
  EXPECT_EQ(g, 80u);
  EXPECT_EQ(b, 90u);
  EXPECT_EQ(a, 64u);

  // Invalid color dims / encoding
  bgra.encoding = "mono8";
  EXPECT_FALSE(vkblox::ros::color_image_from_ros(bgra, col));
  bgra.encoding = "bgra8";
  bgra.width = 0;
  EXPECT_FALSE(vkblox::ros::color_image_from_ros(bgra, col));
  bgra.width = 2;
  bgra.height = 0;
  EXPECT_FALSE(vkblox::ros::color_image_from_ros(bgra, col));

  // Mask mono8 2x2 + invalid dims
  sensor_msgs::msg::Image mask_msg{};
  mask_msg.width = 2;
  mask_msg.height = 2;
  mask_msg.encoding = "mono8";
  mask_msg.step = 2;
  mask_msg.data = {0u, 255u, 128u, 64u};
  vkblox::MaskImage mask{};
  ASSERT_TRUE(vkblox::ros::mask_image_from_ros(mask_msg, mask));
  ASSERT_EQ(mask.data.size(), 4u);
  EXPECT_EQ(mask.at(0, 0), 0u);
  EXPECT_EQ(mask.at(1, 0), 255u);
  EXPECT_EQ(mask.at(0, 1), 128u);
  EXPECT_EQ(mask.at(1, 1), 64u);

  mask_msg.width = 0;
  EXPECT_FALSE(vkblox::ros::mask_image_from_ros(mask_msg, mask));
  mask_msg.width = 2;
  mask_msg.height = 0;
  EXPECT_FALSE(vkblox::ros::mask_image_from_ros(mask_msg, mask));
}

TEST(VkbloxConversions, MeshBlockSingleAndMarkerAndSlice) {
  std_msgs::msg::Header hdr{};
  hdr.frame_id = "odom";

  vkblox::EsdfSlice2D slice{};
  slice.min_x = -1.0f;
  slice.min_y = -2.0f;
  slice.voxel_size = 0.05f;
  slice.width = 2;
  slice.height = 1;
  slice.distances = {0.0f, 0.5f};

  const auto slice_msg = vkblox::ros::slice_to_ros(slice, hdr, 0.4f);
  EXPECT_EQ(slice_msg.width, 2u);
  EXPECT_EQ(slice_msg.height, 1u);
  EXPECT_DOUBLE_EQ(slice_msg.origin.x, -1.0);
  EXPECT_DOUBLE_EQ(slice_msg.origin.y, -2.0);
  EXPECT_NEAR(slice_msg.origin.z, 0.4, 1e-6);
  EXPECT_FLOAT_EQ(slice_msg.unknown_value, vkblox::kEsdfUnknownDistance);

  // Non-zero, non-255 colors so /255.0f vs *255.0f mutants are killed
  vkblox::gpu::MeshBlockData b0{};
  b0.block_index = {1, 2, 3};
  b0.mesh.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  b0.mesh.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
  b0.mesh.rgba_colors = {vkblox::pack_rgba8(102, 153, 51, 204),
                         vkblox::pack_rgba8(51, 102, 153, 255),
                         vkblox::pack_rgba8(204, 51, 102, 128)};

  // 1. mesh_blocks_to_ros
  const auto blocks_msg = vkblox::ros::mesh_blocks_to_ros({b0}, hdr, 0.4f, false);
  EXPECT_FALSE(blocks_msg.clear);
  ASSERT_EQ(blocks_msg.block_indices.size(), 1u);
  EXPECT_EQ(blocks_msg.block_indices[0].x, 1);
  EXPECT_EQ(blocks_msg.block_indices[0].y, 2);
  EXPECT_EQ(blocks_msg.block_indices[0].z, 3);
  ASSERT_EQ(blocks_msg.blocks.size(), 1u);
  ASSERT_EQ(blocks_msg.blocks[0].colors.size(), 3u);
  EXPECT_NEAR(blocks_msg.blocks[0].colors[0].r, 102.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(blocks_msg.blocks[0].colors[0].g, 153.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(blocks_msg.blocks[0].colors[0].b, 51.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(blocks_msg.blocks[0].colors[0].a, 204.0f / 255.0f, 1e-4f);

  // 2. mesh_to_ros
  const auto full_msg = vkblox::ros::mesh_to_ros(b0.mesh, hdr, 0.4f);
  EXPECT_TRUE(full_msg.clear);
  ASSERT_EQ(full_msg.blocks.size(), 1u);
  ASSERT_EQ(full_msg.blocks[0].colors.size(), 3u);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].r, 102.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].g, 153.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].b, 51.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].a, 204.0f / 255.0f, 1e-4f);

  // 3. mesh_to_marker
  const auto marker = vkblox::ros::mesh_to_marker(b0.mesh, hdr);
  ASSERT_EQ(marker.points.size(), 3u);
  ASSERT_EQ(marker.colors.size(), 3u);
  EXPECT_NEAR(marker.colors[0].r, 102.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(marker.colors[0].g, 153.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(marker.colors[0].b, 51.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(marker.colors[0].a, 204.0f / 255.0f, 1e-4f);
}

TEST(VkbloxConversions, BinaryOccupancyPointCloudAndVoxelBlocks) {
  std_msgs::msg::Header hdr{};
  hdr.frame_id = "odom";

  // 1. Binary OccupancyGrid + origin.z == 0.0 + Optimistic unknown_value (+1000.0)
  vkblox::EsdfSlice2D slice{};
  slice.min_x = 0.0f;
  slice.min_y = 0.0f;
  slice.voxel_size = 0.05f;
  slice.width = 4;
  slice.height = 1;
  slice.distances = {-0.05f, 0.0f, 0.25f, vkblox::kEsdfUnknownDistanceOptimistic};
  const auto grid = vkblox::ros::slice_to_occupancy_grid(slice, hdr, 0.25f, 1.0f,
                                                         vkblox::kEsdfUnknownDistanceOptimistic);
  ASSERT_EQ(grid.data.size(), 4u);
  EXPECT_DOUBLE_EQ(grid.info.origin.position.z, 0.0);
  EXPECT_EQ(grid.data[0], 100);
  EXPECT_EQ(grid.data[1], 100);
  EXPECT_EQ(grid.data[2], 0);
  EXPECT_EQ(grid.data[3], -1);

  // 2. pointcloud2_to_xyz skips NaN and parses valid FLOAT32 XYZ
  sensor_msgs::msg::PointCloud2 pc{};
  pc.width = 2;
  pc.height = 1;
  pc.point_step = 12;
  pc.row_step = 24;
  const char* names[3] = {"x", "y", "z"};
  pc.fields.resize(3);
  for (uint32_t i = 0; i < 3; ++i) {
    pc.fields[i].name = names[i];
    pc.fields[i].offset = i * 4u;
    pc.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    pc.fields[i].count = 1;
  }
  const float raw[6] = {1.5f, -2.0f, 0.5f, std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f};
  pc.data.resize(sizeof(raw));
  std::memcpy(pc.data.data(), raw, sizeof(raw));
  std::vector<vkblox::Vec3f> pts;
  ASSERT_TRUE(vkblox::ros::pointcloud2_to_xyz(pc, pts));
  ASSERT_EQ(pts.size(), 1u);
  EXPECT_FLOAT_EQ(pts[0].x, 1.5f);
  EXPECT_FLOAT_EQ(pts[0].y, -2.0f);
  EXPECT_FLOAT_EQ(pts[0].z, 0.5f);

  // 3. dynamic_voxels_to_layer groups points by 0.4m block Index3D and sets layer_type == 2
  const std::vector<vkblox::Vec3f> dyn_pts = {
      {0.1f, 0.1f, 0.1f}, {0.2f, 0.2f, 0.2f}, {1.0f, 0.1f, 0.1f}};
  const auto layer = vkblox::ros::dynamic_voxels_to_layer(dyn_pts, 0.05f, 0.4f, hdr);
  EXPECT_EQ(layer.layer_type, 2);
  EXPECT_EQ(layer.block_indices.size(), 2u);
  EXPECT_EQ(layer.blocks.size(), 2u);

  // 4. Welded TriangleMesh indices preserved in MeshBlock::triangles
  vkblox::io::TriangleMesh welded{};
  welded.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
  welded.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
  welded.rgba_colors = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  welded.indices = {0, 1, 2, 1, 3, 2};
  const auto wmsg = vkblox::ros::mesh_to_ros(welded, hdr, 0.4f);
  ASSERT_EQ(wmsg.blocks.size(), 1u);
  EXPECT_EQ(wmsg.blocks[0].vertices.size(), 4u);
  ASSERT_EQ(wmsg.blocks[0].triangles.size(), 6u);
  EXPECT_EQ(wmsg.blocks[0].triangles[4], 3);
}

TEST(VkbloxConversions, PointCloudsOverlaysAndVoxelLayers) {
  std_msgs::msg::Header hdr{};
  hdr.frame_id = "odom";

  // 1. slice_to_pointcloud2 skips unknown_value and emits XYZI for observed cells
  vkblox::EsdfSlice2D slice{};
  slice.min_x = 1.0f;
  slice.min_y = 2.0f;
  slice.voxel_size = 0.5f;
  slice.width = 2;
  slice.height = 2;
  slice.distances = {0.0f, vkblox::kEsdfUnknownDistanceOptimistic, 0.75f, -0.1f};
  const auto spc =
      vkblox::ros::slice_to_pointcloud2(slice, hdr, 0.25f, vkblox::kEsdfUnknownDistanceOptimistic);
  EXPECT_EQ(spc.width, 3u);
  EXPECT_EQ(spc.height, 1u);
  EXPECT_EQ(spc.fields.size(), 4u);
  float x0 = 0.0f, y0 = 0.0f, z0 = 0.0f, i0 = 0.0f;
  std::memcpy(&x0, spc.data.data() + 0, 4);
  std::memcpy(&y0, spc.data.data() + 4, 4);
  std::memcpy(&z0, spc.data.data() + 8, 4);
  std::memcpy(&i0, spc.data.data() + 12, 4);
  EXPECT_NEAR(x0, 1.25f, 1e-4f);
  EXPECT_NEAR(y0, 2.25f, 1e-4f);
  EXPECT_NEAR(z0, 0.25f, 1e-4f);
  EXPECT_NEAR(i0, 0.0f, 1e-4f);

  // 2. depth_to_pointcloud2 with valid, out-of-range, NaN, and mask filtering
  vkblox::DepthImage depth(4, 2, 2.0f);
  depth.at(0, 0) = 0.05f;                                    // below min_depth (0.1)
  depth.at(1, 0) = 10.0f;                                    // above max_depth (5.0)
  depth.at(2, 0) = std::numeric_limits<float>::quiet_NaN();  // NaN
  vkblox::MaskImage mask(4, 2, 0u);
  mask.at(3, 0) = 255u;
  mask.at(1, 1) = 255u;
  vkblox::Camera cam{100.0f, 100.0f, 2.0f, 1.0f, 4, 2};
  const auto pc_all = vkblox::ros::depth_to_pointcloud2(depth, cam, vkblox::Transform::identity(),
                                                        hdr, 0.1f, 5.0f, 1u, &mask, false);
  EXPECT_EQ(pc_all.width, 5u);
  const auto pc_masked = vkblox::ros::depth_to_pointcloud2(
      depth, cam, vkblox::Transform::identity(), hdr, 0.1f, 5.0f, 1u, &mask, true);
  EXPECT_EQ(pc_masked.width, 2u);

  // 3. depth_mask_overlay_to_ros & color_mask_overlay_to_ros
  const auto dov = vkblox::ros::depth_mask_overlay_to_ros(depth, &mask, hdr, 5.0f);
  EXPECT_EQ(dov.encoding, "rgb8");
  EXPECT_EQ(dov.width, 4u);
  EXPECT_EQ(dov.height, 2u);
  // Masked pixel (3,0) must have high red channel
  EXPECT_GT(dov.data[3 * 3 + 0], 150u);

  vkblox::ColorImage color(4, 2, vkblox::pack_rgba8(40, 80, 120, 255));
  const auto cov = vkblox::ros::color_mask_overlay_to_ros(color, &mask, hdr);
  EXPECT_EQ(cov.encoding, "rgb8");
  EXPECT_EQ(cov.width, 4u);
  EXPECT_EQ(cov.height, 2u);
  // Unmasked pixel (0,0) preserves original RGB; masked pixel (3,0) is red-tinted
  EXPECT_EQ(cov.data[0], 40u);
  EXPECT_EQ(cov.data[1], 80u);
  EXPECT_EQ(cov.data[2], 120u);
  EXPECT_GT(cov.data[3 * 3 + 0], cov.data[0]);

  // 4. mesh_blocks_to_voxel_layer (color vs tsdf mode)
  vkblox::gpu::MeshBlockData blk{};
  blk.block_index = {1, 2, 0};
  blk.mesh.vertices = {{0.45f, 0.85f, 0.05f}, {0.46f, 0.86f, 0.05f}, {0.55f, 0.85f, 0.05f}};
  blk.mesh.rgba_colors = {0xFF336699u, 0xFF336699u, 0xFF112233u};
  const auto vcolor = vkblox::ros::mesh_blocks_to_voxel_layer({blk}, 0.05f, 0.4f, hdr, true);
  ASSERT_EQ(vcolor.blocks.size(), 1u);
  EXPECT_GE(vcolor.blocks[0].centers.size(), 2u);
  EXPECT_NEAR(vcolor.blocks[0].colors[0].r, 0x99 / 255.0f, 1e-3f);
  EXPECT_NEAR(vcolor.blocks[0].colors[0].g, 0x66 / 255.0f, 1e-3f);
  EXPECT_NEAR(vcolor.blocks[0].colors[0].b, 0x33 / 255.0f, 1e-3f);
  const auto vtsdf = vkblox::ros::mesh_blocks_to_voxel_layer({blk}, 0.05f, 0.4f, hdr, false);
  ASSERT_EQ(vtsdf.blocks.size(), 1u);
  EXPECT_NEAR(vtsdf.blocks[0].colors[0].r, 0.2f, 1e-3f);
  EXPECT_NEAR(vtsdf.blocks[0].colors[0].g, 0.8f, 1e-3f);
  EXPECT_NEAR(vtsdf.blocks[0].colors[0].b, 0.9f, 1e-3f);

  // 5. slice_bounds_to_marker (upstream nvblox TRIANGLE_LIST: 2 planes = 12 vertices) &
  // dynamic_points_to_esdf_pointcloud2
  const auto bmk = vkblox::ros::slice_bounds_to_marker(slice, 0.0f, 1.0f, hdr);
  EXPECT_EQ(bmk.type, visualization_msgs::msg::Marker::TRIANGLE_LIST);
  EXPECT_EQ(bmk.points.size(), 12u);
  const auto dpc =
      vkblox::ros::dynamic_points_to_esdf_pointcloud2({{1.0f, 2.0f, 0.5f}}, hdr, 0.09f);
  EXPECT_EQ(dpc.width, 1u);
}

}  // namespace
