#include "qublox_ros_common/conversions.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>

namespace {

TEST(QubloxConversions, DepthImage32FC1And16UC1AndInvalid) {
  // 1. 32FC1 2x2 (tests multi-row y*step and y*w indexing + negative/NaN/Inf/zero)
  sensor_msgs::msg::Image msg{};
  msg.width = 2;
  msg.height = 2;
  msg.encoding = "32FC1";
  msg.step = 2 * sizeof(float);
  msg.data.resize(msg.step * 2);
  const float vals[4] = {1.5f, -0.2f, std::numeric_limits<float>::quiet_NaN(), 3.25f};
  std::memcpy(msg.data.data(), vals, sizeof(vals));

  qublox::DepthImage depth{};
  ASSERT_TRUE(qublox::ros::depth_image_from_ros(msg, depth));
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
  ASSERT_TRUE(qublox::ros::depth_image_from_ros(msg, depth));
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

  ASSERT_TRUE(qublox::ros::depth_image_from_ros(msg16, depth));
  EXPECT_FLOAT_EQ(depth.at(0, 0), 0.0f);
  EXPECT_NEAR(depth.at(1, 0), 2.5f, 1e-5f);
  EXPECT_FLOAT_EQ(depth.at(0, 1), 0.0f);
  EXPECT_NEAR(depth.at(1, 1), 4.2f, 1e-5f);

  // 3. Unsupported encoding, zero width, zero height
  msg.encoding = "rgb8";
  EXPECT_FALSE(qublox::ros::depth_image_from_ros(msg, depth));
  msg.encoding = "32FC1";
  msg.width = 0;
  EXPECT_FALSE(qublox::ros::depth_image_from_ros(msg, depth));
  msg.width = 2;
  msg.height = 0;
  EXPECT_FALSE(qublox::ros::depth_image_from_ros(msg, depth));
}

TEST(QubloxConversions, ColorAndMaskEncodingsMultiRow) {
  qublox::ColorImage col{};
  uint8_t r = 0, g = 0, b = 0, a = 0;

  // RGB8 2x2
  sensor_msgs::msg::Image rgb{};
  rgb.width = 2;
  rgb.height = 2;
  rgb.encoding = "rgb8";
  rgb.step = 6;
  rgb.data = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
  ASSERT_TRUE(qublox::ros::color_image_from_ros(rgb, col));
  ASSERT_EQ(col.data.size(), 4u);
  qublox::unpack_rgba8(col.at(1, 1), r, g, b, a);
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
  ASSERT_TRUE(qublox::ros::color_image_from_ros(rgba, col));
  qublox::unpack_rgba8(col.at(1, 1), r, g, b, a);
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
  ASSERT_TRUE(qublox::ros::color_image_from_ros(bgr, col));
  qublox::unpack_rgba8(col.at(0, 0), r, g, b, a);
  EXPECT_EQ(r, 10u);
  EXPECT_EQ(g, 20u);
  EXPECT_EQ(b, 30u);
  EXPECT_EQ(a, 255u);
  qublox::unpack_rgba8(col.at(1, 1), r, g, b, a);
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
  ASSERT_TRUE(qublox::ros::color_image_from_ros(bgra, col));
  qublox::unpack_rgba8(col.at(1, 1), r, g, b, a);
  EXPECT_EQ(r, 70u);
  EXPECT_EQ(g, 80u);
  EXPECT_EQ(b, 90u);
  EXPECT_EQ(a, 64u);

  // Invalid color dims / encoding
  bgra.encoding = "mono8";
  EXPECT_FALSE(qublox::ros::color_image_from_ros(bgra, col));
  bgra.encoding = "bgra8";
  bgra.width = 0;
  EXPECT_FALSE(qublox::ros::color_image_from_ros(bgra, col));
  bgra.width = 2;
  bgra.height = 0;
  EXPECT_FALSE(qublox::ros::color_image_from_ros(bgra, col));

  // Mask mono8 2x2 + invalid dims
  sensor_msgs::msg::Image mask_msg{};
  mask_msg.width = 2;
  mask_msg.height = 2;
  mask_msg.encoding = "mono8";
  mask_msg.step = 2;
  mask_msg.data = {0u, 255u, 128u, 64u};
  qublox::MaskImage mask{};
  ASSERT_TRUE(qublox::ros::mask_image_from_ros(mask_msg, mask));
  ASSERT_EQ(mask.data.size(), 4u);
  EXPECT_EQ(mask.at(0, 0), 0u);
  EXPECT_EQ(mask.at(1, 0), 255u);
  EXPECT_EQ(mask.at(0, 1), 128u);
  EXPECT_EQ(mask.at(1, 1), 64u);

  mask_msg.width = 0;
  EXPECT_FALSE(qublox::ros::mask_image_from_ros(mask_msg, mask));
  mask_msg.width = 2;
  mask_msg.height = 0;
  EXPECT_FALSE(qublox::ros::mask_image_from_ros(mask_msg, mask));
}

TEST(QubloxConversions, MeshBlockSingleAndMarkerAndSlice) {
  std_msgs::msg::Header hdr{};
  hdr.frame_id = "odom";

  qublox::EsdfSlice2D slice{};
  slice.min_x = -1.0f;
  slice.min_y = -2.0f;
  slice.voxel_size = 0.05f;
  slice.width = 2;
  slice.height = 1;
  slice.distances = {0.0f, 0.5f};

  const auto slice_msg = qublox::ros::slice_to_ros(slice, hdr, 0.4f);
  EXPECT_EQ(slice_msg.width, 2u);
  EXPECT_EQ(slice_msg.height, 1u);
  EXPECT_DOUBLE_EQ(slice_msg.origin.x, -1.0);
  EXPECT_DOUBLE_EQ(slice_msg.origin.y, -2.0);
  EXPECT_NEAR(slice_msg.origin.z, 0.4, 1e-6);
  EXPECT_FLOAT_EQ(slice_msg.unknown_value, qublox::kEsdfUnknownDistance);

  // Non-zero, non-255 colors so /255.0f vs *255.0f mutants are killed
  qublox::gpu::MeshBlockData b0{};
  b0.block_index = {1, 2, 3};
  b0.mesh.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  b0.mesh.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
  b0.mesh.rgba_colors = {qublox::pack_rgba8(102, 153, 51, 204),
                         qublox::pack_rgba8(51, 102, 153, 255),
                         qublox::pack_rgba8(204, 51, 102, 128)};

  // 1. mesh_blocks_to_ros
  const auto blocks_msg = qublox::ros::mesh_blocks_to_ros({b0}, hdr, 0.4f, false);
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
  const auto full_msg = qublox::ros::mesh_to_ros(b0.mesh, hdr, 0.4f);
  EXPECT_TRUE(full_msg.clear);
  ASSERT_EQ(full_msg.blocks.size(), 1u);
  ASSERT_EQ(full_msg.blocks[0].colors.size(), 3u);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].r, 102.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].g, 153.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].b, 51.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(full_msg.blocks[0].colors[0].a, 204.0f / 255.0f, 1e-4f);

  // 3. mesh_to_marker
  const auto marker = qublox::ros::mesh_to_marker(b0.mesh, hdr);
  ASSERT_EQ(marker.points.size(), 3u);
  ASSERT_EQ(marker.colors.size(), 3u);
  EXPECT_NEAR(marker.colors[0].r, 102.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(marker.colors[0].g, 153.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(marker.colors[0].b, 51.0f / 255.0f, 1e-4f);
  EXPECT_NEAR(marker.colors[0].a, 204.0f / 255.0f, 1e-4f);
}

TEST(QubloxConversions, BinaryOccupancyPointCloudAndVoxelBlocks) {
  std_msgs::msg::Header hdr{};
  hdr.frame_id = "odom";

  // 1. Binary OccupancyGrid + origin.z == 0.0 + Optimistic unknown_value (+1000.0)
  qublox::EsdfSlice2D slice{};
  slice.min_x = 0.0f;
  slice.min_y = 0.0f;
  slice.voxel_size = 0.05f;
  slice.width = 4;
  slice.height = 1;
  slice.distances = {-0.05f, 0.0f, 0.25f, qublox::kEsdfUnknownDistanceOptimistic};
  const auto grid = qublox::ros::slice_to_occupancy_grid(
      slice, hdr, 0.25f, 1.0f, qublox::kEsdfUnknownDistanceOptimistic);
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
  std::vector<qublox::Vec3f> pts;
  ASSERT_TRUE(qublox::ros::pointcloud2_to_xyz(pc, pts));
  ASSERT_EQ(pts.size(), 1u);
  EXPECT_FLOAT_EQ(pts[0].x, 1.5f);
  EXPECT_FLOAT_EQ(pts[0].y, -2.0f);
  EXPECT_FLOAT_EQ(pts[0].z, 0.5f);

  // 3. dynamic_voxels_to_layer groups points by 0.4m block Index3D and sets layer_type == 2
  const std::vector<qublox::Vec3f> dyn_pts = {{0.1f, 0.1f, 0.1f}, {0.2f, 0.2f, 0.2f}, {1.0f, 0.1f, 0.1f}};
  const auto layer = qublox::ros::dynamic_voxels_to_layer(dyn_pts, 0.05f, 0.4f, hdr);
  EXPECT_EQ(layer.layer_type, 2);
  EXPECT_EQ(layer.block_indices.size(), 2u);
  EXPECT_EQ(layer.blocks.size(), 2u);

  // 4. Welded TriangleMesh indices preserved in MeshBlock::triangles
  qublox::io::TriangleMesh welded{};
  welded.vertices = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
  welded.normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}};
  welded.rgba_colors = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
  welded.indices = {0, 1, 2, 1, 3, 2};
  const auto wmsg = qublox::ros::mesh_to_ros(welded, hdr, 0.4f);
  ASSERT_EQ(wmsg.blocks.size(), 1u);
  EXPECT_EQ(wmsg.blocks[0].vertices.size(), 4u);
  ASSERT_EQ(wmsg.blocks[0].triangles.size(), 6u);
  EXPECT_EQ(wmsg.blocks[0].triangles[4], 3);
}

}  // namespace
