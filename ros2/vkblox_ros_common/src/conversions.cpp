// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox_ros_common/conversions.hpp"

#include <cmath>
#include <cstring>
#include <unordered_map>

namespace vkblox::ros {

namespace {

bool validate_image_bounds(const sensor_msgs::msg::Image& msg, size_t bytes_per_pixel) {
  if (msg.width == 0u || msg.height == 0u)
    return false;
  const size_t row_bytes = static_cast<size_t>(msg.width) * bytes_per_pixel;
  if (msg.step < row_bytes)
    return false;
  const size_t required =
      static_cast<size_t>(msg.height - 1u) * static_cast<size_t>(msg.step) + row_bytes;
  return msg.data.size() >= required;
}

vkblox_msgs::msg::MeshBlock fill_mesh_block(const io::TriangleMesh& mesh) {
  vkblox_msgs::msg::MeshBlock blk{};
  const size_t nverts = mesh.vertices.size();
  blk.vertices.resize(nverts);
  blk.normals.resize(nverts);
  blk.colors.resize(nverts);

  for (size_t i = 0; i < nverts; ++i) {
    blk.vertices[i].x = mesh.vertices[i].x;
    blk.vertices[i].y = mesh.vertices[i].y;
    blk.vertices[i].z = mesh.vertices[i].z;

    if (i < mesh.normals.size()) {
      blk.normals[i].x = mesh.normals[i].x;
      blk.normals[i].y = mesh.normals[i].y;
      blk.normals[i].z = mesh.normals[i].z;
    }

    uint8_t r = 180, g = 180, b = 180, a = 255;
    if (i < mesh.rgba_colors.size()) {
      unpack_rgba8(mesh.rgba_colors[i], r, g, b, a);
    }
    blk.colors[i].r = static_cast<float>(r) / 255.0f;
    blk.colors[i].g = static_cast<float>(g) / 255.0f;
    blk.colors[i].b = static_cast<float>(b) / 255.0f;
    blk.colors[i].a = static_cast<float>(a) / 255.0f;
  }

  if (!mesh.indices.empty()) {
    blk.triangles.resize(mesh.indices.size());
    for (size_t i = 0; i < mesh.indices.size(); ++i) {
      blk.triangles[i] = static_cast<int32_t>(mesh.indices[i]);
    }
  } else {
    blk.triangles.resize(nverts);
    for (size_t i = 0; i < nverts; ++i) {
      blk.triangles[i] = static_cast<int32_t>(i);
    }
  }
  return blk;
}

}  // namespace

bool depth_image_from_ros(const sensor_msgs::msg::Image& msg, DepthImage& out) {
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (w <= 0 || h <= 0)
    return false;

  if (msg.encoding == "32FC1") {
    if (!validate_image_bounds(msg, sizeof(float)))
      return false;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      float* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      std::memcpy(dst, row, static_cast<size_t>(w) * sizeof(float));
      for (int x = 0; x < w; ++x) {
        if (!std::isfinite(dst[x]) || dst[x] <= 0.0f) {
          dst[x] = 0.0f;
        }
      }
    }
    return true;
  }

  if (msg.encoding == "16UC1") {
    if (!validate_image_bounds(msg, sizeof(uint16_t)))
      return false;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      float* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int x = 0; x < w; ++x) {
        uint16_t raw = 0u;
        std::memcpy(&raw, row + static_cast<size_t>(x) * sizeof(uint16_t), sizeof(uint16_t));
        dst[x] = (raw == 0u || raw == 65535u) ? 0.0f : (static_cast<float>(raw) * 0.001f);
      }
    }
    return true;
  }

  return false;
}

bool color_image_from_ros(const sensor_msgs::msg::Image& msg, ColorImage& out) {
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (w <= 0 || h <= 0)
    return false;

  if (msg.encoding == "rgb8" || msg.encoding == "bgr8") {
    if (!validate_image_bounds(msg, 3u))
      return false;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    const bool is_bgr = (msg.encoding == "bgr8");
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      uint32_t* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int x = 0; x < w; ++x) {
        const uint8_t c0 = row[x * 3 + 0];
        const uint8_t c1 = row[x * 3 + 1];
        const uint8_t c2 = row[x * 3 + 2];
        dst[x] = is_bgr ? pack_rgba8(c2, c1, c0, 255u) : pack_rgba8(c0, c1, c2, 255u);
      }
    }
    return true;
  }

  if (msg.encoding == "rgba8" || msg.encoding == "bgra8") {
    if (!validate_image_bounds(msg, 4u))
      return false;
    out.width = w;
    out.height = h;
    out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
    const bool is_bgra = (msg.encoding == "bgra8");
    for (int y = 0; y < h; ++y) {
      const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
      uint32_t* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
      for (int x = 0; x < w; ++x) {
        const uint8_t c0 = row[x * 4 + 0];
        const uint8_t c1 = row[x * 4 + 1];
        const uint8_t c2 = row[x * 4 + 2];
        const uint8_t c3 = row[x * 4 + 3];
        dst[x] = is_bgra ? pack_rgba8(c2, c1, c0, c3) : pack_rgba8(c0, c1, c2, c3);
      }
    }
    return true;
  }

  return false;
}

bool mask_image_from_ros(const sensor_msgs::msg::Image& msg, MaskImage& out) {
  const int w = static_cast<int>(msg.width);
  const int h = static_cast<int>(msg.height);
  if (w <= 0 || h <= 0)
    return false;
  if (msg.encoding != "mono8" && msg.encoding != "8UC1")
    return false;
  if (!validate_image_bounds(msg, 1u))
    return false;
  out.width = w;
  out.height = h;
  out.data.resize(static_cast<size_t>(w) * static_cast<size_t>(h));
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = msg.data.data() + static_cast<size_t>(y) * msg.step;
    uint8_t* dst = out.data.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
    std::memcpy(dst, row, static_cast<size_t>(w));
  }
  return true;
}

bool pointcloud2_to_xyz(const sensor_msgs::msg::PointCloud2& msg, std::vector<Vec3f>& out_points) {
  out_points.clear();
  if (msg.point_step < 12u || msg.data.empty()) {
    return false;
  }
  int off_x = -1, off_y = -1, off_z = -1;
  for (const auto& f : msg.fields) {
    if (f.datatype != sensor_msgs::msg::PointField::FLOAT32)
      continue;
    if (f.name == "x")
      off_x = static_cast<int>(f.offset);
    else if (f.name == "y")
      off_y = static_cast<int>(f.offset);
    else if (f.name == "z")
      off_z = static_cast<int>(f.offset);
  }
  if (off_x < 0 || off_y < 0 || off_z < 0) {
    return false;
  }
  const size_t npts = static_cast<size_t>(msg.width) * static_cast<size_t>(msg.height);
  const size_t max_pts = msg.data.size() / static_cast<size_t>(msg.point_step);
  const size_t count = std::min(npts, max_pts);
  out_points.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    const uint8_t* ptr = msg.data.data() + i * static_cast<size_t>(msg.point_step);
    float x = 0.0f, y = 0.0f, z = 0.0f;
    std::memcpy(&x, ptr + off_x, sizeof(float));
    std::memcpy(&y, ptr + off_y, sizeof(float));
    std::memcpy(&z, ptr + off_z, sizeof(float));
    if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
      out_points.push_back({x, y, z});
    }
  }
  return !out_points.empty();
}

Camera camera_from_ros(const sensor_msgs::msg::CameraInfo& msg) {
  Camera cam{};
  cam.fx = static_cast<float>(msg.k[0]);
  cam.cx = static_cast<float>(msg.k[2]);
  cam.fy = static_cast<float>(msg.k[4]);
  cam.cy = static_cast<float>(msg.k[5]);
  cam.width = static_cast<int>(msg.width);
  cam.height = static_cast<int>(msg.height);
  return cam;
}

Transform transform_from_ros(const geometry_msgs::msg::TransformStamped& msg) {
  const auto& t = msg.transform.translation;
  const auto& r = msg.transform.rotation;
  return Transform::from_translation_quaternion(
      Vec3f{static_cast<float>(t.x), static_cast<float>(t.y), static_cast<float>(t.z)},
      Quatf{static_cast<float>(r.x), static_cast<float>(r.y), static_cast<float>(r.z),
            static_cast<float>(r.w)});
}

vkblox_msgs::msg::DistanceMapSlice slice_to_ros(const EsdfSlice2D& slice,
                                                const std_msgs::msg::Header& header,
                                                float slice_height_m, float unknown_value) {
  vkblox_msgs::msg::DistanceMapSlice msg{};
  msg.header = header;
  msg.resolution = slice.voxel_size;
  msg.width = static_cast<uint32_t>(slice.width);
  msg.height = static_cast<uint32_t>(slice.height);
  msg.origin.x = slice.min_x;
  msg.origin.y = slice.min_y;
  msg.origin.z = slice_height_m;
  msg.unknown_value = unknown_value;
  msg.data = slice.distances;
  return msg;
}

nav_msgs::msg::OccupancyGrid slice_to_occupancy_grid(const EsdfSlice2D& slice,
                                                     const std_msgs::msg::Header& header,
                                                     float /*slice_height_m*/,
                                                     float /*max_cost_distance_m*/,
                                                     float unknown_value) {
  nav_msgs::msg::OccupancyGrid msg{};
  msg.header = header;
  msg.info.map_load_time = header.stamp;
  msg.info.resolution = slice.voxel_size;
  msg.info.width = static_cast<uint32_t>(slice.width);
  msg.info.height = static_cast<uint32_t>(slice.height);
  msg.info.origin.position.x = slice.min_x;
  msg.info.origin.position.y = slice.min_y;
  msg.info.origin.position.z = 0.0;  // Upstream nvblox_node.cpp L897
  msg.info.origin.orientation.w = 1.0;

  // Upstream esdf_slicer.cu L104: binary occupancy grid (100 occupied, 0 free, -1 unknown).
  const size_t n = slice.distances.size();
  msg.data.resize(n, static_cast<int8_t>(-1));
  for (size_t i = 0; i < n; ++i) {
    const float d = slice.distances[i];
    if (!std::isfinite(d) || std::abs(d - unknown_value) < 1e-3f) {
      msg.data[i] = static_cast<int8_t>(-1);
    } else if (d < 1e-2f) {
      msg.data[i] = static_cast<int8_t>(100);
    } else {
      msg.data[i] = static_cast<int8_t>(0);
    }
  }
  return msg;
}

vkblox_msgs::msg::Mesh mesh_to_ros(const io::TriangleMesh& mesh,
                                   const std_msgs::msg::Header& header, float block_size_m) {
  vkblox_msgs::msg::Mesh msg{};
  msg.header = header;
  msg.block_size_m = block_size_m;
  msg.clear = true;
  if (mesh.vertices.empty()) {
    return msg;
  }

  vkblox_msgs::msg::Index3D bidx{};
  bidx.x = 0;
  bidx.y = 0;
  bidx.z = 0;
  msg.block_indices.push_back(bidx);
  msg.blocks.push_back(fill_mesh_block(mesh));
  return msg;
}

vkblox_msgs::msg::Mesh mesh_blocks_to_ros(const std::vector<gpu::MeshBlockData>& blocks,
                                          const std_msgs::msg::Header& header, float block_size_m,
                                          bool clear) {
  vkblox_msgs::msg::Mesh msg{};
  msg.header = header;
  msg.block_size_m = block_size_m;
  msg.clear = clear;
  msg.block_indices.reserve(blocks.size());
  msg.blocks.reserve(blocks.size());

  for (const auto& b : blocks) {
    vkblox_msgs::msg::Index3D bidx{};
    bidx.x = b.block_index.x;
    bidx.y = b.block_index.y;
    bidx.z = b.block_index.z;
    msg.block_indices.push_back(bidx);
    msg.blocks.push_back(fill_mesh_block(b.mesh));
  }

  return msg;
}

visualization_msgs::msg::Marker mesh_to_marker(const io::TriangleMesh& mesh,
                                               const std_msgs::msg::Header& header) {
  visualization_msgs::msg::Marker marker{};
  marker.header = header;
  marker.ns = "vkblox_mesh";
  marker.id = 0;
  marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
  marker.action = visualization_msgs::msg::Marker::ADD;
  marker.scale.x = 1.0;
  marker.scale.y = 1.0;
  marker.scale.z = 1.0;
  marker.color.a = 1.0f;

  const size_t nverts = mesh.vertices.size();
  marker.points.resize(nverts);
  marker.colors.resize(nverts);
  for (size_t i = 0; i < nverts; ++i) {
    marker.points[i].x = mesh.vertices[i].x;
    marker.points[i].y = mesh.vertices[i].y;
    marker.points[i].z = mesh.vertices[i].z;

    uint8_t r = 180, g = 180, b = 180, a = 255;
    if (i < mesh.rgba_colors.size()) {
      unpack_rgba8(mesh.rgba_colors[i], r, g, b, a);
    }
    marker.colors[i].r = static_cast<float>(r) / 255.0f;
    marker.colors[i].g = static_cast<float>(g) / 255.0f;
    marker.colors[i].b = static_cast<float>(b) / 255.0f;
    marker.colors[i].a = static_cast<float>(a) / 255.0f;
  }
  return marker;
}

sensor_msgs::msg::PointCloud2 slice_to_pointcloud2(const EsdfSlice2D& slice,
                                                   const std_msgs::msg::Header& header,
                                                   float slice_height_m, float unknown_value) {
  sensor_msgs::msg::PointCloud2 msg{};
  msg.header = header;
  msg.height = 1u;
  msg.is_bigendian = false;
  msg.is_dense = true;
  msg.point_step = 16u;

  msg.fields.resize(4u);
  const char* names[4] = {"x", "y", "z", "intensity"};
  for (uint32_t i = 0u; i < 4u; ++i) {
    msg.fields[i].name = names[i];
    msg.fields[i].offset = i * 4u;
    msg.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    msg.fields[i].count = 1u;
  }

  std::vector<float> pts;
  pts.reserve(slice.distances.size() * 4u);
  for (int y = 0; y < slice.height; ++y) {
    const float wy = slice.min_y + (static_cast<float>(y) + 0.5f) * slice.voxel_size;
    for (int x = 0; x < slice.width; ++x) {
      const float d = slice.distances[static_cast<size_t>(y) * static_cast<size_t>(slice.width) +
                                      static_cast<size_t>(x)];
      if (!std::isfinite(d) || std::abs(d - unknown_value) < 1e-3f) {
        continue;
      }
      const float wx = slice.min_x + (static_cast<float>(x) + 0.5f) * slice.voxel_size;
      pts.push_back(wx);
      pts.push_back(wy);
      pts.push_back(slice_height_m);
      pts.push_back(d);
    }
  }

  const auto npts = static_cast<uint32_t>(pts.size() / 4u);
  msg.width = npts;
  msg.row_step = npts * msg.point_step;
  msg.data.resize(static_cast<size_t>(msg.row_step));
  if (npts > 0u) {
    std::memcpy(msg.data.data(), pts.data(), msg.data.size());
  }
  return msg;
}

sensor_msgs::msg::PointCloud2 dynamic_points_to_esdf_pointcloud2(
    const std::vector<Vec3f>& points, const std_msgs::msg::Header& header, float slice_height_m) {
  sensor_msgs::msg::PointCloud2 msg{};
  msg.header = header;
  msg.height = 1u;
  msg.width = static_cast<uint32_t>(points.size());
  msg.is_bigendian = false;
  msg.is_dense = true;
  msg.point_step = 16u;
  msg.row_step = msg.point_step * msg.width;
  msg.fields.resize(4);
  const char* fnames[4] = {"x", "y", "z", "intensity"};
  for (uint32_t fi = 0; fi < 4u; ++fi) {
    msg.fields[fi].name = fnames[fi];
    msg.fields[fi].offset = fi * 4u;
    msg.fields[fi].datatype = sensor_msgs::msg::PointField::FLOAT32;
    msg.fields[fi].count = 1u;
  }
  msg.data.resize(static_cast<size_t>(msg.row_step));
  for (size_t i = 0; i < points.size(); ++i) {
    const float vals[4] = {points[i].x, points[i].y, slice_height_m, 0.0f};
    std::memcpy(msg.data.data() + i * 16u, vals, 16u);
  }
  return msg;
}

vkblox_msgs::msg::VoxelBlockLayer dynamic_voxels_to_layer(const std::vector<Vec3f>& points,
                                                          float voxel_size_m, float block_size_m,
                                                          const std_msgs::msg::Header& header) {
  vkblox_msgs::msg::VoxelBlockLayer msg{};
  msg.header = header;
  msg.block_size_m = block_size_m;
  msg.voxel_size_m = voxel_size_m;
  msg.layer_type = 2;  // Occupancy layer
  msg.clear = true;
  if (points.empty() || block_size_m <= 1e-6f) {
    return msg;
  }

  const float inv_bs = 1.0f / block_size_m;
  std::unordered_map<Index3D, size_t, Index3DHash> block_map;
  for (const auto& p : points) {
    const Index3D bidx{
        static_cast<int32_t>(std::floor(p.x * inv_bs)),
        static_cast<int32_t>(std::floor(p.y * inv_bs)),
        static_cast<int32_t>(std::floor(p.z * inv_bs)),
    };
    size_t idx = 0u;
    auto it = block_map.find(bidx);
    if (it == block_map.end()) {
      idx = msg.blocks.size();
      block_map.emplace(bidx, idx);
      vkblox_msgs::msg::Index3D rb{};
      rb.x = bidx.x;
      rb.y = bidx.y;
      rb.z = bidx.z;
      msg.block_indices.push_back(rb);
      msg.blocks.emplace_back();
    } else {
      idx = it->second;
    }
    auto& blk = msg.blocks[idx];
    geometry_msgs::msg::Point32 pt{};
    pt.x = p.x;
    pt.y = p.y;
    pt.z = p.z;
    blk.centers.push_back(pt);
    std_msgs::msg::ColorRGBA col{};
    col.r = 1.0f;
    col.g = 0.0f;
    col.b = 0.0f;
    col.a = 1.0f;
    blk.colors.push_back(col);
  }
  return msg;
}

sensor_msgs::msg::Image depth_mask_overlay_to_ros(const DepthImage& depth, const MaskImage* mask,
                                                  const std_msgs::msg::Header& header,
                                                  float max_depth_m) {
  sensor_msgs::msg::Image msg{};
  msg.header = header;
  msg.width = static_cast<uint32_t>(depth.width);
  msg.height = static_cast<uint32_t>(depth.height);
  msg.encoding = "rgb8";
  msg.is_bigendian = false;
  msg.step = msg.width * 3u;
  msg.data.resize(static_cast<size_t>(msg.step) * static_cast<size_t>(msg.height));

  // Upstream nvblox image_masker.cu L157-160: max_depth_display_m = 20.0f,
  // masked pixel sets red channel to 255 while keeping scaled depth in G/B.
  const float display_max = (max_depth_m > 1e-4f) ? max_depth_m : 20.0f;
  const float inv_max = 1.0f / display_max;
  const bool has_mask =
      (mask != nullptr && mask->width == depth.width && mask->height == depth.height);
  const size_t n = static_cast<size_t>(depth.width) * static_cast<size_t>(depth.height);
  for (size_t i = 0; i < n; ++i) {
    const float d = depth.data[i];
    uint8_t g = 0u;
    if (std::isfinite(d) && d > 0.0f) {
      const float norm = (d * inv_max > 1.0f) ? 1.0f : (d * inv_max);
      g = static_cast<uint8_t>(norm * 255.0f);
    }
    const bool masked = has_mask && (mask->data[i] != 0u);
    if (masked) {
      msg.data[i * 3u + 0u] = 255u;
      msg.data[i * 3u + 1u] = g;
      msg.data[i * 3u + 2u] = g;
    } else {
      msg.data[i * 3u + 0u] = g;
      msg.data[i * 3u + 1u] = g;
      msg.data[i * 3u + 2u] = g;
    }
  }
  return msg;
}

sensor_msgs::msg::Image color_mask_overlay_to_ros(const ColorImage& color, const MaskImage* mask,
                                                  const std_msgs::msg::Header& header) {
  sensor_msgs::msg::Image msg{};
  msg.header = header;
  msg.width = static_cast<uint32_t>(color.width);
  msg.height = static_cast<uint32_t>(color.height);
  msg.encoding = "rgb8";
  msg.is_bigendian = false;
  msg.step = msg.width * 3u;
  msg.data.resize(static_cast<size_t>(msg.step) * static_cast<size_t>(msg.height));

  const bool has_mask =
      (mask != nullptr && mask->width == color.width && mask->height == color.height);
  const size_t n = static_cast<size_t>(color.width) * static_cast<size_t>(color.height);
  for (size_t i = 0; i < n; ++i) {
    uint8_t r = 0, g = 0, b = 0, a = 255;
    unpack_rgba8(color.data[i], r, g, b, a);
    if (has_mask && mask->data[i] != 0u) {
      r = 255u;
    }
    msg.data[i * 3u + 0u] = r;
    msg.data[i * 3u + 1u] = g;
    msg.data[i * 3u + 2u] = b;
  }
  return msg;
}

sensor_msgs::msg::PointCloud2 depth_to_pointcloud2(const DepthImage& depth, const Camera& cam,
                                                   const Transform& T_L_C,
                                                   const std_msgs::msg::Header& header,
                                                   float min_depth_m, float max_depth_m,
                                                   uint32_t stride, const MaskImage* mask,
                                                   bool only_masked) {
  sensor_msgs::msg::PointCloud2 msg{};
  msg.header = header;
  msg.height = 1u;
  msg.is_bigendian = false;
  msg.is_dense = true;
  msg.point_step = 12u;
  msg.fields.resize(3);
  const char* names[3] = {"x", "y", "z"};
  for (uint32_t i = 0; i < 3u; ++i) {
    msg.fields[i].name = names[i];
    msg.fields[i].offset = i * 4u;
    msg.fields[i].datatype = sensor_msgs::msg::PointField::FLOAT32;
    msg.fields[i].count = 1u;
  }

  const uint32_t step = (stride == 0u) ? 1u : stride;
  const bool has_mask =
      (mask != nullptr && mask->width == depth.width && mask->height == depth.height);
  if (only_masked && !has_mask) {
    msg.width = 0u;
    msg.row_step = 0u;
    return msg;
  }

  std::vector<float> coords;
  coords.reserve(static_cast<size_t>((depth.width / step) * (depth.height / step)) * 3u);
  for (int v = 0; v < depth.height; v += static_cast<int>(step)) {
    for (int u = 0; u < depth.width; u += static_cast<int>(step)) {
      const size_t idx = static_cast<size_t>(v) * depth.width + u;
      if (only_masked && mask->data[idx] == 0u) {
        continue;
      }
      const float d = depth.data[idx];
      if (!std::isfinite(d) || d < min_depth_m || d > max_depth_m) {
        continue;
      }
      const Vec3f p_c{(static_cast<float>(u) + 0.5f - cam.cx) * d / cam.fx,
                      (static_cast<float>(v) + 0.5f - cam.cy) * d / cam.fy, d};
      const Vec3f p_l = T_L_C.transform_point(p_c);
      coords.push_back(p_l.x);
      coords.push_back(p_l.y);
      coords.push_back(p_l.z);
    }
  }
  msg.width = static_cast<uint32_t>(coords.size() / 3u);
  msg.row_step = msg.width * msg.point_step;
  msg.data.resize(coords.size() * sizeof(float));
  if (!coords.empty()) {
    std::memcpy(msg.data.data(), coords.data(), msg.data.size());
  }
  return msg;
}

visualization_msgs::msg::Marker slice_bounds_to_marker(const EsdfSlice2D& slice, float min_z_m,
                                                       float max_z_m,
                                                       const std_msgs::msg::Header& header) {
  // Match upstream nvblox esdf_slice_bounds Marker: TRIANGLE_LIST translucent planes
  // at min_z_m (green) and max_z_m (red) with alpha=0.25.
  visualization_msgs::msg::Marker marker{};
  marker.header = header;
  marker.ns = "esdf_slice_bounds";
  marker.id = 0;
  marker.type = visualization_msgs::msg::Marker::TRIANGLE_LIST;
  marker.action = visualization_msgs::msg::Marker::ADD;
  marker.scale.x = 1.0;
  marker.scale.y = 1.0;
  marker.scale.z = 1.0;
  marker.color.r = 0.0f;
  marker.color.g = 0.0f;
  marker.color.b = 0.0f;
  marker.color.a = 0.25f;

  const auto x0 = static_cast<double>(slice.min_x);
  const auto y0 = static_cast<double>(slice.min_y);
  const double x1 = x0 + static_cast<double>(slice.width) * slice.voxel_size;
  const double y1 = y0 + static_cast<double>(slice.height) * slice.voxel_size;

  auto add_plane = [&](double z, float r, float g, float b) {
    auto pt = [&](double x, double y) {
      geometry_msgs::msg::Point p{};
      p.x = x;
      p.y = y;
      p.z = z;
      return p;
    };
    std_msgs::msg::ColorRGBA col{};
    col.r = r;
    col.g = g;
    col.b = b;
    col.a = 0.25f;
    const geometry_msgs::msg::Point p00 = pt(x0, y0);
    const geometry_msgs::msg::Point p10 = pt(x1, y0);
    const geometry_msgs::msg::Point p11 = pt(x1, y1);
    const geometry_msgs::msg::Point p01 = pt(x0, y1);
    const geometry_msgs::msg::Point tris[6] = {p00, p10, p11, p00, p11, p01};
    for (const auto& v : tris) {
      marker.points.push_back(v);
      marker.colors.push_back(col);
    }
  };
  marker.points.reserve(12);
  marker.colors.reserve(12);
  add_plane(static_cast<double>(min_z_m), 0.0f, 1.0f, 0.0f);
  add_plane(static_cast<double>(max_z_m), 1.0f, 0.0f, 0.0f);
  return marker;
}

vkblox_msgs::msg::VoxelBlockLayer mesh_blocks_to_voxel_layer(
    const std::vector<gpu::MeshBlockData>& blocks, float voxel_size_m, float block_size_m,
    const std_msgs::msg::Header& header, bool use_vertex_color) {
  vkblox_msgs::msg::VoxelBlockLayer msg{};
  msg.header = header;
  msg.block_size_m = block_size_m;
  msg.voxel_size_m = voxel_size_m;
  msg.clear = false;
  msg.block_indices.reserve(blocks.size());
  msg.blocks.reserve(blocks.size());

  for (const auto& b : blocks) {
    if (b.mesh.vertices.empty()) {
      continue;
    }
    vkblox_msgs::msg::Index3D bidx{};
    bidx.x = b.block_index.x;
    bidx.y = b.block_index.y;
    bidx.z = b.block_index.z;
    msg.block_indices.push_back(bidx);

    vkblox_msgs::msg::VoxelBlock vblk{};
    const size_t step = (b.mesh.vertices.size() > 64u) ? (b.mesh.vertices.size() / 64u) : 1u;
    for (size_t i = 0; i < b.mesh.vertices.size(); i += step) {
      geometry_msgs::msg::Point32 p{};
      p.x = b.mesh.vertices[i].x;
      p.y = b.mesh.vertices[i].y;
      p.z = b.mesh.vertices[i].z;
      vblk.centers.push_back(p);

      std_msgs::msg::ColorRGBA col{};
      if (use_vertex_color && i < b.mesh.rgba_colors.size()) {
        uint8_t r = 180, g = 180, b_c = 180, a = 255;
        unpack_rgba8(b.mesh.rgba_colors[i], r, g, b_c, a);
        col.r = static_cast<float>(r) / 255.0f;
        col.g = static_cast<float>(g) / 255.0f;
        col.b = static_cast<float>(b_c) / 255.0f;
        col.a = 1.0f;
      } else {
        col.r = 0.2f;
        col.g = 0.8f;
        col.b = 0.9f;
        col.a = 1.0f;
      }
      vblk.colors.push_back(col);
    }
    msg.blocks.push_back(std::move(vblk));
  }
  return msg;
}

}  // namespace vkblox::ros
