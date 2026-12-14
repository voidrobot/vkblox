// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/io/ply_writer.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace vkblox::io {

namespace {
struct SurfacePoint {
  float x, y, z;
  uint8_t r, g, b;
};
}  // namespace

size_t write_tsdf_surface_ply(const TsdfLayer& tsdf_layer, const ColorLayer* color_layer,
                              const std::filesystem::path& output_path, float min_weight,
                              float max_abs_distance_vox) {
  const float voxel_size = tsdf_layer.voxel_size();
  const float dist_thresh = max_abs_distance_vox * voxel_size;

  std::vector<SurfacePoint> points;
  for (const auto& bidx : tsdf_layer.get_all_block_indices()) {
    const auto* tb = tsdf_layer.get_block(bidx);
    if (tb == nullptr)
      continue;
    const auto* cb = (color_layer != nullptr) ? color_layer->get_block(bidx) : nullptr;

    for (int vz = 0; vz < kVoxelsPerSide; ++vz) {
      for (int vy = 0; vy < kVoxelsPerSide; ++vy) {
        for (int vx = 0; vx < kVoxelsPerSide; ++vx) {
          const TsdfVoxel& tv = tb->at(vx, vy, vz);
          if (tv.weight < min_weight || std::abs(tv.distance) > dist_thresh) {
            continue;
          }
          const Vec3f p = voxel_center_position(bidx, vx, vy, vz, voxel_size);
          uint8_t r = 180, g = 180, b = 180, a = 255;
          if (cb != nullptr && cb->at(vx, vy, vz).weight > 0.0f) {
            unpack_rgba8(cb->at(vx, vy, vz).rgba_packed, r, g, b, a);
          }
          points.push_back(SurfacePoint{p.x, p.y, p.z, r, g, b});
        }
      }
    }
  }

  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }
  std::ofstream out(output_path);
  if (!out.is_open()) {
    throw std::runtime_error("Failed to open PLY output file: " + output_path.string());
  }

  out << "ply\n"
      << "format ascii 1.0\n"
      << "element vertex " << points.size() << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n"
      << "property uchar red\n"
      << "property uchar green\n"
      << "property uchar blue\n"
      << "end_header\n";

  for (const auto& pt : points) {
    out << pt.x << " " << pt.y << " " << pt.z << " " << static_cast<int>(pt.r) << " "
        << static_cast<int>(pt.g) << " " << static_cast<int>(pt.b) << "\n";
  }

  return points.size();
}

size_t write_triangle_mesh_ply(const TriangleMesh& mesh, const std::filesystem::path& output_path) {
  if (output_path.has_parent_path()) {
    std::filesystem::create_directories(output_path.parent_path());
  }
  std::ofstream out(output_path);
  if (!out.is_open()) {
    throw std::runtime_error("Failed to open mesh PLY output file: " + output_path.string());
  }

  const size_t nverts = mesh.vertices.size();
  const size_t ntris = mesh.num_triangles();

  out << "ply\n"
      << "format ascii 1.0\n"
      << "element vertex " << nverts << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n"
      << "property float nx\n"
      << "property float ny\n"
      << "property float nz\n"
      << "property uchar red\n"
      << "property uchar green\n"
      << "property uchar blue\n"
      << "element face " << ntris << "\n"
      << "property list uchar int vertex_indices\n"
      << "end_header\n";

  for (size_t i = 0; i < nverts; ++i) {
    const Vec3f& p = mesh.vertices[i];
    const Vec3f n = (i < mesh.normals.size()) ? mesh.normals[i] : Vec3f{0.0f, 0.0f, 1.0f};
    uint8_t r = 180, g = 180, b = 180, a = 255;
    if (i < mesh.rgba_colors.size()) {
      unpack_rgba8(mesh.rgba_colors[i], r, g, b, a);
    }
    out << p.x << " " << p.y << " " << p.z << " " << n.x << " " << n.y << " " << n.z << " "
        << static_cast<int>(r) << " " << static_cast<int>(g) << " " << static_cast<int>(b) << "\n";
  }

  for (size_t t = 0; t < ntris; ++t) {
    const size_t base = t * 3u;
    out << "3 " << base << " " << (base + 1u) << " " << (base + 2u) << "\n";
  }

  return ntris;
}

}  // namespace vkblox::io
