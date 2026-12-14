// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "vkblox/map/layer.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace vkblox::io {

struct TriangleMesh {
  std::vector<Vec3f>
      vertices;  // 3*T if indices is empty, or welded unique vertices if indices is populated
  std::vector<Vec3f> normals;
  std::vector<uint32_t> rgba_colors;
  std::vector<uint32_t> indices;  // Optional indexed triangle list (3 indices per triangle)

  size_t num_triangles() const {
    return indices.empty() ? (vertices.size() / 3u) : (indices.size() / 3u);
  }
};

// Writes surface voxels (weight >= min_weight && |distance| <= max_abs_distance_m)
// as an ASCII PLY point cloud with optional RGB colors from color_layer.
// Returns the number of exported vertices.
size_t write_tsdf_surface_ply(const TsdfLayer& tsdf_layer, const ColorLayer* color_layer,
                              const std::filesystem::path& output_path, float min_weight = 1e-4f,
                              float max_abs_distance_vox = 0.75f);

// Writes a triangle mesh (vertices + normals + RGB + face list) as an ASCII PLY file.
size_t write_triangle_mesh_ply(const TriangleMesh& mesh, const std::filesystem::path& output_path);

}  // namespace vkblox::io
