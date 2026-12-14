// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/cpu_ref/cpu_integrators.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_set>
#include <vector>

namespace vkblox::cpu_ref {

namespace {

constexpr float kInfDistSq = 1e20f;

// Exact O(n) 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012).
void edt_1d(const float* f, int n, float* d_out, std::vector<int>& v, std::vector<float>& z) {
  int k = 0;
  v[0] = 0;
  z[0] = -std::numeric_limits<float>::infinity();
  z[1] = std::numeric_limits<float>::infinity();

  for (int q = 1; q < n; ++q) {
    if (f[q] >= kInfDistSq * 0.5f) {
      continue;
    }
    float s = 0.0f;
    while (true) {
      const int r = v[k];
      if (f[r] >= kInfDistSq * 0.5f) {
        if (k == 0) {
          v[0] = q;
          break;
        }
        --k;
        continue;
      }
      s = ((f[q] + static_cast<float>(q * q)) - (f[r] + static_cast<float>(r * r))) /
          static_cast<float>(2 * (q - r));
      if (s <= z[k]) {
        --k;
        if (k < 0) {
          k = 0;
          v[0] = q;
          break;
        }
      } else {
        ++k;
        v[k] = q;
        z[k] = s;
        z[k + 1] = std::numeric_limits<float>::infinity();
        break;
      }
    }
  }

  if (f[v[0]] >= kInfDistSq * 0.5f) {
    for (int q = 0; q < n; ++q) {
      d_out[q] = kInfDistSq;
    }
    return;
  }

  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < static_cast<float>(q)) {
      ++k;
    }
    const int diff = q - v[k];
    d_out[q] = static_cast<float>(diff * diff) + f[v[k]];
  }
}

// 3D Amanatides-Woo DDA ray traversal over block grid coordinates (unit = block_size_m).
void raycast_blocks_dda(const Vec3f& origin_m, const Vec3f& end_m, float block_size_m,
                        std::unordered_set<Index3D, Index3DHash>& touched) {
  const float inv_bs = 1.0f / block_size_m;
  const Vec3f p0 = origin_m * inv_bs;
  const Vec3f p1 = end_m * inv_bs;

  Index3D curr{
      static_cast<int32_t>(std::floor(p0.x)),
      static_cast<int32_t>(std::floor(p0.y)),
      static_cast<int32_t>(std::floor(p0.z)),
  };
  const Index3D target{
      static_cast<int32_t>(std::floor(p1.x)),
      static_cast<int32_t>(std::floor(p1.y)),
      static_cast<int32_t>(std::floor(p1.z)),
  };

  touched.insert(curr);
  if (curr == target) {
    return;
  }

  const Vec3f dir = p1 - p0;
  auto sign_step = [](float v) -> int32_t {
    if (v > 0.0f) {
      return 1;
    }
    return (v < 0.0f) ? -1 : 0;
  };
  const int32_t step_x = sign_step(dir.x);
  const int32_t step_y = sign_step(dir.y);
  const int32_t step_z = sign_step(dir.z);

  auto init_t_max = [](float start, float d, int32_t cell, int32_t step) -> float {
    if (step == 0 || std::abs(d) < 1e-12f) {
      return std::numeric_limits<float>::infinity();
    }
    const auto next_boundary = static_cast<float>(cell + (step > 0 ? 1 : 0));
    return (next_boundary - start) / d;
  };
  auto init_t_delta = [](float d, int32_t step) -> float {
    if (step == 0 || std::abs(d) < 1e-12f) {
      return std::numeric_limits<float>::infinity();
    }
    return std::abs(1.0f / d);
  };

  float t_max_x = init_t_max(p0.x, dir.x, curr.x, step_x);
  float t_max_y = init_t_max(p0.y, dir.y, curr.y, step_y);
  float t_max_z = init_t_max(p0.z, dir.z, curr.z, step_z);

  const float t_delta_x = init_t_delta(dir.x, step_x);
  const float t_delta_y = init_t_delta(dir.y, step_y);
  const float t_delta_z = init_t_delta(dir.z, step_z);

  const int max_steps =
      std::abs(target.x - curr.x) + std::abs(target.y - curr.y) + std::abs(target.z - curr.z) + 2;

  for (int i = 0; i < max_steps; ++i) {
    if (t_max_x < t_max_y) {
      if (t_max_x < t_max_z) {
        if (t_max_x > 1.0f)
          break;
        curr.x += step_x;
        t_max_x += t_delta_x;
      } else {
        if (t_max_z > 1.0f)
          break;
        curr.z += step_z;
        t_max_z += t_delta_z;
      }
    } else {
      if (t_max_y < t_max_z) {
        if (t_max_y > 1.0f)
          break;
        curr.y += step_y;
        t_max_y += t_delta_y;
      } else {
        if (t_max_z > 1.0f)
          break;
        curr.z += step_z;
        t_max_z += t_delta_z;
      }
    }
    touched.insert(curr);
    if (curr == target) {
      break;
    }
  }
}

}  // namespace

std::vector<Index3D> allocate_blocks_in_view_raycast(const DepthImage& depth, const Camera& camera,
                                                     const Transform& T_L_C,
                                                     const TsdfIntegratorConfig& config,
                                                     TsdfLayer& tsdf_layer) {
  const float voxel_size = tsdf_layer.voxel_size();
  const float block_size = tsdf_layer.block_size();
  const float trunc_dist = config.truncation_distance_vox * voxel_size;
  const int stride = std::max(1, config.raycast_subsampling_factor);

  std::unordered_set<Index3D, Index3DHash> touched;
  const Vec3f origin_L = T_L_C.t;

  for (int v = 0; v < depth.height; v += stride) {
    for (int u = 0; u < depth.width; u += stride) {
      float d = depth.at(u, v);
      if (!std::isfinite(d) || d <= config.min_integration_distance_m) {
        continue;
      }
      if (d > config.max_integration_distance_m) {
        d = config.max_integration_distance_m;
      }
      const float ray_end_depth = d + trunc_dist;
      const Vec3f p_end_C = camera.unproject(static_cast<float>(u) + 0.5f,
                                             static_cast<float>(v) + 0.5f, ray_end_depth);
      const Vec3f p_end_L = T_L_C.transform_point(p_end_C);
      raycast_blocks_dda(origin_L, p_end_L, block_size, touched);
    }
  }

  std::vector<Index3D> visible_blocks;
  visible_blocks.reserve(touched.size());
  for (const auto& bidx : touched) {
    tsdf_layer.allocate_block(bidx);
    visible_blocks.push_back(bidx);
  }
  return visible_blocks;
}

size_t integrate_depth_tsdf(const DepthImage& depth, const Camera& camera, const Transform& T_L_C,
                            const TsdfIntegratorConfig& config, TsdfLayer& tsdf_layer,
                            const MaskImage* dynamic_mask) {
  const float voxel_size = tsdf_layer.voxel_size();
  const float trunc_dist = config.truncation_distance_vox * voxel_size;
  const Transform T_C_L = T_L_C.inverse();

  const auto visible_blocks =
      allocate_blocks_in_view_raycast(depth, camera, T_L_C, config, tsdf_layer);
  size_t updated_voxels = 0;

  for (const auto& bidx : visible_blocks) {
    auto* block = tsdf_layer.get_block(bidx);
    if (block == nullptr) {
      continue;
    }

    for (int vx = 0; vx < kVoxelsPerSide; ++vx) {
      for (int vy = 0; vy < kVoxelsPerSide; ++vy) {
        for (int vz = 0; vz < kVoxelsPerSide; ++vz) {
          const Vec3f p_L = voxel_center_position(bidx, vx, vy, vz, voxel_size);
          const Vec3f p_C = T_C_L.transform_point(p_L);
          if (p_C.z < config.min_integration_distance_m ||
              p_C.z > config.max_integration_distance_m) {
            continue;
          }

          Vec2f uv{};
          if (!camera.project(p_C, uv)) {
            continue;
          }
          const int u = static_cast<int>(uv.x);
          const int v = static_cast<int>(uv.y);
          if (u < 0 || u >= depth.width || v < 0 || v >= depth.height) {
            continue;
          }

          const bool masked =
              (dynamic_mask != nullptr && !dynamic_mask->empty() && dynamic_mask->at(u, v) > 0u);

          TsdfVoxel& vox = block->at(vx, vy, vz);
          const float d_meas = depth.at(u, v);
          if (!std::isfinite(d_meas) || d_meas <= 0.0f) {
            if (!masked && config.invalid_depth_decay_factor >= 0.0f) {
              vox.weight *= config.invalid_depth_decay_factor;
            }
            continue;
          }
          if (d_meas < config.min_integration_distance_m) {
            continue;
          }

          // Upstream nvblox projective_tsdf_integrator_impl.cuh L45-105:
          // 1. Raw projective SDF (masked pixels still clear freespace when sdf >= trunc_dist)
          const float voxel_to_surface_distance = d_meas - p_C.z;
          if (voxel_to_surface_distance < -trunc_dist) {
            continue;
          }
          if (masked && voxel_to_surface_distance < trunc_dist) {
            continue;
          }

          // 2. Weighting function
          const float measurement_weight =
              evaluate_weighting_function(config.weighting_type, d_meas, p_C.z, trunc_dist);
          if (measurement_weight <= 0.0f) {
            continue;
          }

          // 3. Fuse raw projective distance, then clip to [-trunc_dist, +trunc_dist]
          const float w_sum = measurement_weight + vox.weight;
          float fused_distance =
              (voxel_to_surface_distance * measurement_weight + vox.distance * vox.weight) / w_sum;
          if (fused_distance > 0.0f) {
            fused_distance = std::min(trunc_dist, fused_distance);
          } else {
            fused_distance = std::max(-trunc_dist, fused_distance);
          }

          vox.distance = fused_distance;
          vox.weight = std::min(w_sum, config.max_weight);
          ++updated_voxels;
        }
      }
    }
  }

  return updated_voxels;
}

size_t integrate_color(const ColorImage& color, const DepthImage& depth, const Camera& camera,
                       const Transform& T_L_C, const TsdfIntegratorConfig& config,
                       const TsdfLayer& tsdf_layer, ColorLayer& color_layer,
                       const MaskImage* dynamic_mask) {
  const float voxel_size = tsdf_layer.voxel_size();
  const float trunc_dist = config.truncation_distance_vox * voxel_size;
  const Transform T_C_L = T_L_C.inverse();
  const float alpha = std::clamp(config.color_measurement_weight, 0.0f, 1.0f);
  size_t updated = 0;

  for (const auto& bidx : tsdf_layer.get_all_block_indices()) {
    const auto* tsdf_block = tsdf_layer.get_block(bidx);
    if (tsdf_block == nullptr) {
      continue;
    }

    VoxelBlock<ColorVoxel>* color_block = nullptr;
    for (int vx = 0; vx < kVoxelsPerSide; ++vx) {
      for (int vy = 0; vy < kVoxelsPerSide; ++vy) {
        for (int vz = 0; vz < kVoxelsPerSide; ++vz) {
          const TsdfVoxel& tv = tsdf_block->at(vx, vy, vz);
          if (tv.weight <= 0.0f || std::abs(tv.distance) > trunc_dist) {
            continue;
          }

          const Vec3f p_L = voxel_center_position(bidx, vx, vy, vz, voxel_size);
          const Vec3f p_C = T_C_L.transform_point(p_L);
          if (p_C.z < config.min_integration_distance_m ||
              p_C.z > config.max_integration_distance_m) {
            continue;
          }

          Vec2f uv{};
          if (!camera.project(p_C, uv)) {
            continue;
          }
          const int u = static_cast<int>(uv.x);
          const int v = static_cast<int>(uv.y);
          if (u < 0 || u >= color.width || v < 0 || v >= color.height) {
            continue;
          }
          if (dynamic_mask != nullptr && !dynamic_mask->empty() && dynamic_mask->at(u, v) > 0u) {
            continue;
          }
          if (!depth.empty()) {
            const float d_meas = depth.at(u, v);
            if (!std::isfinite(d_meas) || d_meas <= 0.0f || std::abs(d_meas - p_C.z) > trunc_dist) {
              continue;
            }
          }

          if (color_block == nullptr) {
            color_block = color_layer.allocate_block(bidx);
          }

          uint8_t r_new = 0, g_new = 0, b_new = 0, a_new = 255;
          unpack_rgba8(color.at(u, v), r_new, g_new, b_new, a_new);

          ColorVoxel& cv = color_block->at(vx, vy, vz);
          // Upstream projective_appearance_integrator.cu L334-347: exponential filter
          if (cv.weight <= 0.0f) {
            cv.rgba_packed = pack_rgba8(r_new, g_new, b_new, 255u);
          } else {
            uint8_t r_old = 0, g_old = 0, b_old = 0, a_old = 255;
            unpack_rgba8(cv.rgba_packed, r_old, g_old, b_old, a_old);
            const auto blend = [&](uint8_t old_c, uint8_t new_c) -> uint8_t {
              const float v_f =
                  (1.0f - alpha) * static_cast<float>(old_c) + alpha * static_cast<float>(new_c);
              return static_cast<uint8_t>(std::clamp(std::lround(v_f), 0l, 255l));
            };
            cv.rgba_packed =
                pack_rgba8(blend(r_old, r_new), blend(g_old, g_new), blend(b_old, b_new), 255u);
          }
          cv.weight = std::min(cv.weight + alpha, config.max_weight);
          ++updated;
        }
      }
    }
  }

  return updated;
}

void compute_esdf_3d(const TsdfLayer& tsdf_layer, const EsdfIntegratorConfig& config,
                     EsdfLayer& esdf_layer) {
  esdf_layer.clear();
  const auto block_indices = tsdf_layer.get_all_block_indices();
  if (block_indices.empty()) {
    return;
  }

  Index3D min_b = block_indices.front();
  Index3D max_b = block_indices.front();
  for (const auto& b : block_indices) {
    min_b.x = std::min(min_b.x, b.x);
    min_b.y = std::min(min_b.y, b.y);
    min_b.z = std::min(min_b.z, b.z);
    max_b.x = std::max(max_b.x, b.x);
    max_b.y = std::max(max_b.y, b.y);
    max_b.z = std::max(max_b.z, b.z);
  }

  const int nx = (max_b.x - min_b.x + 1) * kVoxelsPerSide;
  const int ny = (max_b.y - min_b.y + 1) * kVoxelsPerSide;
  const int nz = (max_b.z - min_b.z + 1) * kVoxelsPerSide;
  const size_t total = static_cast<size_t>(nx) * static_cast<size_t>(ny) * static_cast<size_t>(nz);

  std::vector<float> grid(total, kInfDistSq);
  std::vector<uint8_t> is_site(total, 0u);
  std::vector<uint8_t> is_inside(total, 0u);
  std::vector<uint8_t> observed(total, 0u);

  const auto grid_idx = [&](int gx, int gy, int gz) -> size_t {
    return (static_cast<size_t>(gz) * static_cast<size_t>(ny) + static_cast<size_t>(gy)) *
               static_cast<size_t>(nx) +
           static_cast<size_t>(gx);
  };

  const float voxel_size = tsdf_layer.voxel_size();
  const float site_thresh = config.max_site_distance_vox * voxel_size;
  const float max_esdf_vox = config.max_esdf_distance_m / voxel_size;
  const float max_esdf_sq_vox = max_esdf_vox * max_esdf_vox;

  for (const auto& bidx : block_indices) {
    const auto* tb = tsdf_layer.get_block(bidx);
    if (tb == nullptr)
      continue;
    const int base_x = (bidx.x - min_b.x) * kVoxelsPerSide;
    const int base_y = (bidx.y - min_b.y) * kVoxelsPerSide;
    const int base_z = (bidx.z - min_b.z) * kVoxelsPerSide;

    for (int vx = 0; vx < kVoxelsPerSide; ++vx) {
      for (int vy = 0; vy < kVoxelsPerSide; ++vy) {
        for (int vz = 0; vz < kVoxelsPerSide; ++vz) {
          const TsdfVoxel& tv = tb->at(vx, vy, vz);
          if (tv.weight < config.min_tsdf_weight) {
            continue;
          }
          const size_t gi = grid_idx(base_x + vx, base_y + vy, base_z + vz);
          observed[gi] = 1u;
          // Upstream TsdfSiteFunctor (esdf_integrator.cu L124-130):
          // is_inside = (distance <= 0.0f), is_site = is_inside && |distance| <=
          // max_site_distance_m
          const bool inside = (tv.distance <= 0.0f);
          is_inside[gi] = inside ? 1u : 0u;
          if (inside && std::abs(tv.distance) <= site_thresh) {
            grid[gi] = 0.0f;
            is_site[gi] = 1u;
          }
        }
      }
    }
  }

  const int max_dim = std::max({nx, ny, nz});
  std::vector<float> line_in(static_cast<size_t>(max_dim));
  std::vector<float> line_out(static_cast<size_t>(max_dim));
  std::vector<int> v_buf(static_cast<size_t>(max_dim));
  std::vector<float> z_buf(static_cast<size_t>(max_dim) + 1u);

  // Pass 1: X
  for (int gz = 0; gz < nz; ++gz) {
    for (int gy = 0; gy < ny; ++gy) {
      float* row = &grid[grid_idx(0, gy, gz)];
      edt_1d(row, nx, line_out.data(), v_buf, z_buf);
      std::copy_n(line_out.data(), nx, row);
    }
  }

  // Pass 2: Y
  for (int gz = 0; gz < nz; ++gz) {
    for (int gx = 0; gx < nx; ++gx) {
      for (int gy = 0; gy < ny; ++gy) {
        line_in[static_cast<size_t>(gy)] = grid[grid_idx(gx, gy, gz)];
      }
      edt_1d(line_in.data(), ny, line_out.data(), v_buf, z_buf);
      for (int gy = 0; gy < ny; ++gy) {
        grid[grid_idx(gx, gy, gz)] = line_out[static_cast<size_t>(gy)];
      }
    }
  }

  // Pass 3: Z
  for (int gy = 0; gy < ny; ++gy) {
    for (int gx = 0; gx < nx; ++gx) {
      for (int gz = 0; gz < nz; ++gz) {
        line_in[static_cast<size_t>(gz)] = grid[grid_idx(gx, gy, gz)];
      }
      edt_1d(line_in.data(), nz, line_out.data(), v_buf, z_buf);
      for (int gz = 0; gz < nz; ++gz) {
        grid[grid_idx(gx, gy, gz)] = line_out[static_cast<size_t>(gz)];
      }
    }
  }

  for (const auto& bidx : block_indices) {
    auto* eb = esdf_layer.allocate_block(bidx);
    const int base_x = (bidx.x - min_b.x) * kVoxelsPerSide;
    const int base_y = (bidx.y - min_b.y) * kVoxelsPerSide;
    const int base_z = (bidx.z - min_b.z) * kVoxelsPerSide;

    for (int vx = 0; vx < kVoxelsPerSide; ++vx) {
      for (int vy = 0; vy < kVoxelsPerSide; ++vy) {
        for (int vz = 0; vz < kVoxelsPerSide; ++vz) {
          const size_t gi = grid_idx(base_x + vx, base_y + vy, base_z + vz);
          EsdfVoxel& ev = eb->at(vx, vy, vz);
          ev.observed = observed[gi];
          ev.is_inside = is_inside[gi];
          ev.is_site = is_site[gi];
          if (observed[gi] == 0u || grid[gi] >= kInfDistSq * 0.5f) {
            ev.squared_distance_vox = max_esdf_sq_vox;
            ev.distance_m = kEsdfUnknownDistance;
          } else {
            ev.squared_distance_vox = std::min(grid[gi], max_esdf_sq_vox);
            ev.distance_m = std::sqrt(ev.squared_distance_vox) * voxel_size;
          }
        }
      }
    }
  }
}

EsdfSlice2D extract_esdf_slice_2d(const EsdfLayer& esdf_layer, const EsdfIntegratorConfig& config) {
  EsdfSlice2D slice{};
  slice.voxel_size = esdf_layer.voxel_size();
  const auto block_indices = esdf_layer.get_all_block_indices();
  if (block_indices.empty()) {
    return slice;
  }

  int32_t min_bx = block_indices.front().x;
  int32_t max_bx = min_bx;
  int32_t min_by = block_indices.front().y;
  int32_t max_by = min_by;
  for (const auto& b : block_indices) {
    min_bx = std::min(min_bx, b.x);
    max_bx = std::max(max_bx, b.x);
    min_by = std::min(min_by, b.y);
    max_by = std::max(max_by, b.y);
  }

  slice.width = (max_bx - min_bx + 1) * kVoxelsPerSide;
  slice.height = (max_by - min_by + 1) * kVoxelsPerSide;
  slice.min_x = static_cast<float>(min_bx * kVoxelsPerSide) * slice.voxel_size;
  slice.min_y = static_cast<float>(min_by * kVoxelsPerSide) * slice.voxel_size;
  slice.distances.assign(static_cast<size_t>(slice.width) * static_cast<size_t>(slice.height),
                         kEsdfUnknownDistance);

  for (const auto& bidx : block_indices) {
    const auto* eb = esdf_layer.get_block(bidx);
    if (eb == nullptr)
      continue;

    for (int vz = 0; vz < kVoxelsPerSide; ++vz) {
      const float z_m =
          (static_cast<float>(bidx.z * kVoxelsPerSide + vz) + 0.5f) * slice.voxel_size;
      if (z_m < config.slice_min_z_m || z_m > config.slice_max_z_m) {
        continue;
      }
      for (int vy = 0; vy < kVoxelsPerSide; ++vy) {
        const int gy = (bidx.y - min_by) * kVoxelsPerSide + vy;
        for (int vx = 0; vx < kVoxelsPerSide; ++vx) {
          const EsdfVoxel& ev = eb->at(vx, vy, vz);
          if (ev.observed == 0u || ev.distance_m <= kEsdfUnknownDistance * 0.5f) {
            continue;
          }
          const int gx = (bidx.x - min_bx) * kVoxelsPerSide + vx;
          float& cell = slice.distances[static_cast<size_t>(gy) * static_cast<size_t>(slice.width) +
                                        static_cast<size_t>(gx)];
          // Signed distance (negative inside obstacles, 0.0 on sites, positive in freespace)
          // matching upstream esdf_slicer.cu L64-67.
          const float signed_d = (ev.is_inside != 0u) ? -ev.distance_m : ev.distance_m;
          if (cell <= kEsdfUnknownDistance * 0.5f) {
            cell = signed_d;
          } else {
            cell = std::min(cell, signed_d);
          }
        }
      }
    }
  }

  return slice;
}

}  // namespace vkblox::cpu_ref
