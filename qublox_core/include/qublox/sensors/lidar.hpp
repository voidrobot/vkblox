// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "qublox/core/types.hpp"
#include "qublox/sensors/image.hpp"

#include <cmath>
#include <vector>

namespace qublox {

struct Lidar {
  int num_azimuth_divisions = 1024;
  int num_elevation_divisions = 16;
  float min_valid_range_m = 0.2f;
  float max_valid_range_m = 30.0f;
  float vertical_fov_rad = 0.5235987756f;  // 30 degrees default

  float rads_per_pixel_azimuth() const {
    return 6.28318530718f / static_cast<float>(num_azimuth_divisions);
  }

  float rads_per_pixel_elevation() const {
    return vertical_fov_rad / static_cast<float>(num_elevation_divisions);
  }

  float start_polar_angle_rad() const {
    return 1.57079632679f - 0.5f * vertical_fov_rad;
  }

  float start_azimuth_angle_rad() const {
    return 0.0f;
  }

  bool project(const Vec3f& p_C, Vec2f& uv_out, float& range_out) const {
    range_out = p_C.norm();
    if (range_out < min_valid_range_m || range_out > max_valid_range_m) {
      return false;
    }
    const float azimuth = std::atan2(p_C.y, p_C.x);
    const float elevation = std::asin(p_C.z / range_out);
    const float half_vfov = 0.5f * vertical_fov_rad;
    if (elevation < -half_vfov || elevation > half_vfov) {
      return false;
    }
    constexpr float kTwoPi = 6.28318530718f;
    float u_norm = (azimuth < 0.0f ? (azimuth + kTwoPi) : azimuth) / kTwoPi;
    float v_norm = (half_vfov - elevation) / vertical_fov_rad;
    uv_out.x = u_norm * static_cast<float>(num_azimuth_divisions);
    uv_out.y = v_norm * static_cast<float>(num_elevation_divisions);
    return true;
  }

  Vec3f unproject(float u, float v, float range_m) const {
    const float azimuth = (u + 0.5f) * rads_per_pixel_azimuth() + start_azimuth_angle_rad();
    const float polar = (v + 0.5f) * rads_per_pixel_elevation() + start_polar_angle_rad();
    const float sin_p = std::sin(polar);
    return {
        range_m * std::cos(azimuth) * sin_p,
        range_m * std::sin(azimuth) * sin_p,
        range_m * std::cos(polar),
    };
  }

  DepthImage pointcloud_to_depth_image(const std::vector<Vec3f>& points) const {
    DepthImage img{};
    img.width = num_azimuth_divisions;
    img.height = num_elevation_divisions;
    img.data.assign(static_cast<size_t>(img.width) * static_cast<size_t>(img.height), 0.0f);

    for (const auto& p : points) {
      Vec2f uv{};
      float r = 0.0f;
      if (!project(p, uv, r)) {
        continue;
      }
      const int u = std::min(img.width - 1, std::max(0, static_cast<int>(uv.x)));
      const int v = std::min(img.height - 1, std::max(0, static_cast<int>(uv.y)));
      float& cell = img.data[static_cast<size_t>(v) * static_cast<size_t>(img.width) +
                             static_cast<size_t>(u)];
      if (cell <= 0.0f || r < cell) {
        cell = r;
      }
    }
    return img;
  }
};

}  // namespace qublox
