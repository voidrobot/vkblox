#pragma once

#include "qublox/core/types.hpp"

#include <cmath>

namespace qublox {

struct Lidar {
  int num_azimuth_divisions = 1024;
  int num_elevation_divisions = 16;
  float min_valid_range_m = 0.2f;
  float max_valid_range_m = 30.0f;
  float vertical_fov_rad = 0.5235987756f;  // 30 degrees default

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
};

}  // namespace qublox
