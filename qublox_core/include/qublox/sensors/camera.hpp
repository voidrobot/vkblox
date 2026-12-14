// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "qublox/core/types.hpp"

#include <algorithm>
#include <array>
#include <limits>

namespace qublox {

struct Aabb {
  Vec3f min{
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::infinity(),
  };
  Vec3f max{
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
      -std::numeric_limits<float>::infinity(),
  };

  void extend(const Vec3f& p) {
    min.x = std::min(min.x, p.x);
    min.y = std::min(min.y, p.y);
    min.z = std::min(min.z, p.z);
    max.x = std::max(max.x, p.x);
    max.y = std::max(max.y, p.y);
    max.z = std::max(max.z, p.z);
  }
};

struct Camera {
  float fx = 0.0f;
  float fy = 0.0f;
  float cx = 0.0f;
  float cy = 0.0f;
  int width = 0;
  int height = 0;

  bool project(const Vec3f& p_C, Vec2f& uv_out) const {
    if (p_C.z <= 0.0f) {
      return false;
    }
    const float inv_z = 1.0f / p_C.z;
    uv_out.x = fx * p_C.x * inv_z + cx;
    uv_out.y = fy * p_C.y * inv_z + cy;
    return uv_out.x >= 0.0f && uv_out.x < static_cast<float>(width) &&
           uv_out.y >= 0.0f && uv_out.y < static_cast<float>(height);
  }

  Vec3f unproject(float u, float v, float depth_m) const {
    return {
        (u - cx) * depth_m / fx,
        (v - cy) * depth_m / fy,
        depth_m,
    };
  }

  Aabb compute_frustum_aabb(
      const Transform& T_L_C, float min_depth_m, float max_depth_m) const {
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    const std::array<Vec2f, 4> corners = {
        Vec2f{0.0f, 0.0f},
        Vec2f{w, 0.0f},
        Vec2f{0.0f, h},
        Vec2f{w, h},
    };
    Aabb aabb{};
    for (const auto& c : corners) {
      aabb.extend(T_L_C.transform_point(unproject(c.x, c.y, min_depth_m)));
      aabb.extend(T_L_C.transform_point(unproject(c.x, c.y, max_depth_m)));
    }
    return aabb;
  }
};

}  // namespace qublox
