// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace qublox {

constexpr int kVoxelsPerSide = 8;
constexpr int kVoxelsPerBlock = kVoxelsPerSide * kVoxelsPerSide * kVoxelsPerSide;

struct Vec2f {
  float x = 0.0f;
  float y = 0.0f;
};

struct Vec3f {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;

  constexpr Vec3f operator+(const Vec3f& rhs) const { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
  constexpr Vec3f operator-(const Vec3f& rhs) const { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
  constexpr Vec3f operator*(float s) const { return {x * s, y * s, z * s}; }
  constexpr Vec3f operator/(float s) const { return {x / s, y / s, z / s}; }

  float norm() const { return std::sqrt(x * x + y * y + z * z); }
  float squared_norm() const { return x * x + y * y + z * z; }
};

struct Vec3i {
  int32_t x = 0;
  int32_t y = 0;
  int32_t z = 0;

  constexpr bool operator==(const Vec3i& rhs) const {
    return x == rhs.x && y == rhs.y && z == rhs.z;
  }
  constexpr bool operator!=(const Vec3i& rhs) const { return !(*this == rhs); }
  constexpr Vec3i operator+(const Vec3i& rhs) const { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
  constexpr Vec3i operator-(const Vec3i& rhs) const { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
};

using Index3D = Vec3i;

struct Index3DHash {
  size_t operator()(const Index3D& idx) const noexcept {
    // Spatial hash matching GPU shader convention (large primes).
    const uint64_t h1 = static_cast<uint64_t>(static_cast<uint32_t>(idx.x)) * 73856093ull;
    const uint64_t h2 = static_cast<uint64_t>(static_cast<uint32_t>(idx.y)) * 19349663ull;
    const uint64_t h3 = static_cast<uint64_t>(static_cast<uint32_t>(idx.z)) * 83492791ull;
    return static_cast<size_t>(h1 ^ h2 ^ h3);
  }
};

struct Quatf {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
  float w = 1.0f;
};

struct Mat3f {
  // Row-major 3x3 matrix.
  float m[3][3] = {
      {1.0f, 0.0f, 0.0f},
      {0.0f, 1.0f, 0.0f},
      {0.0f, 0.0f, 1.0f},
  };

  Vec3f operator*(const Vec3f& v) const {
    return {
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    };
  }

  Mat3f transpose() const {
    Mat3f out{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        out.m[r][c] = m[c][r];
      }
    }
    return out;
  }
};

struct Transform {
  Mat3f R{};
  Vec3f t{};

  static Transform identity() { return Transform{}; }

  static Transform from_translation_quaternion(const Vec3f& translation, const Quatf& q_raw) {
    const float n =
        std::sqrt(q_raw.x * q_raw.x + q_raw.y * q_raw.y + q_raw.z * q_raw.z + q_raw.w * q_raw.w);
    const float inv_n = (n > 0.0f) ? (1.0f / n) : 1.0f;
    const float x = q_raw.x * inv_n;
    const float y = q_raw.y * inv_n;
    const float z = q_raw.z * inv_n;
    const float w = q_raw.w * inv_n;

    Transform tf{};
    tf.R.m[0][0] = 1.0f - 2.0f * (y * y + z * z);
    tf.R.m[0][1] = 2.0f * (x * y - z * w);
    tf.R.m[0][2] = 2.0f * (x * z + y * w);
    tf.R.m[1][0] = 2.0f * (x * y + z * w);
    tf.R.m[1][1] = 1.0f - 2.0f * (x * x + z * z);
    tf.R.m[1][2] = 2.0f * (y * z - x * w);
    tf.R.m[2][0] = 2.0f * (x * z - y * w);
    tf.R.m[2][1] = 2.0f * (y * z + x * w);
    tf.R.m[2][2] = 1.0f - 2.0f * (x * x + y * y);
    tf.t = translation;
    return tf;
  }

  Vec3f transform_point(const Vec3f& p) const { return (R * p) + t; }

  Transform inverse() const {
    Transform inv{};
    inv.R = R.transpose();
    const Vec3f rt = inv.R * t;
    inv.t = {-rt.x, -rt.y, -rt.z};
    return inv;
  }
};

inline float block_size_from_voxel_size(float voxel_size_m) {
  return voxel_size_m * static_cast<float>(kVoxelsPerSide);
}

inline Index3D position_to_block_index(const Vec3f& pos_m, float voxel_size_m) {
  const float inv_block = 1.0f / block_size_from_voxel_size(voxel_size_m);
  return {
      static_cast<int32_t>(std::floor(pos_m.x * inv_block)),
      static_cast<int32_t>(std::floor(pos_m.y * inv_block)),
      static_cast<int32_t>(std::floor(pos_m.z * inv_block)),
  };
}

inline Vec3f voxel_origin_position(const Index3D& block_idx, int vx, int vy, int vz,
                                   float voxel_size_m) {
  return {
      static_cast<float>(block_idx.x * kVoxelsPerSide + vx) * voxel_size_m,
      static_cast<float>(block_idx.y * kVoxelsPerSide + vy) * voxel_size_m,
      static_cast<float>(block_idx.z * kVoxelsPerSide + vz) * voxel_size_m,
  };
}

inline Vec3f voxel_center_position(const Index3D& block_idx, int vx, int vy, int vz,
                                   float voxel_size_m) {
  return {
      (static_cast<float>(block_idx.x * kVoxelsPerSide + vx) + 0.5f) * voxel_size_m,
      (static_cast<float>(block_idx.y * kVoxelsPerSide + vy) + 0.5f) * voxel_size_m,
      (static_cast<float>(block_idx.z * kVoxelsPerSide + vz) + 0.5f) * voxel_size_m,
  };
}

// Matches upstream nvblox VoxelBlock voxels[x][y][z] layout (x-major, z-minor).
constexpr int linear_voxel_index(int vx, int vy, int vz) {
  return (vx * kVoxelsPerSide + vy) * kVoxelsPerSide + vz;
}

inline uint32_t pack_rgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a = 255u) {
  return static_cast<uint32_t>(r) | (static_cast<uint32_t>(g) << 8u) |
         (static_cast<uint32_t>(b) << 16u) | (static_cast<uint32_t>(a) << 24u);
}

inline void unpack_rgba8(uint32_t packed, uint8_t& r, uint8_t& g, uint8_t& b, uint8_t& a) {
  r = static_cast<uint8_t>(packed & 0xFFu);
  g = static_cast<uint8_t>((packed >> 8u) & 0xFFu);
  b = static_cast<uint8_t>((packed >> 16u) & 0xFFu);
  a = static_cast<uint8_t>((packed >> 24u) & 0xFFu);
}

}  // namespace qublox
