// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <cstdint>

namespace vkblox {

// 8-byte aligned to match Vulkan std430 SSBO layout and upstream nvblox::TsdfVoxel.
struct alignas(8) TsdfVoxel {
  float distance = 0.0f;  // Signed projective distance in meters (truncated).
  float weight = 0.0f;    // Accumulated observation weight.
};

static_assert(sizeof(TsdfVoxel) == 8, "TsdfVoxel must be 8 bytes for GPU SSBO layout.");

struct alignas(8) ColorVoxel {
  uint32_t rgba_packed = 0u;  // RGBA8 packed (R in LSB; Adreno VK_KHR_8bit_storage=NO).
  float weight = 0.0f;
};

static_assert(sizeof(ColorVoxel) == 8, "ColorVoxel must be 8 bytes for GPU SSBO layout.");

constexpr float kEsdfUnknownDistance = -1000.0f;
constexpr float kEsdfUnknownDistanceOptimistic = 1000.0f;

// Aligned with upstream nvblox::EsdfVoxel semantics.
struct EsdfVoxel {
  float squared_distance_vox = 0.0f;        // Squared Euclidean distance in voxel units.
  float distance_m = kEsdfUnknownDistance;  // Unsigned distance in meters (or unknown sentinel).
  uint8_t is_inside = 0u;                   // 1 if TSDF distance <= 0.0f.
  uint8_t is_site = 0u;                     // 1 if is_inside && |tsdf| <= max_site_distance_m.
  uint8_t observed = 0u;                    // 1 if TSDF weight >= min_weight.
};

}  // namespace vkblox
