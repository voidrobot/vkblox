// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <cmath>
#include <cstdint>

namespace vkblox {

// Matches upstream nvblox WeightingFunctionType enum and formulas
// (reference/nvblox/nvblox/include/nvblox/integrators/internal/impl/weighting_function_impl.h).
enum class WeightingFunctionType : uint32_t {
  kConstantWeight = 0u,
  kConstantDropoffWeight = 1u,
  kInverseSquareWeight = 2u,
  kInverseSquareDropoffWeight = 3u,
  kInverseSquareTsdfDistancePenalty = 4u,
  kLinearWithMax = 5u,
};

constexpr float kWeightEpsilon = 1e-2f;

inline float compute_dropoff(float measured_depth, float voxel_depth, float truncation_distance) {
  if (truncation_distance <= kWeightEpsilon) {
    return 0.0f;
  }
  if (voxel_depth > measured_depth) {
    const float voxel_distance_to_surface = voxel_depth - measured_depth;
    if (voxel_distance_to_surface > truncation_distance) {
      return 0.0f;
    }
    return (truncation_distance - voxel_distance_to_surface) / truncation_distance;
  }
  return 1.0f;
}

inline float compute_inverse_square(float measured_depth, float voxel_depth,
                                    float truncation_distance) {
  if (voxel_depth <= kWeightEpsilon) {
    return 1.0f;
  }
  if (voxel_depth - measured_depth >= truncation_distance) {
    return 0.0f;
  }
  return 1.0f / (voxel_depth * voxel_depth);
}

inline float compute_tsdf_distance_penalty(float measured_depth, float voxel_depth,
                                           float truncation_distance) {
  const float tsdf_distance = measured_depth - voxel_depth;
  if (std::abs(tsdf_distance) >= truncation_distance) {
    return 0.1f;
  }
  return 1.0f;
}

inline float compute_linear_with_max(float voxel_depth) {
  return (voxel_depth > 1.0f) ? (1.0f / voxel_depth) : 1.0f;
}

inline float evaluate_weighting_function(WeightingFunctionType type, float measured_depth,
                                         float voxel_depth, float truncation_distance) {
  switch (type) {
    case WeightingFunctionType::kConstantWeight:
      return 1.0f;
    case WeightingFunctionType::kConstantDropoffWeight:
      return compute_dropoff(measured_depth, voxel_depth, truncation_distance);
    case WeightingFunctionType::kInverseSquareWeight:
      return compute_inverse_square(measured_depth, voxel_depth, truncation_distance);
    case WeightingFunctionType::kInverseSquareDropoffWeight:
      return compute_inverse_square(measured_depth, voxel_depth, truncation_distance) *
             compute_dropoff(measured_depth, voxel_depth, truncation_distance);
    case WeightingFunctionType::kInverseSquareTsdfDistancePenalty:
      return compute_inverse_square(measured_depth, voxel_depth, truncation_distance) *
             compute_tsdf_distance_penalty(measured_depth, voxel_depth, truncation_distance);
    case WeightingFunctionType::kLinearWithMax:
      return compute_linear_with_max(voxel_depth);
    default:
      return 1.0f;
  }
}

}  // namespace vkblox
