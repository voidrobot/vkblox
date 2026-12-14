// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "qublox/core/types.hpp"
#include "qublox/core/weighting_function.hpp"
#include "qublox/map/layer.hpp"
#include "qublox/sensors/camera.hpp"
#include "qublox/sensors/image.hpp"

#include <vector>

namespace qublox::cpu_ref {

// Default values aligned with upstream nvblox projective_integrator_params.h &
// view_calculator_params.h.
struct TsdfIntegratorConfig {
  float truncation_distance_vox = 4.0f;
  float max_integration_distance_m = 7.0f;
  float min_integration_distance_m = 0.1f;
  float max_weight = 5.0f;
  float invalid_depth_decay_factor = -1.0f;  // < 0 disables decay on invalid depth.
  int raycast_subsampling_factor = 4;        // Upstream ViewCalculator default.
  WeightingFunctionType weighting_type = WeightingFunctionType::kInverseSquareTsdfDistancePenalty;
  float color_measurement_weight = 0.8f;  // Upstream ProjectiveAppearanceIntegrator alpha.
};

// Default values aligned with upstream nvblox esdf_integrator_params.h (overridden in ROS node via
// nvblox_base.yaml).
struct EsdfIntegratorConfig {
  float min_tsdf_weight = 1e-4f;
  float max_site_distance_vox = 1.0f;
  float max_esdf_distance_m = 2.0f;
  float slice_min_z_m = 0.0f;
  float slice_max_z_m = 1.0f;
};

// Upstream-aligned ViewCalculator: casts 3D DDA rays from camera origin through subsampled
// depth pixels to (min(depth, max_integration_distance_m) + truncation_distance_m) and
// allocates only blocks intersected by the rays.
std::vector<Index3D> allocate_blocks_in_view_raycast(const DepthImage& depth, const Camera& camera,
                                                     const Transform& T_L_C,
                                                     const TsdfIntegratorConfig& config,
                                                     TsdfLayer& tsdf_layer);

// Integrates a depth image into the TSDF layer using upstream nvblox projective gather formula
// (raw projective fuse followed by truncation clamp and configurable WeightingFunction).
size_t integrate_depth_tsdf(const DepthImage& depth, const Camera& camera, const Transform& T_L_C,
                            const TsdfIntegratorConfig& config, TsdfLayer& tsdf_layer,
                            const MaskImage* dynamic_mask = nullptr);

// Integrates an RGBA8 color image into the color layer using upstream nvblox exponential filter.
size_t integrate_color(const ColorImage& color, const DepthImage& depth, const Camera& camera,
                       const Transform& T_L_C, const TsdfIntegratorConfig& config,
                       const TsdfLayer& tsdf_layer, ColorLayer& color_layer,
                       const MaskImage* dynamic_mask = nullptr);

// Computes exact 3D Euclidean Distance Field from the TSDF layer using upstream site criteria
// (is_inside = distance <= 0, is_site = is_inside && |distance| <= max_site_distance_m).
void compute_esdf_3d(const TsdfLayer& tsdf_layer, const EsdfIntegratorConfig& config,
                     EsdfLayer& esdf_layer);

// Extracts a 2D ESDF costmap slice over [slice_min_z_m, slice_max_z_m] from the 3D ESDF layer.
EsdfSlice2D extract_esdf_slice_2d(const EsdfLayer& esdf_layer, const EsdfIntegratorConfig& config);

}  // namespace qublox::cpu_ref
