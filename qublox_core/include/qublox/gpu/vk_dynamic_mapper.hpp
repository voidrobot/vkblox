// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "qublox/gpu/vk_esdf_mesh.hpp"
#include "qublox/gpu/vk_tsdf_mapper.hpp"
#include "qublox/vulkan/paged_slab_pool.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <cstdint>
#include <vector>

namespace qublox::gpu {

// Default probabilities and timings aligned with upstream nvblox
// (nvblox_segmentation.yaml: free=0.3, occupied=0.9, free_decay=0.55, occ_decay=0.30).
struct DynamicLayerConfig {
  float free_region_occupancy_probability = 0.3f;
  float occupied_region_occupancy_probability = 0.9f;
  float min_occupancy_probability = 0.01f;
  float max_occupancy_probability = 0.99f;

  float free_region_decay_probability = 0.55f;
  float occupied_region_decay_probability = 0.30f;
  bool occupancy_decay_to_free = false;

  float max_tsdf_distance_for_occupancy_m = 0.15f;
  uint32_t min_duration_since_occupied_for_freespace_ms = 1000u;
  uint32_t min_consecutive_occupancy_duration_for_reset_ms = 2000u;
  uint32_t max_unobserved_to_keep_consecutive_occupancy_ms = 200u;
  bool check_neighborhood = true;
};

enum class Slice2DMode : uint32_t {
  kStaticOnly = 0u,
  kCombined = 1u,
  kDynamicOnly = 2u,
};

class VulkanDynamicLayer {
 public:
  VulkanDynamicLayer(const vk::VulkanContext& ctx, uint32_t initial_blocks = vk::kBlocksPerChunk,
                     const DynamicLayerConfig& config = {});
  ~VulkanDynamicLayer();

  VulkanDynamicLayer(const VulkanDynamicLayer&) = delete;
  VulkanDynamicLayer& operator=(const VulkanDynamicLayer&) = delete;

  void sync_capacity(uint32_t required_blocks);
  void reset();
  // Clears occupancy and freespace voxels for pool slots recycled by
  // VulkanTsdfMapper::decay_blocks().
  void clear_slots(const std::vector<uint32_t>& slots);

  // Integrates dynamic-masked depth pixels into the dynamic Occupancy pool
  // (must be called after mapper.integrate_depth(..., &dynamic_mask)).
  double integrate_dynamic_occupancy(const VulkanTsdfMapper& mapper, bool mask_only = true);

  // Linearly decays dynamic Occupancy log-odds toward 0.0 (p=0.5) to eliminate ghosting.
  double decay_dynamic_occupancy(const VulkanTsdfMapper& mapper);

  // Updates high-confidence Freespace state machine from the static TSDF layer.
  // When visible_only is true, updates only blocks in the current camera view (upstream parity).
  double update_freespace(const VulkanTsdfMapper& mapper, uint32_t current_time_ms, uint32_t dt_ms,
                          float min_tsdf_weight = 1e-4f, bool visible_only = false);

  // Computes combined 3D ESDF from static TSDF (filtered by Freespace) + dynamic Occupancy.
  EsdfStats compute_combined_esdf_3d(const VulkanTsdfMapper& mapper,
                                     VulkanEsdfIntegrator& esdf_integrator,
                                     const cpu_ref::EsdfIntegratorConfig& esdf_config,
                                     uint32_t max_propagation_iters = 16u);

  // Fast Nav2 2D ESDF slice (upstream integrateSlice equivalent):
  // Z-column extremum squash + 2-pass exact separable 2D EDT (signed is_inside) in a SINGLE
  // vkQueueSubmit!
  EsdfSlice2D compute_fast_slice_2d(const VulkanTsdfMapper& mapper,
                                    const cpu_ref::EsdfIntegratorConfig& esdf_config,
                                    Slice2DMode mode, double* gpu_ms_out = nullptr,
                                    float unknown_value = kEsdfUnknownDistance);

  EsdfSlice2D compute_fast_slice_2d(const VulkanTsdfMapper& mapper,
                                    const cpu_ref::EsdfIntegratorConfig& esdf_config,
                                    bool use_dynamic = true, double* gpu_ms_out = nullptr,
                                    float unknown_value = kEsdfUnknownDistance) {
    return compute_fast_slice_2d(mapper, esdf_config,
                                 use_dynamic ? Slice2DMode::kCombined : Slice2DMode::kStaticOnly,
                                 gpu_ms_out, unknown_value);
  }

  // Upstream esdf_slicer.cu L215-234 equivalent: element-wise minimum fusion of static & dynamic
  // slices.
  static EsdfSlice2D merge_slices_elementwise_min(const EsdfSlice2D& a, const EsdfSlice2D& b,
                                                  float unknown_value = kEsdfUnknownDistance);

  // Counts currently occupied voxels (log_odds > 0) in the dynamic Occupancy layer.
  size_t count_dynamic_occupied_voxels(const VulkanTsdfMapper& mapper) const;
  size_t count_high_confidence_freespace_voxels(const VulkanTsdfMapper& mapper) const;

  // Extracts world-space centers of currently occupied dynamic voxels (log_odds > 0).
  void extract_dynamic_occupied_points(const VulkanTsdfMapper& mapper,
                                       std::vector<Vec3f>& out_points) const;

 private:
  const vk::VulkanContext& ctx_;
  uint32_t capacity_blocks_ = vk::kBlocksPerChunk;
  DynamicLayerConfig config_;

  vk::ComputePipeline pipe_occ_integrate_{};
  vk::ComputePipeline pipe_occ_decay_{};
  vk::ComputePipeline pipe_freespace_update_{};
  vk::ComputePipeline pipe_esdf_init_combined_{};
  vk::ComputePipeline pipe_esdf_squash_2d_{};
  vk::ComputePipeline pipe_esdf_edt_2d_{};

  vk::Buffer buf_linear_slots_{};
  vk::PagedSlabPool occ_pool_;
  vk::PagedSlabPool freespace_pool_;
  vk::Buffer buf_2d_tmp0_{};
  vk::Buffer buf_2d_tmp1_{};
  size_t slice_2d_cap_ = 0u;
};

}  // namespace qublox::gpu
