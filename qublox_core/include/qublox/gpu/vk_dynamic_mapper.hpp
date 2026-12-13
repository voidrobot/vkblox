#pragma once

#include "qublox/gpu/vk_esdf_mesh.hpp"
#include "qublox/gpu/vk_tsdf_mapper.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <cstdint>

namespace qublox::gpu {

// Default probabilities and timings aligned with upstream nvblox:
// occupancy_integrator_params.h, occupancy_decay_integrator_params.h, freespace_integrator_params.h.
struct DynamicLayerConfig {
  float free_region_occupancy_probability = 0.3f;
  float occupied_region_occupancy_probability = 0.7f;
  float min_occupancy_probability = 0.01f;
  float max_occupancy_probability = 0.99f;

  float free_region_decay_probability = 0.55f;
  float occupied_region_decay_probability = 0.4f;

  float max_tsdf_distance_for_occupancy_m = 0.15f;
  uint32_t min_duration_since_occupied_for_freespace_ms = 1000u;
  uint32_t min_consecutive_occupancy_duration_for_reset_ms = 2000u;
};

class VulkanDynamicLayer {
 public:
  VulkanDynamicLayer(
      const vk::VulkanContext& ctx,
      uint32_t max_blocks = 8192u,
      const DynamicLayerConfig& config = {});
  ~VulkanDynamicLayer();

  VulkanDynamicLayer(const VulkanDynamicLayer&) = delete;
  VulkanDynamicLayer& operator=(const VulkanDynamicLayer&) = delete;

  void reset();

  // Integrates dynamic-masked depth pixels into the dynamic Occupancy pool
  // (must be called after mapper.integrate_depth(..., &dynamic_mask)).
  double integrate_dynamic_occupancy(
      const VulkanTsdfMapper& mapper,
      bool mask_only = true);

  // Linearly decays dynamic Occupancy log-odds toward 0.0 (p=0.5) to eliminate ghosting.
  double decay_dynamic_occupancy(const VulkanTsdfMapper& mapper);

  // Updates high-confidence Freespace state machine from the static TSDF layer.
  double update_freespace(
      const VulkanTsdfMapper& mapper,
      uint32_t current_time_ms,
      uint32_t dt_ms,
      float min_tsdf_weight = 1e-4f);

  // Computes combined 3D ESDF from static TSDF (filtered by Freespace) + dynamic Occupancy.
  EsdfStats compute_combined_esdf_3d(
      const VulkanTsdfMapper& mapper,
      VulkanEsdfIntegrator& esdf_integrator,
      const cpu_ref::EsdfIntegratorConfig& esdf_config,
      uint32_t max_propagation_iters = 16u);

  // Fast Nav2 2D ESDF slice (upstream integrateSlice equivalent):
  // Z-column squash + 2-pass exact separable 2D EDT in a SINGLE vkQueueSubmit!
  EsdfSlice2D compute_fast_slice_2d(
      const VulkanTsdfMapper& mapper,
      const cpu_ref::EsdfIntegratorConfig& esdf_config,
      bool use_dynamic = true,
      double* gpu_ms_out = nullptr);

  // Counts currently occupied voxels (log_odds > 0) in the dynamic Occupancy layer.
  size_t count_dynamic_occupied_voxels(const VulkanTsdfMapper& mapper) const;
  size_t count_high_confidence_freespace_voxels(const VulkanTsdfMapper& mapper) const;

  // Extracts world-space centers of currently occupied dynamic voxels (log_odds > 0).
  void extract_dynamic_occupied_points(
      const VulkanTsdfMapper& mapper,
      std::vector<Vec3f>& out_points) const;

 private:
  const vk::VulkanContext& ctx_;
  uint32_t max_blocks_ = 8192u;
  DynamicLayerConfig config_;

  vk::ComputePipeline pipe_occ_integrate_{};
  vk::ComputePipeline pipe_occ_decay_{};
  vk::ComputePipeline pipe_freespace_update_{};
  vk::ComputePipeline pipe_esdf_init_combined_{};
  vk::ComputePipeline pipe_esdf_squash_2d_{};
  vk::ComputePipeline pipe_esdf_edt_2d_{};

  vk::Buffer buf_active_slots_{};
  vk::Buffer buf_linear_slots_{};
  vk::Buffer buf_occ_pool_{};
  vk::Buffer buf_freespace_pool_{};
  vk::Buffer buf_2d_tmp0_{};
  vk::Buffer buf_2d_tmp1_{};
  size_t slice_2d_cap_ = 0u;
};

}  // namespace qublox::gpu
