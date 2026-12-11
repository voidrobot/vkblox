#include "qublox/gpu/vk_dynamic_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace qublox::gpu {

namespace {

float prob_to_log_odds(float p) {
  const float clamped = std::clamp(p, 1e-5f, 1.0f - 1e-5f);
  return std::log(clamped / (1.0f - clamped));
}

double timing_ms(const vk::DispatchTiming& t) {
  return (t.gpu_ms >= 0.0) ? t.gpu_ms : t.host_ms;
}

}  // namespace

VulkanDynamicLayer::VulkanDynamicLayer(
    const vk::VulkanContext& ctx,
    uint32_t max_blocks,
    const DynamicLayerConfig& config)
    : ctx_(ctx), max_blocks_(max_blocks), config_(config) {
  pipe_occ_integrate_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/occupancy_integrate.comp.spv"), 6, 20);
  pipe_occ_decay_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/occupancy_decay.comp.spv"), 2, 8);
  pipe_freespace_update_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/freespace_update.comp.spv"), 3, 24);
  pipe_esdf_init_combined_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("esdf/esdf_init_combined.comp.spv"), 5, 16);

  buf_active_slots_ = ctx_.create_storage_buffer(max_blocks_ * sizeof(uint32_t), true);
  buf_occ_pool_ = ctx_.create_storage_buffer(
      static_cast<VkDeviceSize>(max_blocks_) * kVoxelsPerBlock * sizeof(float), true);
  buf_freespace_pool_ = ctx_.create_storage_buffer(
      static_cast<VkDeviceSize>(max_blocks_) * kVoxelsPerBlock * 4u * sizeof(uint32_t), true);

  reset();
}

VulkanDynamicLayer::~VulkanDynamicLayer() {
  ctx_.destroy_buffer(buf_freespace_pool_);
  ctx_.destroy_buffer(buf_occ_pool_);
  ctx_.destroy_buffer(buf_active_slots_);

  ctx_.destroy_compute_pipeline(pipe_esdf_init_combined_);
  ctx_.destroy_compute_pipeline(pipe_freespace_update_);
  ctx_.destroy_compute_pipeline(pipe_occ_decay_);
  ctx_.destroy_compute_pipeline(pipe_occ_integrate_);
}

void VulkanDynamicLayer::reset() {
  std::memset(buf_occ_pool_.mapped, 0, buf_occ_pool_.size);
  std::memset(buf_freespace_pool_.mapped, 0, buf_freespace_pool_.size);
}

double VulkanDynamicLayer::integrate_dynamic_occupancy(
    const VulkanTsdfMapper& mapper, bool mask_only) {
  const uint32_t visible = mapper.last_visible_count();
  if (visible == 0u) {
    return 0.0;
  }

  struct OccPush {
    float free_lo;
    float occ_lo;
    float min_lo;
    float max_lo;
    uint32_t mask_only;
  } pc{
      prob_to_log_odds(config_.free_region_occupancy_probability),
      prob_to_log_odds(config_.occupied_region_occupancy_probability),
      prob_to_log_odds(config_.min_occupancy_probability),
      prob_to_log_odds(config_.max_occupancy_probability),
      mask_only ? 1u : 0u,
  };

  return timing_ms(ctx_.dispatch_sync(
      pipe_occ_integrate_,
      {&mapper.depth_buffer(), &mapper.mask_buffer(), &mapper.visible_slots_buffer(),
       &mapper.block_meta_buffer(), &buf_occ_pool_, &mapper.frame_params_buffer()},
      &pc,
      sizeof(pc),
      visible));
}

double VulkanDynamicLayer::decay_dynamic_occupancy(const VulkanTsdfMapper& mapper) {
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return 0.0;
  }
  const uint32_t count = static_cast<uint32_t>(std::min<size_t>(active_slots.size(), max_blocks_));
  std::memcpy(buf_active_slots_.mapped, active_slots.data(), count * sizeof(uint32_t));

  struct DecayPush {
    float occ_decay_lo;
    float free_decay_lo;
  } pc{
      prob_to_log_odds(config_.occupied_region_decay_probability),
      prob_to_log_odds(config_.free_region_decay_probability),
  };

  return timing_ms(ctx_.dispatch_sync(
      pipe_occ_decay_,
      {&buf_active_slots_, &buf_occ_pool_},
      &pc,
      sizeof(pc),
      count));
}

double VulkanDynamicLayer::update_freespace(
    const VulkanTsdfMapper& mapper,
    uint32_t current_time_ms,
    uint32_t dt_ms,
    float min_tsdf_weight) {
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return 0.0;
  }
  const uint32_t count = static_cast<uint32_t>(std::min<size_t>(active_slots.size(), max_blocks_));
  std::memcpy(buf_active_slots_.mapped, active_slots.data(), count * sizeof(uint32_t));

  struct FsPush {
    uint32_t current_time_ms;
    uint32_t dt_ms;
    uint32_t min_dur_freespace_ms;
    uint32_t min_consec_occ_reset_ms;
    float max_tsdf_dist_occ_m;
    float min_tsdf_weight;
  } pc{
      current_time_ms,
      dt_ms,
      config_.min_duration_since_occupied_for_freespace_ms,
      config_.min_consecutive_occupancy_duration_for_reset_ms,
      config_.max_tsdf_distance_for_occupancy_m,
      min_tsdf_weight,
  };

  return timing_ms(ctx_.dispatch_sync(
      pipe_freespace_update_,
      {&buf_active_slots_, &mapper.tsdf_pool_buffer(), &buf_freespace_pool_},
      &pc,
      sizeof(pc),
      count));
}

EsdfStats VulkanDynamicLayer::compute_combined_esdf_3d(
    const VulkanTsdfMapper& mapper,
    VulkanEsdfIntegrator& esdf_integrator,
    const cpu_ref::EsdfIntegratorConfig& esdf_config,
    uint32_t max_propagation_iters) {
  EsdfStats stats{};
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return stats;
  }
  const uint32_t count = static_cast<uint32_t>(
      std::min<size_t>({active_slots.size(), max_blocks_, esdf_integrator.max_blocks()}));
  std::memcpy(esdf_integrator.active_slots_buffer().mapped,
              active_slots.data(),
              count * sizeof(uint32_t));

  const float voxel_size = mapper.config().voxel_size_m;
  const float max_vox = esdf_config.max_esdf_distance_m / voxel_size;
  const uint32_t max_dist_sq_vox =
      std::min<uint32_t>(0x00FFFFFEu, static_cast<uint32_t>(std::ceil(max_vox * max_vox)));

  struct CombinedInitPush {
    float min_tsdf_weight;
    float max_site_distance_m;
    uint32_t max_dist_sq_vox;
    float dyn_occ_threshold_lo;
  } pc{
      esdf_config.min_tsdf_weight,
      esdf_config.max_site_distance_vox * voxel_size,
      max_dist_sq_vox,
      0.0f,
  };

  stats.active_blocks = count;
  stats.total_gpu_ms += timing_ms(ctx_.dispatch_sync(
      pipe_esdf_init_combined_,
      {&esdf_integrator.active_slots_buffer(), &mapper.tsdf_pool_buffer(), &buf_occ_pool_,
       &buf_freespace_pool_, &esdf_integrator.esdf_pool_buffer()},
      &pc,
      sizeof(pc),
      count));

  const auto sweep_stats = esdf_integrator.sweep_and_propagate(
      mapper, count, max_dist_sq_vox, max_propagation_iters);
  stats.propagation_iters = sweep_stats.propagation_iters;
  stats.total_gpu_ms += sweep_stats.total_gpu_ms;
  return stats;
}

size_t VulkanDynamicLayer::count_dynamic_occupied_voxels(const VulkanTsdfMapper& mapper) const {
  const auto active_slots = mapper.collect_active_slots();
  const auto* occ = static_cast<const float*>(buf_occ_pool_.mapped);
  size_t count = 0;
  for (uint32_t slot : active_slots) {
    if (slot >= max_blocks_) continue;
    const float* base = occ + static_cast<size_t>(slot) * kVoxelsPerBlock;
    for (int i = 0; i < kVoxelsPerBlock; ++i) {
      if (base[i] > 0.0f) {
        ++count;
      }
    }
  }
  return count;
}

size_t VulkanDynamicLayer::count_high_confidence_freespace_voxels(
    const VulkanTsdfMapper& mapper) const {
  const auto active_slots = mapper.collect_active_slots();
  const auto* fs = static_cast<const uint32_t*>(buf_freespace_pool_.mapped);
  size_t count = 0;
  for (uint32_t slot : active_slots) {
    if (slot >= max_blocks_) continue;
    const uint32_t* base = fs + static_cast<size_t>(slot) * kVoxelsPerBlock * 4u;
    for (int i = 0; i < kVoxelsPerBlock; ++i) {
      if (base[i * 4 + 3] != 0u && base[i * 4 + 2] != 0u) {
        ++count;
      }
    }
  }
  return count;
}

}  // namespace qublox::gpu
