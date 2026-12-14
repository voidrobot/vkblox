// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/gpu/vk_dynamic_mapper.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace vkblox::gpu {

namespace {

float prob_to_log_odds(float p) {
  const float clamped = std::clamp(p, 1e-5f, 1.0f - 1e-5f);
  return std::log(clamped / (1.0f - clamped));
}

double timing_ms(const vk::DispatchTiming& t) {
  return (t.gpu_ms >= 0.0) ? t.gpu_ms : t.host_ms;
}

}  // namespace

VulkanDynamicLayer::VulkanDynamicLayer(const vk::VulkanContext& ctx, uint32_t initial_blocks,
                                       const DynamicLayerConfig& config)
    : ctx_(ctx),
      capacity_blocks_(initial_blocks == 0u ? vk::kBlocksPerChunk : initial_blocks),
      config_(config) {
  pipe_occ_integrate_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/occupancy_integrate.comp.spv"), 6, 20);
  pipe_occ_decay_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/occupancy_decay.comp.spv"), 2, 12);
  pipe_freespace_update_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("integrators/freespace_update.comp.spv"), 3, 32);
  pipe_esdf_init_combined_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("esdf/esdf_init_combined.comp.spv"), 5, 16);
  pipe_esdf_squash_2d_ =
      ctx_.create_compute_pipeline(vk::resolve_shader_path("esdf/esdf_squash_2d.comp.spv"), 6, 48);
  pipe_esdf_edt_2d_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("esdf/esdf_edt_2d_pass.comp.spv"), 2, 28);

  occ_pool_.init(ctx_, kVoxelsPerBlock * sizeof(float), capacity_blocks_);
  freespace_pool_.init(ctx_, kVoxelsPerBlock * 4u * sizeof(uint32_t), capacity_blocks_);
  capacity_blocks_ = occ_pool_.capacity_blocks();

  buf_linear_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  auto* lin = static_cast<uint32_t*>(buf_linear_slots_.mapped);
  for (uint32_t i = 0u; i < capacity_blocks_; ++i) {
    lin[i] = i;
  }

  slice_2d_cap_ = size_t{512} * size_t{512};
  buf_2d_tmp0_ = ctx_.create_storage_buffer(slice_2d_cap_ * sizeof(uint32_t), true);
  buf_2d_tmp1_ = ctx_.create_storage_buffer(slice_2d_cap_ * sizeof(uint32_t), true);

  reset();
}

VulkanDynamicLayer::~VulkanDynamicLayer() {
  ctx_.destroy_buffer(buf_2d_tmp1_);
  ctx_.destroy_buffer(buf_2d_tmp0_);
  freespace_pool_.destroy();
  occ_pool_.destroy();
  ctx_.destroy_buffer(buf_linear_slots_);

  ctx_.destroy_compute_pipeline(pipe_esdf_edt_2d_);
  ctx_.destroy_compute_pipeline(pipe_esdf_squash_2d_);
  ctx_.destroy_compute_pipeline(pipe_esdf_init_combined_);
  ctx_.destroy_compute_pipeline(pipe_freespace_update_);
  ctx_.destroy_compute_pipeline(pipe_occ_decay_);
  ctx_.destroy_compute_pipeline(pipe_occ_integrate_);
}

void VulkanDynamicLayer::sync_capacity(uint32_t required_blocks) {
  if (required_blocks <= capacity_blocks_) {
    return;
  }
  occ_pool_.ensure_capacity(required_blocks);
  freespace_pool_.ensure_capacity(required_blocks);
  capacity_blocks_ = occ_pool_.capacity_blocks();

  ctx_.destroy_buffer(buf_linear_slots_);
  buf_linear_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  auto* lin = static_cast<uint32_t*>(buf_linear_slots_.mapped);
  for (uint32_t i = 0u; i < capacity_blocks_; ++i) {
    lin[i] = i;
  }
}

void VulkanDynamicLayer::reset() {
  occ_pool_.zero_all();
  freespace_pool_.zero_all();
}

void VulkanDynamicLayer::clear_slots(const std::vector<uint32_t>& slots) {
  for (uint32_t slot : slots) {
    if (slot < capacity_blocks_) {
      occ_pool_.zero_slot(slot);
      freespace_pool_.zero_slot(slot);
    }
  }
}

double VulkanDynamicLayer::integrate_dynamic_occupancy(const VulkanTsdfMapper& mapper,
                                                       bool mask_only) {
  sync_capacity(mapper.capacity_blocks());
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
       &mapper.block_meta_buffer(), &occ_pool_.chunk_ptrs_buffer(), &mapper.frame_params_buffer()},
      &pc, sizeof(pc), visible));
}

double VulkanDynamicLayer::decay_dynamic_occupancy(const VulkanTsdfMapper& mapper) {
  sync_capacity(mapper.capacity_blocks());
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return 0.0;
  }
  const auto count = static_cast<uint32_t>(active_slots.size());
  std::memcpy(buf_linear_slots_.mapped, active_slots.data(), count * sizeof(uint32_t));

  struct DecayPush {
    float occ_decay_lo;
    float free_decay_lo;
    float decay_to_lo;
  } pc{
      prob_to_log_odds(config_.occupied_region_decay_probability),
      prob_to_log_odds(config_.free_region_decay_probability),
      config_.occupancy_decay_to_free ? prob_to_log_odds(0.45f) : 0.0f,
  };

  return timing_ms(ctx_.dispatch_sync(pipe_occ_decay_,
                                      {&buf_linear_slots_, &occ_pool_.chunk_ptrs_buffer()}, &pc,
                                      sizeof(pc), count));
}

double VulkanDynamicLayer::update_freespace(const VulkanTsdfMapper& mapper,
                                            uint32_t current_time_ms, uint32_t dt_ms,
                                            float min_tsdf_weight, bool visible_only) {
  sync_capacity(mapper.capacity_blocks());
  const vk::Buffer* slots_buf = &buf_linear_slots_;
  uint32_t count = 0u;
  if (visible_only) {
    count = mapper.last_visible_count();
    if (count == 0u) {
      return 0.0;
    }
    slots_buf = &mapper.visible_slots_buffer();
  } else {
    const auto active_slots = mapper.collect_active_slots();
    if (active_slots.empty()) {
      return 0.0;
    }
    count = static_cast<uint32_t>(active_slots.size());
    std::memcpy(buf_linear_slots_.mapped, active_slots.data(), count * sizeof(uint32_t));
  }

  struct FsPush {
    uint32_t current_time_ms;
    uint32_t dt_ms;
    uint32_t min_dur_freespace_ms;
    uint32_t min_consec_occ_reset_ms;
    uint32_t max_unobserved_keep_consec_ms;
    float max_tsdf_dist_occ_m;
    float min_tsdf_weight;
    uint32_t check_neighborhood;
  } pc{
      current_time_ms,
      dt_ms,
      config_.min_duration_since_occupied_for_freespace_ms,
      config_.min_consecutive_occupancy_duration_for_reset_ms,
      config_.max_unobserved_to_keep_consecutive_occupancy_ms,
      config_.max_tsdf_distance_for_occupancy_m,
      min_tsdf_weight,
      config_.check_neighborhood ? 1u : 0u,
  };

  return timing_ms(ctx_.dispatch_sync(
      pipe_freespace_update_,
      {slots_buf, &mapper.tsdf_pool_buffer(), &freespace_pool_.chunk_ptrs_buffer()}, &pc,
      sizeof(pc), count));
}

EsdfStats VulkanDynamicLayer::compute_combined_esdf_3d(
    const VulkanTsdfMapper& mapper, VulkanEsdfIntegrator& esdf_integrator,
    const cpu_ref::EsdfIntegratorConfig& esdf_config, uint32_t max_propagation_iters) {
  sync_capacity(mapper.capacity_blocks());
  esdf_integrator.sync_capacity(mapper.capacity_blocks());

  EsdfStats stats{};
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return stats;
  }
  const auto count = static_cast<uint32_t>(active_slots.size());
  std::memcpy(esdf_integrator.active_slots_buffer().mapped, active_slots.data(),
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
  stats.total_gpu_ms += timing_ms(
      ctx_.dispatch_sync(pipe_esdf_init_combined_,
                         {&esdf_integrator.active_slots_buffer(), &mapper.tsdf_pool_buffer(),
                          &occ_pool_.chunk_ptrs_buffer(), &freespace_pool_.chunk_ptrs_buffer(),
                          &esdf_integrator.esdf_pool_buffer()},
                         &pc, sizeof(pc), count));

  const auto sweep_stats =
      esdf_integrator.sweep_and_propagate(mapper, count, max_dist_sq_vox, max_propagation_iters);
  stats.propagation_iters = sweep_stats.propagation_iters;
  stats.total_gpu_ms += sweep_stats.total_gpu_ms;
  return stats;
}

EsdfSlice2D VulkanDynamicLayer::compute_fast_slice_2d(
    const VulkanTsdfMapper& mapper, const cpu_ref::EsdfIntegratorConfig& esdf_config,
    Slice2DMode mode, double* gpu_ms_out, float unknown_value) {
  sync_capacity(mapper.capacity_blocks());
  EsdfSlice2D slice{};
  slice.voxel_size = mapper.config().voxel_size_m;

  Index3D min_b{}, max_b{};
  const auto active_slots = mapper.collect_active_slots(&min_b, &max_b);
  if (active_slots.empty()) {
    if (gpu_ms_out != nullptr)
      *gpu_ms_out = 0.0;
    return slice;
  }

  slice.width = (max_b.x - min_b.x + 1) * kVoxelsPerSide;
  slice.height = (max_b.y - min_b.y + 1) * kVoxelsPerSide;
  slice.min_x = static_cast<float>(min_b.x * kVoxelsPerSide) * slice.voxel_size;
  slice.min_y = static_cast<float>(min_b.y * kVoxelsPerSide) * slice.voxel_size;

  const size_t total_cells = static_cast<size_t>(slice.width) * static_cast<size_t>(slice.height);
  if (total_cells > slice_2d_cap_) {
    ctx_.destroy_buffer(buf_2d_tmp1_);
    ctx_.destroy_buffer(buf_2d_tmp0_);
    slice_2d_cap_ = total_cells;
    buf_2d_tmp0_ = ctx_.create_storage_buffer(slice_2d_cap_ * sizeof(uint32_t), true);
    buf_2d_tmp1_ = ctx_.create_storage_buffer(slice_2d_cap_ * sizeof(uint32_t), true);
  }

  const float max_vox = esdf_config.max_esdf_distance_m / slice.voxel_size;
  const auto max_radius_vox = static_cast<uint32_t>(std::ceil(max_vox));
  const uint32_t max_dist_sq_vox = std::min<uint32_t>(0x00FFFFFEu, max_radius_vox * max_radius_vox);

  // Upstream esdf_integrator_slicing_impl.cuh L65-68: floor(z / voxel_size) inclusive range.
  const auto min_vz =
      static_cast<int32_t>(std::floor(esdf_config.slice_min_z_m / slice.voxel_size));
  const auto max_vz =
      static_cast<int32_t>(std::floor(esdf_config.slice_max_z_m / slice.voxel_size));

  auto make_pc = [](const void* data, size_t bytes) {
    std::vector<uint8_t> out(bytes);
    std::memcpy(out.data(), data, bytes);
    return out;
  };

  struct SquashPush {
    int32_t min_vx, min_vy, min_vz, max_vz;
    uint32_t width, height, hash_mask, max_blocks;
    float min_tsdf_weight, max_site_distance_m;
    uint32_t max_dist_sq_vox, mode;
  } sq_pc{
      min_b.x * kVoxelsPerSide,
      min_b.y * kVoxelsPerSide,
      min_vz,
      max_vz,
      static_cast<uint32_t>(slice.width),
      static_cast<uint32_t>(slice.height),
      mapper.hash_capacity() - 1u,
      mapper.capacity_blocks(),
      esdf_config.min_tsdf_weight,
      esdf_config.max_site_distance_vox * slice.voxel_size,
      max_dist_sq_vox,
      static_cast<uint32_t>(mode),
  };

  struct EdtPush {
    uint32_t width, height, axis, max_dist_sq_vox, max_radius_vox;
    float voxel_size;
    float unknown_value;
  } edt_x{sq_pc.width,    sq_pc.height,     0u,           max_dist_sq_vox,
          max_radius_vox, slice.voxel_size, unknown_value};
  EdtPush edt_y{sq_pc.width,    sq_pc.height,     1u,           max_dist_sq_vox,
                max_radius_vox, slice.voxel_size, unknown_value};

  std::vector<vk::VulkanContext::BatchDispatchItem> batch;
  batch.reserve(3);
  batch.push_back(
      {&pipe_esdf_squash_2d_,
       {&mapper.hash_keys_buffer(), &mapper.hash_values_buffer(), &mapper.tsdf_pool_buffer(),
        &occ_pool_.chunk_ptrs_buffer(), &freespace_pool_.chunk_ptrs_buffer(), &buf_2d_tmp0_},
       make_pc(&sq_pc, sizeof(sq_pc)),
       (sq_pc.width + 15u) / 16u,
       (sq_pc.height + 15u) / 16u,
       1u});
  batch.push_back({&pipe_esdf_edt_2d_,
                   {&buf_2d_tmp0_, &buf_2d_tmp1_},
                   make_pc(&edt_x, sizeof(edt_x)),
                   (sq_pc.height + 127u) / 128u,
                   1u,
                   1u});
  batch.push_back({&pipe_esdf_edt_2d_,
                   {&buf_2d_tmp1_, &buf_2d_tmp0_},
                   make_pc(&edt_y, sizeof(edt_y)),
                   (static_cast<uint32_t>(total_cells) + 127u) / 128u,
                   1u,
                   1u});

  const auto t = ctx_.dispatch_batch_sync(batch);
  if (gpu_ms_out != nullptr) {
    *gpu_ms_out = timing_ms(t);
  }

  slice.distances.resize(total_cells);
  std::memcpy(slice.distances.data(), buf_2d_tmp0_.mapped, total_cells * sizeof(float));
  return slice;
}

EsdfSlice2D VulkanDynamicLayer::merge_slices_elementwise_min(const EsdfSlice2D& a,
                                                             const EsdfSlice2D& b,
                                                             float unknown_value) {
  if (a.distances.empty())
    return b;
  if (b.distances.empty())
    return a;
  EsdfSlice2D out = a;
  if (a.width == b.width && a.height == b.height && std::abs(a.min_x - b.min_x) < 1e-4f &&
      std::abs(a.min_y - b.min_y) < 1e-4f) {
    const size_t n = a.distances.size();
    for (size_t i = 0; i < n; ++i) {
      const float va = a.distances[i];
      const float vb = b.distances[i];
      const bool a_unk = !std::isfinite(va) || std::abs(va - unknown_value) < 1e-3f;
      const bool b_unk = !std::isfinite(vb) || std::abs(vb - unknown_value) < 1e-3f;
      if (a_unk && b_unk) {
        out.distances[i] = unknown_value;
      } else if (a_unk) {
        out.distances[i] = vb;
      } else if (b_unk) {
        out.distances[i] = va;
      } else {
        out.distances[i] = std::min(va, vb);
      }
    }
  }
  return out;
}

size_t VulkanDynamicLayer::count_dynamic_occupied_voxels(const VulkanTsdfMapper& mapper) const {
  const auto active_slots = mapper.collect_active_slots();
  size_t count = 0;
  for (uint32_t slot : active_slots) {
    if (slot >= capacity_blocks_)
      continue;
    const auto* base = occ_pool_.slot_ptr<const float>(slot);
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
  size_t count = 0;
  for (uint32_t slot : active_slots) {
    if (slot >= capacity_blocks_)
      continue;
    const auto* base = freespace_pool_.slot_ptr<const uint32_t>(slot);
    for (int i = 0; i < kVoxelsPerBlock; ++i) {
      if (base[i * 4 + 3] != 0u && base[i * 4 + 2] != 0u) {
        ++count;
      }
    }
  }
  return count;
}

void VulkanDynamicLayer::extract_dynamic_occupied_points(const VulkanTsdfMapper& mapper,
                                                         std::vector<Vec3f>& out_points) const {
  out_points.clear();
  // Read only currently visible blocks (where dynamic occupancy is actively updated)
  // using a single block memcpy into stack RAM to avoid slow uncached PCIe reads.
  const uint32_t vis_count = mapper.last_visible_count();
  if (vis_count == 0u) {
    return;
  }
  const auto* vis_slots = static_cast<const uint32_t*>(mapper.visible_slots_buffer().mapped);
  const float vs = mapper.config().voxel_size_m;
  float block_buf[kVoxelsPerBlock];
  for (uint32_t vi = 0u; vi < vis_count; ++vi) {
    const uint32_t slot = vis_slots[vi];
    if (slot >= capacity_blocks_)
      continue;
    const Index3D bidx = mapper.block_index_for_slot(slot);
    std::memcpy(block_buf, occ_pool_.slot_raw_ptr(slot), sizeof(block_buf));
    for (int i = 0; i < kVoxelsPerBlock; ++i) {
      if (block_buf[i] > 0.0f) {
        const int lx = i >> 6;
        const int ly = (i >> 3) & 7;
        const int lz = i & 7;
        out_points.push_back(Vec3f{
            (static_cast<float>(bidx.x * kVoxelsPerSide + lx) + 0.5f) * vs,
            (static_cast<float>(bidx.y * kVoxelsPerSide + ly) + 0.5f) * vs,
            (static_cast<float>(bidx.z * kVoxelsPerSide + lz) + 0.5f) * vs,
        });
      }
    }
  }
}

}  // namespace vkblox::gpu
