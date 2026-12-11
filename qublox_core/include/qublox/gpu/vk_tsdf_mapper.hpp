#pragma once

#include "qublox/core/types.hpp"
#include "qublox/cpu_ref/cpu_integrators.hpp"
#include "qublox/map/layer.hpp"
#include "qublox/sensors/camera.hpp"
#include "qublox/sensors/image.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <cstdint>
#include <vector>

namespace qublox::gpu {

struct VulkanTsdfMapperConfig {
  float voxel_size_m = 0.05f;
  // Adreno A623 maxStorageBufferRange = 128 MiB -> 16,384 blocks x 4 KiB = 64 MiB (< 128 MiB).
  uint32_t max_blocks = 16384u;
  uint32_t hash_capacity = 65536u;  // Must be power-of-two (>= 2 * max_blocks).
  uint32_t max_image_width = 1280u;
  uint32_t max_image_height = 720u;
  cpu_ref::TsdfIntegratorConfig integrator{};
};

struct IntegrateStats {
  uint32_t frame_id = 0;
  uint32_t visible_blocks = 0;
  uint32_t allocated_blocks = 0;
  uint32_t free_blocks = 0;
  uint32_t overflow_count = 0;
  double raycast_ms = 0.0;
  double compact_ms = 0.0;
  double tsdf_ms = 0.0;
  double color_ms = 0.0;
};

class VulkanTsdfMapper {
 public:
  VulkanTsdfMapper(const vk::VulkanContext& ctx, const VulkanTsdfMapperConfig& config = {});
  ~VulkanTsdfMapper();

  VulkanTsdfMapper(const VulkanTsdfMapper&) = delete;
  VulkanTsdfMapper& operator=(const VulkanTsdfMapper&) = delete;

  void reset();

  IntegrateStats integrate_depth(
      const DepthImage& depth,
      const Camera& camera,
      const Transform& T_L_C,
      const MaskImage* dynamic_mask = nullptr);

  double integrate_color(
      const ColorImage& color,
      const DepthImage& depth,
      const Camera& camera,
      const Transform& T_L_C,
      const MaskImage* dynamic_mask = nullptr);

  // Evicts blocks older than max_age_frames (if > 0) or outside decay_radius_m (if > 0)
  // and recycles their pool slots into the GPU free-list.
  uint32_t decay_blocks(
      const Vec3f& robot_pos_m,
      float decay_radius_m,
      uint32_t max_age_frames);

  // Runs GPU exclusive prefix sum on in_flags[0..count-1] -> out_offsets[0..count-1]
  // and returns total sum. Supports count <= 65536.
  uint32_t gpu_exclusive_prefix_sum(
      const vk::Buffer& in_buf,
      const vk::Buffer& out_buf,
      uint32_t count) const;

  // Downloads active GPU blocks into CPU TsdfLayer / ColorLayer (zero-copy UMA read).
  void download_tsdf_layer(TsdfLayer& out_layer) const;
  void download_color_layer(ColorLayer& out_layer) const;

  const VulkanTsdfMapperConfig& config() const { return config_; }
  uint32_t frame_id() const { return frame_id_; }
  uint32_t active_block_count() const;
  uint32_t allocated_block_count() const;

  // Shared zero-copy GPU buffer accessors for downstream ESDF, Mesh, and Dynamic layers.
  const vk::Buffer& hash_keys_buffer() const { return buf_hash_keys_; }
  const vk::Buffer& hash_values_buffer() const { return buf_hash_values_; }
  const vk::Buffer& block_meta_buffer() const { return buf_block_meta_; }
  const vk::Buffer& tsdf_pool_buffer() const { return buf_tsdf_pool_; }
  const vk::Buffer& color_pool_buffer() const { return buf_color_pool_; }
  const vk::Buffer& depth_buffer() const { return buf_depth_; }
  const vk::Buffer& mask_buffer() const { return buf_mask_; }
  const vk::Buffer& visible_slots_buffer() const { return buf_visible_slots_; }
  const vk::Buffer& frame_params_buffer() const { return buf_frame_params_; }
  uint32_t last_visible_count() const { return last_visible_count_; }
  std::vector<uint32_t> collect_active_slots(Index3D* min_block_out = nullptr,
                                             Index3D* max_block_out = nullptr) const;
  // Returns pool slots whose TSDF was updated since the last call (upstream BlocksToUpdateTracker).
  std::vector<uint32_t> consume_mesh_dirty_slots();
  Index3D block_index_for_slot(uint32_t slot) const;

 private:
  void upload_frame_params(
      const Camera& camera,
      const Transform& T_L_C,
      bool has_mask) const;
  void upload_mask(const MaskImage* mask, int width, int height) const;

  const vk::VulkanContext& ctx_;
  VulkanTsdfMapperConfig config_;
  uint32_t frame_id_ = 0u;
  uint32_t last_visible_count_ = 0u;
  std::vector<uint8_t> mesh_dirty_flags_;

  // Compute pipelines
  vk::ComputePipeline pipe_prefix_block_{};
  vk::ComputePipeline pipe_prefix_add_{};
  vk::ComputePipeline pipe_compact_{};
  vk::ComputePipeline pipe_raycast_alloc_{};
  vk::ComputePipeline pipe_mark_visible_{};
  vk::ComputePipeline pipe_tsdf_integrate_{};
  vk::ComputePipeline pipe_color_integrate_{};
  vk::ComputePipeline pipe_block_decay_{};

  // Pre-allocated UMA storage buffers (zero per-frame Vulkan allocations)
  vk::Buffer buf_depth_{};
  vk::Buffer buf_color_{};
  vk::Buffer buf_mask_{};
  vk::Buffer buf_frame_params_{};

  vk::Buffer buf_hash_keys_{};
  vk::Buffer buf_hash_values_{};
  vk::Buffer buf_hash_touched_{};
  vk::Buffer buf_block_meta_{};
  vk::Buffer buf_alloc_state_{};
  vk::Buffer buf_free_slots_{};

  vk::Buffer buf_visible_flags_{};
  vk::Buffer buf_visible_offsets_{};
  vk::Buffer buf_visible_slots_{};
  vk::Buffer buf_block_sums_{};
  vk::Buffer buf_block_sum_offsets_{};
  vk::Buffer buf_dummy_sum_{};

  vk::Buffer buf_tsdf_pool_{};
  vk::Buffer buf_color_pool_{};
};

}  // namespace qublox::gpu
