#pragma once

#include "qublox/core/types.hpp"
#include "qublox/cpu_ref/cpu_integrators.hpp"
#include "qublox/map/layer.hpp"
#include "qublox/sensors/camera.hpp"
#include "qublox/sensors/image.hpp"
#include "qublox/vulkan/paged_slab_pool.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <cstdint>
#include <vector>

namespace qublox::gpu {

struct VulkanTsdfMapperConfig {
  float voxel_size_m = 0.05f;
  // 0 = unlimited dynamic growth up to vk::kMaxTotalBlocks (1,048,576 blocks across 128 BDA chunks).
  // Positive values set an optional hard cap (for bounded tests or memory-constrained profiles).
  uint32_t max_blocks = 0u;
  uint32_t initial_blocks = vk::kBlocksPerChunk;
  uint32_t hash_capacity = 0u;  // 0 = auto power-of-two (>= 4 * initial_blocks).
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
  uint32_t capacity_blocks() const { return capacity_blocks_; }
  uint32_t hash_capacity() const { return hash_capacity_; }
  uint32_t chunk_count() const { return tsdf_pool_.chunk_count(); }
  uint32_t rehash_count() const { return rehash_count_; }
  const std::vector<uint32_t>& last_evicted_slots() const { return last_evicted_slots_; }

  // Shared zero-copy GPU buffer accessors for downstream ESDF, Mesh, and Dynamic layers.
  // tsdf_pool_buffer() and color_pool_buffer() return BDA chunk pointer tables.
  const vk::Buffer& hash_keys_buffer() const { return buf_hash_keys_; }
  const vk::Buffer& hash_values_buffer() const { return buf_hash_values_; }
  const vk::Buffer& block_meta_buffer() const { return buf_block_meta_; }
  const vk::Buffer& tsdf_pool_buffer() const { return tsdf_pool_.chunk_ptrs_buffer(); }
  const vk::Buffer& color_pool_buffer() const { return color_pool_.chunk_ptrs_buffer(); }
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
  bool grow_capacity(uint32_t target_blocks);
  bool rehash_table(uint32_t new_hash_capacity);

  const vk::VulkanContext& ctx_;
  VulkanTsdfMapperConfig config_;
  uint32_t hard_max_blocks_ = vk::kMaxTotalBlocks;
  uint32_t capacity_blocks_ = vk::kBlocksPerChunk;
  uint32_t hash_capacity_ = 32768u;
  uint32_t rehash_count_ = 0u;
  uint32_t frame_id_ = 0u;
  uint32_t last_visible_count_ = 0u;
  std::vector<uint8_t> mesh_dirty_flags_;
  std::vector<uint32_t> last_evicted_slots_;

  // Compute pipelines
  vk::ComputePipeline pipe_prefix_block_{};
  vk::ComputePipeline pipe_prefix_add_{};
  vk::ComputePipeline pipe_compact_{};
  vk::ComputePipeline pipe_raycast_alloc_{};
  vk::ComputePipeline pipe_mark_visible_{};
  vk::ComputePipeline pipe_tsdf_integrate_{};
  vk::ComputePipeline pipe_color_integrate_{};
  vk::ComputePipeline pipe_block_decay_{};
  vk::ComputePipeline pipe_hash_rehash_{};

  // Pre-allocated UMA storage buffers (dynamically grown when capacity increases)
  vk::Buffer buf_depth_{};
  vk::Buffer buf_color_{};
  vk::Buffer buf_mask_{};
  vk::Buffer buf_frame_params_{};

  vk::Buffer buf_hash_keys_{};
  vk::Buffer buf_hash_values_{};
  vk::Buffer buf_hash_touched_{};
  vk::Buffer buf_rehash_state_{};
  vk::Buffer buf_block_meta_{};
  vk::Buffer buf_alloc_state_{};
  vk::Buffer buf_free_slots_{};

  vk::Buffer buf_visible_flags_{};
  vk::Buffer buf_visible_offsets_{};
  vk::Buffer buf_visible_slots_{};
  vk::Buffer buf_block_sums_{};
  vk::Buffer buf_block_sum_offsets_{};
  vk::Buffer buf_dummy_sum_{};

  vk::PagedSlabPool tsdf_pool_;
  vk::PagedSlabPool color_pool_;
};

}  // namespace qublox::gpu
