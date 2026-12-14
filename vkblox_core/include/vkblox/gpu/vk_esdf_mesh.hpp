// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "vkblox/cpu_ref/cpu_integrators.hpp"
#include "vkblox/gpu/vk_tsdf_mapper.hpp"
#include "vkblox/io/ply_writer.hpp"
#include "vkblox/map/layer.hpp"
#include "vkblox/sensors/image.hpp"
#include "vkblox/vulkan/paged_slab_pool.hpp"
#include "vkblox/vulkan/vk_context.hpp"

#include <cstdint>

namespace vkblox::gpu {

struct EsdfStats {
  uint32_t active_blocks = 0u;
  uint32_t propagation_iters = 0u;
  double total_gpu_ms = 0.0;
};

struct MeshStats {
  uint32_t active_blocks = 0u;
  uint32_t total_triangles = 0u;
  double total_gpu_ms = 0.0;
};

class VulkanEsdfIntegrator {
 public:
  VulkanEsdfIntegrator(const vk::VulkanContext& ctx, uint32_t initial_blocks = vk::kBlocksPerChunk);
  ~VulkanEsdfIntegrator();

  VulkanEsdfIntegrator(const VulkanEsdfIntegrator&) = delete;
  VulkanEsdfIntegrator& operator=(const VulkanEsdfIntegrator&) = delete;

  void sync_capacity(uint32_t required_blocks);

  EsdfStats compute_esdf_3d(const VulkanTsdfMapper& mapper,
                            const cpu_ref::EsdfIntegratorConfig& config,
                            uint32_t max_propagation_iters = 16u);

  // Runs sweep + 6-face neighbor propagation on an already-initialized ESDF pool
  // (e.g. initialized by VulkanDynamicLayer combined static+dynamic site shader).
  EsdfStats sweep_and_propagate(const VulkanTsdfMapper& mapper, uint32_t active_block_count,
                                uint32_t max_dist_sq_vox, uint32_t max_propagation_iters = 16u);

  const vk::Buffer& active_slots_buffer() const { return buf_active_slots_; }
  const vk::Buffer& esdf_pool_buffer() const { return esdf_pool_.chunk_ptrs_buffer(); }
  uint32_t capacity_blocks() const { return capacity_blocks_; }
  uint32_t max_blocks() const { return capacity_blocks_; }

  EsdfSlice2D extract_slice_2d(const VulkanTsdfMapper& mapper,
                               const cpu_ref::EsdfIntegratorConfig& config,
                               float unknown_value = kEsdfUnknownDistance);

  void download_esdf_layer(const VulkanTsdfMapper& mapper,
                           const cpu_ref::EsdfIntegratorConfig& config, EsdfLayer& out_layer) const;

 private:
  const vk::VulkanContext& ctx_;
  uint32_t capacity_blocks_ = vk::kBlocksPerChunk;

  vk::ComputePipeline pipe_init_{};
  vk::ComputePipeline pipe_sweep_{};
  vk::ComputePipeline pipe_propagate_{};
  vk::ComputePipeline pipe_slice_2d_{};

  vk::Buffer buf_active_slots_{};
  vk::PagedSlabPool esdf_pool_;
  vk::Buffer buf_changed_flag_{};
  vk::Buffer buf_slice_2d_{};
  size_t slice_2d_capacity_floats_ = 0u;
};

struct MeshBlockData {
  Index3D block_index{};
  io::TriangleMesh mesh;
};

class VulkanMeshExtractor {
 public:
  VulkanMeshExtractor(const vk::VulkanContext& ctx, uint32_t initial_blocks = vk::kBlocksPerChunk,
                      uint32_t max_triangles = 524288u);
  ~VulkanMeshExtractor();

  VulkanMeshExtractor(const VulkanMeshExtractor&) = delete;
  VulkanMeshExtractor& operator=(const VulkanMeshExtractor&) = delete;

  void sync_capacity(uint32_t required_blocks);

  MeshStats extract_mesh(const VulkanTsdfMapper& mapper, io::TriangleMesh& out_mesh,
                         float min_weight = 1e-4f, bool weld_vertices = false);

  // Upstream nvblox integrateBlocksGPU equivalent: extracts meshes only for dirty slots.
  MeshStats extract_blocks_incremental(const VulkanTsdfMapper& mapper,
                                       const std::vector<uint32_t>& target_slots,
                                       std::vector<MeshBlockData>& out_blocks,
                                       float min_weight = 1e-4f, bool weld_vertices = true);

 private:
  void ensure_triangle_capacity(uint32_t required_triangles);
  const vk::VulkanContext& ctx_;
  uint32_t capacity_blocks_ = vk::kBlocksPerChunk;
  uint32_t max_triangles_ = 524288u;

  vk::ComputePipeline pipe_mc_count_{};
  vk::ComputePipeline pipe_mc_emit_{};

  vk::Buffer buf_mc_tables_{};
  vk::Buffer buf_active_slots_{};
  vk::Buffer buf_tri_counts_{};
  vk::Buffer buf_tri_offsets_{};
  vk::Buffer buf_out_vertices_{};
};

class VulkanImagePreprocessor {
 public:
  VulkanImagePreprocessor(const vk::VulkanContext& ctx, uint32_t max_width = 1280u,
                          uint32_t max_height = 720u);
  ~VulkanImagePreprocessor();

  VulkanImagePreprocessor(const VulkanImagePreprocessor&) = delete;
  VulkanImagePreprocessor& operator=(const VulkanImagePreprocessor&) = delete;

  DepthImage preprocess_depth(const DepthImage& in_depth, int out_width, int out_height,
                              float min_depth_m, float max_depth_m);

  MaskImage morph_mask(const MaskImage& in_mask, int radius, bool dilate);

 private:
  const vk::VulkanContext& ctx_;
  uint32_t max_pixels_ = 0u;

  vk::ComputePipeline pipe_depth_pre_{};
  vk::ComputePipeline pipe_mask_morph_{};

  vk::Buffer buf_depth_in_{};
  vk::Buffer buf_depth_out_{};
  vk::Buffer buf_mask_in_{};
  vk::Buffer buf_mask_out_{};
};

}  // namespace vkblox::gpu
