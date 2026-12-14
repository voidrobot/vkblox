// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox/gpu/vk_esdf_mesh.hpp"

#include "qublox/mesh/marching_cubes_table.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace qublox::gpu {

namespace {

constexpr uint32_t kDistMask = 0x00FFFFFFu;
constexpr uint32_t kFlagObserved = 1u << 24u;
constexpr uint32_t kFlagSite = 1u << 25u;
constexpr uint32_t kFlagInside = 1u << 26u;

struct EsdfVoxelGpu {
  int32_t dx;
  int32_t dy;
  int32_t dz;
  uint32_t dist_and_flags;
};
static_assert(sizeof(EsdfVoxelGpu) == 16, "EsdfVoxelGpu must be 16 bytes (ivec4).");

struct MeshVertexGpu {
  float px, py, pz, pad0;
  float nx, ny, nz;
  uint32_t rgba_packed;
};
static_assert(sizeof(MeshVertexGpu) == 32, "MeshVertexGpu must be 32 bytes.");

struct BlockMetaGpu {
  int32_t bx, by, bz, last_frame;
};

double timing_ms(const vk::DispatchTiming& t) {
  return (t.gpu_ms >= 0.0) ? t.gpu_ms : t.host_ms;
}

struct WeldedKey {
  int32_t x, y, z;
  bool operator==(const WeldedKey& o) const { return x == o.x && y == o.y && z == o.z; }
};

struct WeldedKeyHash {
  size_t operator()(const WeldedKey& k) const {
    size_t h = static_cast<size_t>(static_cast<uint32_t>(k.x)) * 73856093ull;
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.y)) * 19349663ull;
    h ^= static_cast<size_t>(static_cast<uint32_t>(k.z)) * 83492791ull;
    return h;
  }
};

void populate_triangle_mesh(const MeshVertexGpu* src, size_t nverts, bool weld_vertices,
                            io::TriangleMesh& dst) {
  dst.vertices.clear();
  dst.normals.clear();
  dst.rgba_colors.clear();
  dst.indices.clear();
  if (nverts == 0u) {
    return;
  }
  if (!weld_vertices) {
    dst.vertices.resize(nverts);
    dst.normals.resize(nverts);
    dst.rgba_colors.resize(nverts);
    for (size_t i = 0; i < nverts; ++i) {
      dst.vertices[i] = {src[i].px, src[i].py, src[i].pz};
      dst.normals[i] = {src[i].nx, src[i].ny, src[i].nz};
      dst.rgba_colors[i] = src[i].rgba_packed;
    }
    return;
  }

  std::unordered_map<WeldedKey, uint32_t, WeldedKeyHash> map;
  map.reserve(nverts / 2u + 16u);
  dst.vertices.reserve(nverts / 2u + 16u);
  dst.normals.reserve(nverts / 2u + 16u);
  dst.rgba_colors.reserve(nverts / 2u + 16u);
  dst.indices.resize(nverts);

  for (size_t i = 0; i < nverts; ++i) {
    const auto& v = src[i];
    const WeldedKey key{
        static_cast<int32_t>(std::lround(v.px * 1000.0f)),
        static_cast<int32_t>(std::lround(v.py * 1000.0f)),
        static_cast<int32_t>(std::lround(v.pz * 1000.0f)),
    };
    auto it = map.find(key);
    if (it != map.end()) {
      dst.indices[i] = it->second;
    } else {
      const auto idx = static_cast<uint32_t>(dst.vertices.size());
      map.emplace(key, idx);
      dst.vertices.push_back({v.px, v.py, v.pz});
      dst.normals.push_back({v.nx, v.ny, v.nz});
      dst.rgba_colors.push_back(v.rgba_packed);
      dst.indices[i] = idx;
    }
  }
}

}  // namespace

// ---------------- VulkanEsdfIntegrator ----------------

VulkanEsdfIntegrator::VulkanEsdfIntegrator(const vk::VulkanContext& ctx, uint32_t initial_blocks)
    : ctx_(ctx), capacity_blocks_(initial_blocks == 0u ? vk::kBlocksPerChunk : initial_blocks) {
  pipe_init_ =
      ctx_.create_compute_pipeline(vk::resolve_shader_path("esdf/esdf_init.comp.spv"), 3, 12);
  pipe_sweep_ =
      ctx_.create_compute_pipeline(vk::resolve_shader_path("esdf/esdf_sweep_block.comp.spv"), 2, 4);
  pipe_propagate_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("esdf/esdf_propagate_neighbors.comp.spv"), 6, 20);
  pipe_slice_2d_ =
      ctx_.create_compute_pipeline(vk::resolve_shader_path("esdf/esdf_slice_2d.comp.spv"), 4, 44);

  esdf_pool_.init(ctx_, kVoxelsPerBlock * sizeof(EsdfVoxelGpu), capacity_blocks_);
  capacity_blocks_ = esdf_pool_.capacity_blocks();
  buf_active_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_changed_flag_ = ctx_.create_storage_buffer(sizeof(uint32_t), true);

  // Initial 2D slice buffer (512x512 floats = 1 MiB, grows on demand).
  slice_2d_capacity_floats_ = size_t{512} * size_t{512};
  buf_slice_2d_ = ctx_.create_storage_buffer(slice_2d_capacity_floats_ * sizeof(float), true);
}

VulkanEsdfIntegrator::~VulkanEsdfIntegrator() {
  ctx_.destroy_buffer(buf_slice_2d_);
  ctx_.destroy_buffer(buf_changed_flag_);
  esdf_pool_.destroy();
  ctx_.destroy_buffer(buf_active_slots_);

  ctx_.destroy_compute_pipeline(pipe_slice_2d_);
  ctx_.destroy_compute_pipeline(pipe_propagate_);
  ctx_.destroy_compute_pipeline(pipe_sweep_);
  ctx_.destroy_compute_pipeline(pipe_init_);
}

void VulkanEsdfIntegrator::sync_capacity(uint32_t required_blocks) {
  if (required_blocks <= capacity_blocks_) {
    return;
  }
  esdf_pool_.ensure_capacity(required_blocks);
  capacity_blocks_ = esdf_pool_.capacity_blocks();
  ctx_.destroy_buffer(buf_active_slots_);
  buf_active_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
}

EsdfStats VulkanEsdfIntegrator::compute_esdf_3d(const VulkanTsdfMapper& mapper,
                                                const cpu_ref::EsdfIntegratorConfig& config,
                                                uint32_t max_propagation_iters) {
  EsdfStats stats{};
  sync_capacity(mapper.capacity_blocks());
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return stats;
  }

  stats.active_blocks = static_cast<uint32_t>(active_slots.size());
  std::memcpy(buf_active_slots_.mapped, active_slots.data(),
              active_slots.size() * sizeof(uint32_t));

  const float voxel_size = mapper.config().voxel_size_m;
  const float max_vox = config.max_esdf_distance_m / voxel_size;
  const uint32_t max_dist_sq_vox =
      std::min<uint32_t>(0x00FFFFFEu, static_cast<uint32_t>(std::ceil(max_vox * max_vox)));

  // Step 1: Initialize ESDF sites from TSDF pool.
  struct InitPush {
    float min_tsdf_weight;
    float max_site_distance_m;
    uint32_t max_dist_sq_vox;
  } init_pc{
      config.min_tsdf_weight,
      config.max_site_distance_vox * voxel_size,
      max_dist_sq_vox,
  };

  stats.total_gpu_ms += timing_ms(ctx_.dispatch_sync(
      pipe_init_, {&buf_active_slots_, &mapper.tsdf_pool_buffer(), &esdf_pool_.chunk_ptrs_buffer()},
      &init_pc, sizeof(init_pc), stats.active_blocks));

  const auto sweep_stats =
      sweep_and_propagate(mapper, stats.active_blocks, max_dist_sq_vox, max_propagation_iters);
  stats.propagation_iters = sweep_stats.propagation_iters;
  stats.total_gpu_ms += sweep_stats.total_gpu_ms;
  return stats;
}

EsdfStats VulkanEsdfIntegrator::sweep_and_propagate(const VulkanTsdfMapper& mapper,
                                                    uint32_t active_block_count,
                                                    uint32_t max_dist_sq_vox,
                                                    uint32_t max_propagation_iters) {
  EsdfStats stats{};
  stats.active_blocks = active_block_count;
  if (active_block_count == 0u) {
    return stats;
  }

  // Initial intra-block 3-axis sweep.
  stats.total_gpu_ms += timing_ms(
      ctx_.dispatch_sync(pipe_sweep_, {&buf_active_slots_, &esdf_pool_.chunk_ptrs_buffer()},
                         &max_dist_sq_vox, sizeof(max_dist_sq_vox), active_block_count));

  // Iterative 6-face neighbor propagation + intra-block sweep until convergence.
  struct PropPush {
    uint32_t hash_mask;
    uint32_t max_blocks;
    uint32_t axis;
    int32_t dir;
    uint32_t max_dist_sq_vox;
  };

  const uint32_t hash_mask = mapper.hash_capacity() - 1u;
  const uint32_t map_max_blocks = std::min(mapper.capacity_blocks(), capacity_blocks_);
  auto* changed_ptr = static_cast<uint32_t*>(buf_changed_flag_.mapped);

  for (uint32_t iter = 0u; iter < max_propagation_iters; ++iter) {
    *changed_ptr = 0u;

    // Batch all 6 neighbor-face propagations into ONE vkQueueSubmit per iteration!
    std::vector<vk::VulkanContext::BatchDispatchItem> prop_batch;
    prop_batch.reserve(6);
    for (uint32_t axis = 0u; axis < 3u; ++axis) {
      for (int32_t dir : {-1, 1}) {
        PropPush prop_pc{hash_mask, map_max_blocks, axis, dir, max_dist_sq_vox};
        std::vector<uint8_t> pc_bytes(sizeof(prop_pc));
        std::memcpy(pc_bytes.data(), &prop_pc, sizeof(prop_pc));
        prop_batch.push_back(
            {&pipe_propagate_,
             {&buf_active_slots_, &mapper.block_meta_buffer(), &mapper.hash_keys_buffer(),
              &mapper.hash_values_buffer(), &esdf_pool_.chunk_ptrs_buffer(), &buf_changed_flag_},
             std::move(pc_bytes),
             active_block_count,
             1u,
             1u});
      }
    }
    stats.total_gpu_ms += timing_ms(ctx_.dispatch_batch_sync(prop_batch));

    stats.propagation_iters = iter + 1u;
    if (*changed_ptr == 0u) {
      break;
    }

    stats.total_gpu_ms += timing_ms(
        ctx_.dispatch_sync(pipe_sweep_, {&buf_active_slots_, &esdf_pool_.chunk_ptrs_buffer()},
                           &max_dist_sq_vox, sizeof(max_dist_sq_vox), active_block_count));
  }

  return stats;
}

EsdfSlice2D VulkanEsdfIntegrator::extract_slice_2d(const VulkanTsdfMapper& mapper,
                                                   const cpu_ref::EsdfIntegratorConfig& config,
                                                   float unknown_value) {
  sync_capacity(mapper.capacity_blocks());
  EsdfSlice2D slice{};
  slice.voxel_size = mapper.config().voxel_size_m;

  Index3D min_b{}, max_b{};
  const auto active_slots = mapper.collect_active_slots(&min_b, &max_b);
  if (active_slots.empty()) {
    return slice;
  }

  slice.width = (max_b.x - min_b.x + 1) * kVoxelsPerSide;
  slice.height = (max_b.y - min_b.y + 1) * kVoxelsPerSide;
  slice.min_x = static_cast<float>(min_b.x * kVoxelsPerSide) * slice.voxel_size;
  slice.min_y = static_cast<float>(min_b.y * kVoxelsPerSide) * slice.voxel_size;

  const size_t total_cells = static_cast<size_t>(slice.width) * static_cast<size_t>(slice.height);
  if (total_cells > slice_2d_capacity_floats_) {
    ctx_.destroy_buffer(buf_slice_2d_);
    slice_2d_capacity_floats_ = total_cells;
    buf_slice_2d_ = ctx_.create_storage_buffer(slice_2d_capacity_floats_ * sizeof(float), true);
  }

  const float max_vox = config.max_esdf_distance_m / slice.voxel_size;
  const uint32_t max_dist_sq_vox =
      std::min<uint32_t>(0x00FFFFFEu, static_cast<uint32_t>(std::ceil(max_vox * max_vox)));

  // Upstream esdf_integrator_slicing_impl.cuh L65-68: floor(z / voxel_size) inclusive range.
  const auto min_vz = static_cast<int32_t>(std::floor(config.slice_min_z_m / slice.voxel_size));
  const auto max_vz = static_cast<int32_t>(std::floor(config.slice_max_z_m / slice.voxel_size));

  struct SlicePush {
    int32_t min_vx;
    int32_t min_vy;
    int32_t min_vz;
    int32_t max_vz;
    uint32_t width;
    uint32_t height;
    uint32_t hash_mask;
    uint32_t max_blocks;
    float voxel_size;
    uint32_t max_dist_sq_vox;
    float unknown_value;
  } pc{
      min_b.x * kVoxelsPerSide,
      min_b.y * kVoxelsPerSide,
      min_vz,
      max_vz,
      static_cast<uint32_t>(slice.width),
      static_cast<uint32_t>(slice.height),
      mapper.hash_capacity() - 1u,
      mapper.capacity_blocks(),
      slice.voxel_size,
      max_dist_sq_vox,
      unknown_value,
  };

  ctx_.dispatch_sync(pipe_slice_2d_,
                     {&mapper.hash_keys_buffer(), &mapper.hash_values_buffer(),
                      &esdf_pool_.chunk_ptrs_buffer(), &buf_slice_2d_},
                     &pc, sizeof(pc), (pc.width + 15u) / 16u, (pc.height + 15u) / 16u, 1u);

  slice.distances.resize(total_cells);
  std::memcpy(slice.distances.data(), buf_slice_2d_.mapped, total_cells * sizeof(float));
  return slice;
}

void VulkanEsdfIntegrator::download_esdf_layer(const VulkanTsdfMapper& mapper,
                                               const cpu_ref::EsdfIntegratorConfig& config,
                                               EsdfLayer& out_layer) const {
  out_layer.clear();
  const auto active_slots = mapper.collect_active_slots();
  const auto* metas = static_cast<const BlockMetaGpu*>(mapper.block_meta_buffer().mapped);
  const float voxel_size = mapper.config().voxel_size_m;
  const float max_vox = config.max_esdf_distance_m / voxel_size;
  const float max_sq_vox = max_vox * max_vox;

  for (uint32_t slot : active_slots) {
    if (slot >= capacity_blocks_)
      continue;
    const Index3D bidx{metas[slot].bx, metas[slot].by, metas[slot].bz};
    auto* blk = out_layer.allocate_block(bidx);
    const auto* src = esdf_pool_.slot_ptr<const EsdfVoxelGpu>(slot);
    for (int i = 0; i < kVoxelsPerBlock; ++i) {
      const uint32_t rw = src[i].dist_and_flags;
      EsdfVoxel& dst = blk->voxels[static_cast<size_t>(i)];
      dst.observed = ((rw & kFlagObserved) != 0u) ? 1u : 0u;
      dst.is_site = ((rw & kFlagSite) != 0u) ? 1u : 0u;
      dst.is_inside = ((rw & kFlagInside) != 0u) ? 1u : 0u;
      const auto dsq = static_cast<float>(rw & kDistMask);
      if (dst.observed == 0u) {
        dst.squared_distance_vox = max_sq_vox;
        dst.distance_m = kEsdfUnknownDistance;
      } else {
        dst.squared_distance_vox = std::min(dsq, max_sq_vox);
        dst.distance_m = std::sqrt(dst.squared_distance_vox) * voxel_size;
      }
    }
  }
}

// ---------------- VulkanMeshExtractor ----------------

VulkanMeshExtractor::VulkanMeshExtractor(const vk::VulkanContext& ctx, uint32_t initial_blocks,
                                         uint32_t max_triangles)
    : ctx_(ctx),
      capacity_blocks_(initial_blocks == 0u ? vk::kBlocksPerChunk : initial_blocks),
      max_triangles_(max_triangles) {
  pipe_mc_count_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("mesh/marching_cubes_count.comp.spv"), 7, 16);
  pipe_mc_emit_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("mesh/marching_cubes_emit.comp.spv"), 9, 20);

  // Upload Marching Cubes lookup tables: [0..255] num_tris, [256..4351] tri_table
  std::vector<int32_t> tables(256u + 256u * 16u);
  std::copy(mesh::kNumTrianglesTable.begin(), mesh::kNumTrianglesTable.end(), tables.begin());
  std::copy(mesh::kTriangleTable.begin(), mesh::kTriangleTable.end(), tables.begin() + 256);

  buf_mc_tables_ = ctx_.create_storage_buffer(tables.size() * sizeof(int32_t), true);
  std::memcpy(buf_mc_tables_.mapped, tables.data(), tables.size() * sizeof(int32_t));

  buf_active_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_tri_counts_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_tri_offsets_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_out_vertices_ = ctx_.create_storage_buffer(
      static_cast<VkDeviceSize>(max_triangles_) * 3ull * sizeof(MeshVertexGpu), true);
}

VulkanMeshExtractor::~VulkanMeshExtractor() {
  ctx_.destroy_buffer(buf_out_vertices_);
  ctx_.destroy_buffer(buf_tri_offsets_);
  ctx_.destroy_buffer(buf_tri_counts_);
  ctx_.destroy_buffer(buf_active_slots_);
  ctx_.destroy_buffer(buf_mc_tables_);

  ctx_.destroy_compute_pipeline(pipe_mc_emit_);
  ctx_.destroy_compute_pipeline(pipe_mc_count_);
}

void VulkanMeshExtractor::sync_capacity(uint32_t required_blocks) {
  if (required_blocks <= capacity_blocks_) {
    return;
  }
  const uint32_t new_cap = ((required_blocks + vk::kBlocksPerChunk - 1u) >> vk::kChunkShift)
                           << vk::kChunkShift;
  ctx_.destroy_buffer(buf_tri_offsets_);
  ctx_.destroy_buffer(buf_tri_counts_);
  ctx_.destroy_buffer(buf_active_slots_);
  capacity_blocks_ = new_cap;
  buf_active_slots_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_tri_counts_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
  buf_tri_offsets_ = ctx_.create_storage_buffer(capacity_blocks_ * sizeof(uint32_t), true);
}

void VulkanMeshExtractor::ensure_triangle_capacity(uint32_t required_triangles) {
  if (required_triangles <= max_triangles_) {
    return;
  }
  uint32_t new_cap = max_triangles_ == 0u ? 65536u : max_triangles_;
  while (new_cap < required_triangles) {
    new_cap *= 2u;
  }
  ctx_.destroy_buffer(buf_out_vertices_);
  max_triangles_ = new_cap;
  buf_out_vertices_ = ctx_.create_storage_buffer(
      static_cast<VkDeviceSize>(max_triangles_) * 3ull * sizeof(MeshVertexGpu), true);
}

MeshStats VulkanMeshExtractor::extract_mesh(const VulkanTsdfMapper& mapper,
                                            io::TriangleMesh& out_mesh, float min_weight,
                                            bool weld_vertices) {
  out_mesh.vertices.clear();
  out_mesh.normals.clear();
  out_mesh.rgba_colors.clear();
  out_mesh.indices.clear();

  MeshStats stats{};
  const auto active_slots = mapper.collect_active_slots();
  if (active_slots.empty()) {
    return stats;
  }
  sync_capacity(static_cast<uint32_t>(active_slots.size()));

  stats.active_blocks = static_cast<uint32_t>(active_slots.size());
  std::memcpy(buf_active_slots_.mapped, active_slots.data(),
              active_slots.size() * sizeof(uint32_t));

  struct CountPush {
    uint32_t hash_mask;
    uint32_t max_blocks;
    float min_weight;
    float voxel_size;
  } count_pc{
      mapper.hash_capacity() - 1u,
      mapper.capacity_blocks(),
      min_weight,
      mapper.config().voxel_size_m,
  };

  // Pass 1: Count triangles per block.
  stats.total_gpu_ms += timing_ms(ctx_.dispatch_sync(
      pipe_mc_count_,
      {&buf_active_slots_, &mapper.block_meta_buffer(), &mapper.hash_keys_buffer(),
       &mapper.hash_values_buffer(), &mapper.tsdf_pool_buffer(), &buf_mc_tables_, &buf_tri_counts_},
      &count_pc, sizeof(count_pc), stats.active_blocks));

  // Pass 2: GPU Exclusive Prefix-Sum over block triangle counts.
  const uint32_t total_tris =
      mapper.gpu_exclusive_prefix_sum(buf_tri_counts_, buf_tri_offsets_, stats.active_blocks);
  stats.total_triangles = total_tris;
  if (stats.total_triangles == 0u) {
    return stats;
  }
  ensure_triangle_capacity(stats.total_triangles);

  // Pass 3: Emit compacted triangle vertices (pos, normal, rgba8).
  struct EmitPush {
    uint32_t hash_mask;
    uint32_t max_blocks;
    float min_weight;
    float voxel_size;
    uint32_t max_triangles;
  } emit_pc{
      count_pc.hash_mask,  count_pc.max_blocks, count_pc.min_weight,
      count_pc.voxel_size, max_triangles_,
  };

  stats.total_gpu_ms += timing_ms(ctx_.dispatch_sync(
      pipe_mc_emit_,
      {&buf_active_slots_, &mapper.block_meta_buffer(), &mapper.hash_keys_buffer(),
       &mapper.hash_values_buffer(), &mapper.tsdf_pool_buffer(), &mapper.color_pool_buffer(),
       &buf_mc_tables_, &buf_tri_offsets_, &buf_out_vertices_},
      &emit_pc, sizeof(emit_pc), stats.active_blocks));

  const size_t nverts = static_cast<size_t>(stats.total_triangles) * 3u;
  const auto* vgpu = static_cast<const MeshVertexGpu*>(buf_out_vertices_.mapped);
  populate_triangle_mesh(vgpu, nverts, weld_vertices, out_mesh);

  return stats;
}

MeshStats VulkanMeshExtractor::extract_blocks_incremental(const VulkanTsdfMapper& mapper,
                                                          const std::vector<uint32_t>& target_slots,
                                                          std::vector<MeshBlockData>& out_blocks,
                                                          float min_weight, bool weld_vertices) {
  out_blocks.clear();
  MeshStats stats{};
  if (target_slots.empty()) {
    return stats;
  }
  sync_capacity(static_cast<uint32_t>(target_slots.size()));

  stats.active_blocks = static_cast<uint32_t>(target_slots.size());
  std::memcpy(buf_active_slots_.mapped, target_slots.data(),
              target_slots.size() * sizeof(uint32_t));

  struct CountPush {
    uint32_t hash_mask;
    uint32_t max_blocks;
    float min_weight;
    float voxel_size;
  } count_pc{
      mapper.hash_capacity() - 1u,
      mapper.capacity_blocks(),
      min_weight,
      mapper.config().voxel_size_m,
  };

  stats.total_gpu_ms += timing_ms(ctx_.dispatch_sync(
      pipe_mc_count_,
      {&buf_active_slots_, &mapper.block_meta_buffer(), &mapper.hash_keys_buffer(),
       &mapper.hash_values_buffer(), &mapper.tsdf_pool_buffer(), &buf_mc_tables_, &buf_tri_counts_},
      &count_pc, sizeof(count_pc), stats.active_blocks));

  const uint32_t total_tris =
      mapper.gpu_exclusive_prefix_sum(buf_tri_counts_, buf_tri_offsets_, stats.active_blocks);
  stats.total_triangles = total_tris;
  if (stats.total_triangles > 0u) {
    ensure_triangle_capacity(stats.total_triangles);
  }

  const auto* counts = static_cast<const uint32_t*>(buf_tri_counts_.mapped);
  const auto* offsets = static_cast<const uint32_t*>(buf_tri_offsets_.mapped);

  if (stats.total_triangles > 0u) {
    struct EmitPush {
      uint32_t hash_mask;
      uint32_t max_blocks;
      float min_weight;
      float voxel_size;
      uint32_t max_triangles;
    } emit_pc{
        count_pc.hash_mask,  count_pc.max_blocks, count_pc.min_weight,
        count_pc.voxel_size, max_triangles_,
    };

    stats.total_gpu_ms += timing_ms(ctx_.dispatch_sync(
        pipe_mc_emit_,
        {&buf_active_slots_, &mapper.block_meta_buffer(), &mapper.hash_keys_buffer(),
         &mapper.hash_values_buffer(), &mapper.tsdf_pool_buffer(), &mapper.color_pool_buffer(),
         &buf_mc_tables_, &buf_tri_offsets_, &buf_out_vertices_},
        &emit_pc, sizeof(emit_pc), stats.active_blocks));
  }

  const auto* vgpu = static_cast<const MeshVertexGpu*>(buf_out_vertices_.mapped);
  out_blocks.resize(stats.active_blocks);
  for (uint32_t bi = 0u; bi < stats.active_blocks; ++bi) {
    auto& blk = out_blocks[bi];
    blk.block_index = mapper.block_index_for_slot(target_slots[bi]);
    const uint32_t tri_off = offsets[bi];
    const uint32_t tri_cnt =
        (tri_off < max_triangles_) ? std::min(counts[bi], max_triangles_ - tri_off) : 0u;
    if (tri_cnt == 0u) {
      continue;
    }
    const size_t nverts = static_cast<size_t>(tri_cnt) * 3u;
    const size_t v_start = static_cast<size_t>(tri_off) * 3u;
    populate_triangle_mesh(vgpu + v_start, nverts, weld_vertices, blk.mesh);
  }

  return stats;
}

// ---------------- VulkanImagePreprocessor ----------------

VulkanImagePreprocessor::VulkanImagePreprocessor(const vk::VulkanContext& ctx, uint32_t max_width,
                                                 uint32_t max_height)
    : ctx_(ctx), max_pixels_(max_width * max_height) {
  pipe_depth_pre_ = ctx_.create_compute_pipeline(
      vk::resolve_shader_path("image/depth_preprocess.comp.spv"), 2, 24);
  pipe_mask_morph_ =
      ctx_.create_compute_pipeline(vk::resolve_shader_path("image/mask_morph.comp.spv"), 2, 16);

  buf_depth_in_ = ctx_.create_storage_buffer(max_pixels_ * sizeof(float), true);
  buf_depth_out_ = ctx_.create_storage_buffer(max_pixels_ * sizeof(float), true);
  const VkDeviceSize mask_bytes = ((max_pixels_ + 3u) / 4u) * sizeof(uint32_t);
  buf_mask_in_ = ctx_.create_storage_buffer(mask_bytes, true);
  buf_mask_out_ = ctx_.create_storage_buffer(mask_bytes, true);
}

VulkanImagePreprocessor::~VulkanImagePreprocessor() {
  ctx_.destroy_buffer(buf_mask_out_);
  ctx_.destroy_buffer(buf_mask_in_);
  ctx_.destroy_buffer(buf_depth_out_);
  ctx_.destroy_buffer(buf_depth_in_);

  ctx_.destroy_compute_pipeline(pipe_mask_morph_);
  ctx_.destroy_compute_pipeline(pipe_depth_pre_);
}

DepthImage VulkanImagePreprocessor::preprocess_depth(const DepthImage& in_depth, int out_width,
                                                     int out_height, float min_depth_m,
                                                     float max_depth_m) {
  const size_t in_px = static_cast<size_t>(in_depth.width) * static_cast<size_t>(in_depth.height);
  const size_t out_px = static_cast<size_t>(out_width) * static_cast<size_t>(out_height);
  if (in_px > max_pixels_ || out_px > max_pixels_) {
    throw std::runtime_error("Depth dimensions exceed VulkanImagePreprocessor capacity.");
  }

  std::memcpy(buf_depth_in_.mapped, in_depth.data.data(), in_px * sizeof(float));

  struct DepthPush {
    uint32_t in_w, in_h, out_w, out_h;
    float min_d, max_d;
  } pc{
      static_cast<uint32_t>(in_depth.width),
      static_cast<uint32_t>(in_depth.height),
      static_cast<uint32_t>(out_width),
      static_cast<uint32_t>(out_height),
      min_depth_m,
      max_depth_m,
  };

  ctx_.dispatch_sync(pipe_depth_pre_, {&buf_depth_in_, &buf_depth_out_}, &pc, sizeof(pc),
                     (pc.out_w + 15u) / 16u, (pc.out_h + 15u) / 16u, 1u);

  DepthImage out(out_width, out_height, 0.0f);
  std::memcpy(out.data.data(), buf_depth_out_.mapped, out_px * sizeof(float));
  return out;
}

MaskImage VulkanImagePreprocessor::morph_mask(const MaskImage& in_mask, int radius, bool dilate) {
  const size_t px = static_cast<size_t>(in_mask.width) * static_cast<size_t>(in_mask.height);
  if (px > max_pixels_) {
    throw std::runtime_error("Mask dimensions exceed VulkanImagePreprocessor capacity.");
  }
  const size_t words = (px + 3u) / 4u;
  std::memset(buf_mask_in_.mapped, 0, words * sizeof(uint32_t));
  std::memcpy(buf_mask_in_.mapped, in_mask.data.data(), px);

  struct MorphPush {
    uint32_t width;
    uint32_t height;
    int32_t radius;
    uint32_t mode;
  } pc{
      static_cast<uint32_t>(in_mask.width),
      static_cast<uint32_t>(in_mask.height),
      radius,
      dilate ? 0u : 1u,
  };

  ctx_.dispatch_sync(pipe_mask_morph_, {&buf_mask_in_, &buf_mask_out_}, &pc, sizeof(pc),
                     (static_cast<uint32_t>(words) + 255u) / 256u);

  MaskImage out(in_mask.width, in_mask.height, 0u);
  std::memcpy(out.data.data(), buf_mask_out_.mapped, px);
  return out;
}

}  // namespace qublox::gpu
