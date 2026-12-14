// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/gpu/vk_dynamic_mapper.hpp"
#include "vkblox/gpu/vk_esdf_mesh.hpp"
#include "vkblox/gpu/vk_tsdf_mapper.hpp"
#include "vkblox/vulkan/vk_context.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace vkblox;

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILED: " + msg);
  }
}

}  // namespace

int main() {
  try {
    vk::ContextOptions opts{};
    opts.enable_validation = true;
    vk::VulkanContext ctx(opts);
    check(ctx.buffer_device_address_enabled(), "Vulkan 1.2 bufferDeviceAddress must be enabled");

    // Start at 1 chunk (8,192 blocks) with unlimited growth (max_blocks = 0) and small hash table
    // (16,384).
    gpu::VulkanTsdfMapperConfig mcfg{};
    mcfg.voxel_size_m = 0.05f;
    mcfg.max_blocks = 0u;  // unlimited
    mcfg.initial_blocks = vk::kBlocksPerChunk;
    mcfg.hash_capacity = 16384u;  // Forces >= 2 rehashes as blocks exceed 20,000
    mcfg.max_image_width = 320u;
    mcfg.max_image_height = 240u;
    mcfg.integrator.max_integration_distance_m = 5.0f;
    mcfg.integrator.raycast_subsampling_factor = 1;

    gpu::VulkanTsdfMapper mapper(ctx, mcfg);
    gpu::VulkanEsdfIntegrator esdf(ctx, vk::kBlocksPerChunk);
    gpu::VulkanMeshExtractor mesh_ext(ctx, vk::kBlocksPerChunk, 524288u);
    gpu::VulkanDynamicLayer dyn(ctx, vk::kBlocksPerChunk);

    check(mapper.chunk_count() == 1u, "Initial chunk_count must be 1");
    check(mapper.hash_capacity() == 16384u, "Initial hash_capacity must be 16384");

    Camera cam{};
    cam.width = 320;
    cam.height = 240;
    cam.fx = 220.0f;
    cam.fy = 220.0f;
    cam.cx = 160.0f;
    cam.cy = 120.0f;

    // Constant 4.5 m depth plane creates a wide frustum of allocated blocks per camera pose.
    DepthImage depth(cam.width, cam.height, 4.5f);
    MaskImage mask(cam.width, cam.height, 0u);
    for (int y = 100; y < 140; ++y) {
      for (int x = 140; x < 180; ++x) {
        mask.at(x, y) = 255u;
      }
    }

    // Translate camera along a grid of non-overlapping positions until > 26,000 blocks are
    // allocated (forces >= 4 BDA chunks and >= 2 GPU hash table rehashes: 16384 -> 65536 ->
    // 262144).
    uint32_t step = 0u;
    while (mapper.allocated_block_count() <= 26000u && step < 120u) {
      const uint32_t grid_row = step / 12u;
      const float tx = static_cast<float>(step % 12u) * 6.0f;
      const float ty = static_cast<float>(grid_row) * 6.0f;
      const Transform T_L_C = Transform::from_translation_quaternion(Vec3f{tx, ty, 0.5f},
                                                                     Quatf{1.0f, 0.0f, 0.0f, 0.0f});
      const auto stats = mapper.integrate_depth(depth, cam, T_L_C, &mask);
      check(stats.overflow_count == 0u,
            "Unexpected overflow_count=" + std::to_string(stats.overflow_count) +
                " at step=" + std::to_string(step));
      if (step < 5u || mapper.allocated_block_count() > 20000u) {
        dyn.integrate_dynamic_occupancy(mapper, true);
      }
      ++step;
    }

    const uint32_t allocated = mapper.allocated_block_count();
    const uint32_t active = mapper.active_block_count();
    const uint32_t chunks = mapper.chunk_count();
    const uint32_t rehashes = mapper.rehash_count();

    std::cout << "[test_vk_dynamic_growth] steps=" << step << " allocated=" << allocated
              << " active=" << active << " capacity=" << mapper.capacity_blocks()
              << " chunks=" << chunks << " hash_capacity=" << mapper.hash_capacity()
              << " rehashes=" << rehashes << "\n";

    check(allocated > 20000u, "Must allocate > 20,000 blocks");
    check(active == allocated, "All allocated blocks must survive rehashes without loss");
    check(chunks >= 3u, "Must grow to >= 3 BDA chunks");
    check(rehashes >= 2u, "Must perform >= 2 GPU hash rehashes");

    // Verify TSDF layer download across all chunks.
    TsdfLayer tsdf_layer(mcfg.voxel_size_m);
    mapper.download_tsdf_layer(tsdf_layer);
    check(tsdf_layer.num_blocks() == active,
          "Downloaded TSDF block count must equal active_block_count");

    // Verify downstream layers auto-sync capacity across 3+ chunks cleanly.
    cpu_ref::EsdfIntegratorConfig ecfg{};
    ecfg.slice_min_z_m = 0.25f;
    ecfg.slice_max_z_m = 0.65f;

    const auto slice_comb = dyn.compute_fast_slice_2d(mapper, ecfg, gpu::Slice2DMode::kCombined);
    check(slice_comb.width > 0 && slice_comb.height > 0, "Combined 2D slice must be non-empty");

    const auto slice_dyn = dyn.compute_fast_slice_2d(mapper, ecfg, gpu::Slice2DMode::kDynamicOnly);
    check(slice_dyn.width == slice_comb.width && slice_dyn.height == slice_comb.height,
          "Dynamic-only 2D slice dimensions must match combined slice");

    // Verify 3D ESDF auto-sync on 3+ chunks.
    const auto esdf_stats = esdf.compute_esdf_3d(mapper, ecfg, 4u);
    check(esdf_stats.active_blocks == active, "3D ESDF active_blocks mismatch");
    const auto esdf_slice = esdf.extract_slice_2d(mapper, ecfg);
    check(esdf_slice.width > 0 && esdf_slice.height > 0, "3D ESDF slice must be non-empty");

    // Verify Mesh extraction auto-sync on 3+ chunks.
    io::TriangleMesh mesh{};
    const auto mesh_stats = mesh_ext.extract_mesh(mapper, mesh);
    check(mesh_stats.active_blocks == active, "Mesh extractor active_blocks mismatch");
    check(mesh_stats.total_triangles > 0u, "Mesh extractor must emit triangles");

    // Verify block decay + dynamic pool slot clearing.
    const uint32_t evicted = mapper.decay_blocks(Vec3f{0.0f, 0.0f, 0.5f}, 10.0f, 0u);
    check(evicted > 0u, "Spatial decay must evict distant blocks");
    check(mapper.last_evicted_slots().size() == evicted,
          "last_evicted_slots size must match evicted count");
    dyn.clear_slots(mapper.last_evicted_slots());

    std::cout << "[test_vk_dynamic_growth] PASS (evicted=" << evicted
              << ", tris=" << mesh_stats.total_triangles << ")\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
