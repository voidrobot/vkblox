// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox/cpu_ref/cpu_integrators.hpp"
#include "qublox/datasets/rgbd_loader.hpp"
#include "qublox/gpu/vk_esdf_mesh.hpp"
#include "qublox/gpu/vk_tsdf_mapper.hpp"
#include "qublox/io/ply_writer.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void expect_true(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILED: " + msg);
  }
}

void test_gpu_vs_cpu_esdf_plane(const qublox::vk::VulkanContext& ctx) {
  qublox::Camera cam{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};
  qublox::DepthImage depth(640, 480, 2.0f);
  qublox::ColorImage color(640, 480, qublox::pack_rgba8(100, 200, 150, 255));

  constexpr float kVoxelSize = 0.05f;
  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = kVoxelSize;
  gcfg.max_blocks = 4096u;
  gcfg.hash_capacity = 16384u;
  gcfg.integrator.max_integration_distance_m = 4.0f;

  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);
  mapper.integrate_depth(depth, cam, qublox::Transform::identity());
  mapper.integrate_color(color, depth, cam, qublox::Transform::identity());

  // Download TSDF so CPU Exact 3D EDT runs on the exact same TSDF layer.
  qublox::TsdfLayer tsdf_layer(kVoxelSize);
  mapper.download_tsdf_layer(tsdf_layer);

  qublox::cpu_ref::EsdfIntegratorConfig ecfg{};
  ecfg.max_esdf_distance_m = 2.0f;
  ecfg.slice_min_z_m = 1.4f;
  ecfg.slice_max_z_m = 2.1f;

  qublox::EsdfLayer cpu_esdf(kVoxelSize);
  qublox::cpu_ref::compute_esdf_3d(tsdf_layer, ecfg, cpu_esdf);
  const auto cpu_slice = qublox::cpu_ref::extract_esdf_slice_2d(cpu_esdf, ecfg);

  qublox::gpu::VulkanEsdfIntegrator gpu_esdf_int(ctx, 4096u);
  const auto estats = gpu_esdf_int.compute_esdf_3d(mapper, ecfg, 16u);
  const auto gpu_slice = gpu_esdf_int.extract_slice_2d(mapper, ecfg);

  qublox::EsdfLayer gpu_esdf(kVoxelSize);
  gpu_esdf_int.download_esdf_layer(mapper, ecfg, gpu_esdf);

  size_t compared_3d = 0;
  float max_err_3d = 0.0f;
  double sum_err_3d = 0.0;
  for (const auto& bidx : cpu_esdf.get_all_block_indices()) {
    const auto* cb = cpu_esdf.get_block(bidx);
    const auto* gb = gpu_esdf.get_block(bidx);
    expect_true(gb != nullptr, "GPU ESDF block exists");
    for (int i = 0; i < qublox::kVoxelsPerBlock; ++i) {
      const auto& cv = cb->voxels[static_cast<size_t>(i)];
      const auto& gv = gb->voxels[static_cast<size_t>(i)];
      if (cv.observed == 0u) continue;
      expect_true(gv.observed == 1u, "GPU ESDF voxel observed matches CPU");
      const float err = std::abs(cv.distance_m - gv.distance_m);
      max_err_3d = std::max(max_err_3d, err);
      sum_err_3d += static_cast<double>(err);
      ++compared_3d;
    }
  }
  const double mean_err_3d = sum_err_3d / static_cast<double>(compared_3d);

  expect_true(cpu_slice.width == gpu_slice.width && cpu_slice.height == gpu_slice.height,
              "2D ESDF slice dimensions match CPU");
  size_t compared_2d = 0;
  float max_err_2d = 0.0f;
  for (size_t i = 0; i < cpu_slice.distances.size(); ++i) {
    const float cd = cpu_slice.distances[i];
    const float gd = gpu_slice.distances[i];
    if (cd <= qublox::kEsdfUnknownDistance * 0.5f) {
      expect_true(gd <= qublox::kEsdfUnknownDistance * 0.5f, "2D unknown cell matches CPU");
      continue;
    }
    max_err_2d = std::max(max_err_2d, std::abs(cd - gd));
    ++compared_2d;
  }

  std::cout << std::fixed << std::setprecision(5);
  std::cout << "[PASS] test_gpu_vs_cpu_esdf_plane (blocks=" << estats.active_blocks
            << ", iters=" << estats.propagation_iters
            << ", gpu_ms=" << estats.total_gpu_ms
            << ", 3d_vox=" << compared_3d << ", mean_3d=" << mean_err_3d
            << ", max_3d=" << max_err_3d
            << ", 2d_cells=" << compared_2d << ", max_2d=" << max_err_2d << ")\n";

  expect_true(compared_3d > 10000, "Compared >10000 3D ESDF voxels");
  expect_true(mean_err_3d < 0.002, "3D ESDF mean error < 2mm");
  expect_true(max_err_3d < 0.055, "3D ESDF max error <= 1 voxel (block-sweep approx bound)");
  expect_true(max_err_2d < 0.055, "2D ESDF max error <= 1 voxel");

  // Also test GPU Marching Cubes on the exact same plane!
  // Start with a tiny initial triangle capacity (64) to exercise dynamic triangle buffer growth,
  // and enable weld_vertices=true to verify shared-vertex deduplication.
  qublox::gpu::VulkanMeshExtractor mesh_ext(ctx, 4096u, 64u);
  qublox::io::TriangleMesh mesh{};
  const auto mstats = mesh_ext.extract_mesh(mapper, mesh, 1e-4f, true);

  expect_true(mstats.total_triangles > 500u, "Plane mesh has > 500 triangles");
  expect_true(mesh.indices.size() == mstats.total_triangles * 3u,
              "Welded mesh index count equals total_triangles * 3");
  expect_true(mesh.vertices.size() < mesh.indices.size(),
              "Vertex welding deduplicates shared vertices (vertices < indices)");
  expect_true(mesh.num_triangles() == mstats.total_triangles,
              "Welded mesh num_triangles matches total_triangles after dynamic buffer growth");
  float max_z_dev = 0.0f;
  for (size_t i = 0; i < mesh.vertices.size(); ++i) {
    const auto& p = mesh.vertices[i];
    const auto& n = mesh.normals[i];
    expect_true(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z), "Finite vertex");
    const float nlen = n.norm();
    expect_true(std::abs(nlen - 1.0f) < 1e-3f, "Unit normal");
    max_z_dev = std::max(max_z_dev, std::abs(p.z - 2.0f));
    expect_true(std::abs(n.z) > 0.99f, "Plane normal aligned with Z");
  }

  const auto ply_path = std::filesystem::temp_directory_path() / "qublox_test_gpu_mesh.ply";
  const size_t written = qublox::io::write_triangle_mesh_ply(mesh, ply_path);
  expect_true(written == mstats.total_triangles, "PLY triangle count matches");
  std::filesystem::remove(ply_path);

  std::cout << "[PASS] test_gpu_marching_cubes_plane (tris=" << mstats.total_triangles
            << ", gpu_ms=" << mstats.total_gpu_ms
            << ", max_z_dev=" << max_z_dev << "m)\n";
  expect_true(max_z_dev < 0.005f, "Plane surface vertices within 5mm of z=2.0m");

  // Verify incremental dirty-block mesh extraction matches full extraction triangle count exactly!
  const auto dirty_slots = mapper.consume_mesh_dirty_slots();
  expect_true(!dirty_slots.empty(), "Dirty slots tracked after integrate_depth");
  std::vector<qublox::gpu::MeshBlockData> inc_blocks;
  const auto inc_stats = mesh_ext.extract_blocks_incremental(mapper, dirty_slots, inc_blocks);
  expect_true(inc_stats.total_triangles == mstats.total_triangles,
              "Incremental mesh stats triangle count matches full extract_mesh");
  size_t inc_tri_sum = 0;
  for (const auto& b : inc_blocks) {
    inc_tri_sum += b.mesh.num_triangles();
  }
  expect_true(inc_tri_sum == mstats.total_triangles,
              "Incremental dirty-block mesh total triangles matches full extract_mesh");
  expect_true(mapper.consume_mesh_dirty_slots().empty(), "Dirty slots cleared after consume");
  std::cout << "[PASS] test_gpu_marching_cubes_incremental (dirty_blocks=" << dirty_slots.size()
            << ", inc_tris=" << inc_tri_sum << ")\n";
}

void test_gpu_esdf_and_mesh_3dmatch(const qublox::vk::VulkanContext& ctx) {
  const char* env_dir = std::getenv("QUBLOX_3DMATCH_DIR");
  if (env_dir == nullptr || std::string(env_dir).empty()) {
    std::cout << "[SKIP] test_gpu_esdf_and_mesh_3dmatch (QUBLOX_3DMATCH_DIR not set)\n";
    return;
  }

  qublox::datasets::ThreeDMatchLoader loader(env_dir);
  constexpr float kVoxelSize = 0.05f;
  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = kVoxelSize;
  gcfg.max_blocks = 8192u;
  gcfg.hash_capacity = 32768u;
  gcfg.integrator.max_integration_distance_m = 5.0f;

  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);
  for (size_t i = 0; i < loader.num_frames(); ++i) {
    const auto frame = loader.load_frame(i);
    mapper.integrate_depth(frame.depth, frame.camera, frame.T_L_C);
    if (!frame.color.empty()) {
      mapper.integrate_color(frame.color, frame.depth, frame.camera, frame.T_L_C);
    }
  }

  qublox::TsdfLayer tsdf_layer(kVoxelSize);
  mapper.download_tsdf_layer(tsdf_layer);

  qublox::cpu_ref::EsdfIntegratorConfig ecfg{};
  ecfg.max_esdf_distance_m = 2.0f;
  ecfg.slice_min_z_m = 0.1f;
  ecfg.slice_max_z_m = 1.5f;

  qublox::EsdfLayer cpu_esdf(kVoxelSize);
  qublox::cpu_ref::compute_esdf_3d(tsdf_layer, ecfg, cpu_esdf);

  qublox::gpu::VulkanEsdfIntegrator gpu_esdf_int(ctx, 8192u);
  const auto estats = gpu_esdf_int.compute_esdf_3d(mapper, ecfg, 16u);
  qublox::EsdfLayer gpu_esdf(kVoxelSize);
  gpu_esdf_int.download_esdf_layer(mapper, ecfg, gpu_esdf);

  size_t compared = 0;
  double sum_err = 0.0;
  for (const auto& bidx : cpu_esdf.get_all_block_indices()) {
    const auto* cb = cpu_esdf.get_block(bidx);
    const auto* gb = gpu_esdf.get_block(bidx);
    if (gb == nullptr) continue;
    for (int i = 0; i < qublox::kVoxelsPerBlock; ++i) {
      if (cb->voxels[static_cast<size_t>(i)].observed == 0u) continue;
      sum_err += std::abs(cb->voxels[static_cast<size_t>(i)].distance_m -
                          gb->voxels[static_cast<size_t>(i)].distance_m);
      ++compared;
    }
  }
  const double mean_err = sum_err / static_cast<double>(compared);

  qublox::gpu::VulkanMeshExtractor mesh_ext(ctx, 8192u, 524288u);
  qublox::io::TriangleMesh mesh{};
  const auto mstats = mesh_ext.extract_mesh(mapper, mesh);
  expect_true(mstats.total_triangles > 5000u, "3DMatch mesh has > 5000 triangles");
  for (const auto& p : mesh.vertices) {
    expect_true(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z),
                "3DMatch mesh vertex finite");
  }

  std::cout << std::fixed << std::setprecision(4);
  std::cout << "[PASS] test_gpu_esdf_and_mesh_3dmatch (esdf_ms=" << estats.total_gpu_ms
            << ", esdf_iters=" << estats.propagation_iters
            << ", esdf_mean_err=" << mean_err << "m"
            << ", mesh_tris=" << mstats.total_triangles
            << ", mesh_ms=" << mstats.total_gpu_ms << ")\n";
  expect_true(mean_err < 0.02, "3DMatch 3D ESDF mean error < 2cm");
}

void test_gpu_image_preprocessor(const qublox::vk::VulkanContext& ctx) {
  qublox::gpu::VulkanImagePreprocessor pre(ctx, 640u, 480u);

  // 1. Depth clamp + 2x downsample
  qublox::DepthImage in_d(640, 480, 2.5f);
  in_d.at(0, 0) = 0.05f;   // Below min_depth (0.5m) -> ignored
  in_d.at(1, 0) = 1.25f;   // Valid min in 2x2 block -> selected
  in_d.at(10, 10) = 9.0f;  // Above max_depth (4.0m) -> ignored
  in_d.at(11, 10) = 9.0f;
  in_d.at(10, 11) = 9.0f;
  in_d.at(11, 11) = 9.0f;

  const auto out_d = pre.preprocess_depth(in_d, 320, 240, 0.5f, 4.0f);
  expect_true(out_d.width == 320 && out_d.height == 240, "Downsampled dimensions 320x240");
  expect_true(std::abs(out_d.at(0, 0) - 1.25f) < 1e-5f, "Min-valid depth selected in 2x2 block");
  expect_true(out_d.at(5, 5) == 0.0f, "Out-of-range block clamped to 0.0");
  expect_true(std::abs(out_d.at(100, 100) - 2.5f) < 1e-5f, "Normal depth preserved");

  // 2. Binary mask dilation + erosion
  qublox::MaskImage in_m(64, 64, 0u);
  in_m.at(32, 32) = 1u;

  const auto dilated = pre.morph_mask(in_m, 2, true);
  int dilated_count = 0;
  for (uint8_t v : dilated.data) dilated_count += (v != 0u ? 1 : 0);
  expect_true(dilated_count == 25, "Single pixel dilated by radius=2 produces 5x5=25 pixels");

  const auto eroded = pre.morph_mask(dilated, 1, false);
  int eroded_count = 0;
  for (uint8_t v : eroded.data) eroded_count += (v != 0u ? 1 : 0);
  expect_true(eroded_count == 9, "5x5 mask eroded by radius=1 produces 3x3=9 pixels");

  std::cout << "[PASS] test_gpu_image_preprocessor (depth_downsample + mask_dilate/erode)\n";
}

}  // namespace

int main() {
  try {
    qublox::vk::ContextOptions opts{};
    opts.enable_validation = true;
    qublox::vk::VulkanContext ctx(opts);

    std::cout << "[test_vk_esdf_mesh] Active device: " << ctx.device_info().device_name
              << " (" << qublox::vk::device_type_to_string(ctx.device_info().device_type) << ")"
              << ", validation=" << (ctx.validation_enabled() ? "ON" : "OFF") << "\n";

    test_gpu_vs_cpu_esdf_plane(ctx);
    test_gpu_esdf_and_mesh_3dmatch(ctx);
    test_gpu_image_preprocessor(ctx);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
