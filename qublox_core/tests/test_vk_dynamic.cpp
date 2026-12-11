#include "qublox/gpu/vk_dynamic_mapper.hpp"
#include "qublox/gpu/vk_esdf_mesh.hpp"
#include "qublox/gpu/vk_tsdf_mapper.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <cmath>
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

const qublox::TsdfVoxel* sample_tsdf(const qublox::TsdfLayer& layer, const qublox::Vec3f& p) {
  const float vs = layer.voxel_size();
  const qublox::Index3D bidx = qublox::position_to_block_index(p, vs);
  const auto* blk = layer.get_block(bidx);
  if (blk == nullptr) return nullptr;
  const int gx = static_cast<int>(std::floor(p.x / vs));
  const int gy = static_cast<int>(std::floor(p.y / vs));
  const int gz = static_cast<int>(std::floor(p.z / vs));
  return &blk->at(gx - bidx.x * 8, gy - bidx.y * 8, gz - bidx.z * 8);
}

const qublox::EsdfVoxel* sample_esdf(const qublox::EsdfLayer& layer, const qublox::Vec3f& p) {
  const float vs = layer.voxel_size();
  const qublox::Index3D bidx = qublox::position_to_block_index(p, vs);
  const auto* blk = layer.get_block(bidx);
  if (blk == nullptr) return nullptr;
  const int gx = static_cast<int>(std::floor(p.x / vs));
  const int gy = static_cast<int>(std::floor(p.y / vs));
  const int gz = static_cast<int>(std::floor(p.z / vs));
  return &blk->at(gx - bidx.x * 8, gy - bidx.y * 8, gz - bidx.z * 8);
}

void test_dynamic_ghost_suppression_and_esdf(const qublox::vk::VulkanContext& ctx) {
  qublox::Camera cam{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};
  constexpr float kVoxelSize = 0.05f;

  // Static background wall at z = 3.0m
  qublox::DepthImage bg_depth(640, 480, 3.0f);
  qublox::MaskImage empty_mask(640, 480, 0u);

  // Dynamic object at z = 1.5m in center region with BYOW 2D segmentation mask
  qublox::DepthImage dyn_depth = bg_depth;
  qublox::MaskImage dyn_mask(640, 480, 0u);
  for (int v = 180; v < 300; ++v) {
    for (int u = 260; u < 380; ++u) {
      dyn_depth.at(u, v) = 1.5f;
      dyn_mask.at(u, v) = 1u;
    }
  }

  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = kVoxelSize;
  gcfg.max_blocks = 4096u;
  gcfg.hash_capacity = 16384u;
  gcfg.integrator.max_integration_distance_m = 4.0f;

  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);
  qublox::gpu::VulkanEsdfIntegrator esdf_int(ctx, 4096u);
  qublox::gpu::VulkanDynamicLayer dyn_layer(ctx, 4096u);

  qublox::cpu_ref::EsdfIntegratorConfig ecfg{};
  ecfg.max_esdf_distance_m = 2.0f;
  ecfg.slice_min_z_m = 1.0f;
  ecfg.slice_max_z_m = 3.1f;

  // Phase A: Establish static background wall (3 frames) + Freespace progression
  uint32_t t_ms = 0u;
  for (int f = 0; f < 3; ++f) {
    mapper.integrate_depth(bg_depth, cam, qublox::Transform::identity(), &empty_mask);
    dyn_layer.update_freespace(mapper, t_ms, 500u);
    t_ms += 500u;
  }
  // One more tick past 1000ms to confirm high-confidence freespace transition
  dyn_layer.update_freespace(mapper, t_ms, 500u);
  const size_t hc_freespace = dyn_layer.count_high_confidence_freespace_voxels(mapper);
  expect_true(hc_freespace > 1000u, "High-confidence freespace voxels established (>1000)");

  // Phase B: Dynamic object appears at z = 1.5m with BYOW 2D mask (3 frames)
  for (int f = 0; f < 3; ++f) {
    mapper.integrate_depth(dyn_depth, cam, qublox::Transform::identity(), &dyn_mask);
    dyn_layer.integrate_dynamic_occupancy(mapper, true);
  }

  // 1. Verify static TSDF at z = 1.5m is NOT corrupted by the dynamic object (still positive freespace > 0.15m)
  qublox::TsdfLayer tsdf_after_dyn(kVoxelSize);
  mapper.download_tsdf_layer(tsdf_after_dyn);
  const auto* tv_dyn_pos = sample_tsdf(tsdf_after_dyn, {0.025f, 0.025f, 1.525f});
  expect_true(tv_dyn_pos != nullptr && tv_dyn_pos->distance > 0.15f,
              "Static TSDF at z=1.525m remains uncorrupted freespace (no ghosting)");

  // 2. Verify dynamic Occupancy layer detects the object
  const size_t dyn_occ_present = dyn_layer.count_dynamic_occupied_voxels(mapper);
  expect_true(dyn_occ_present > 50u, "Dynamic Occupancy layer detected >50 occupied voxels");

  // 3. Verify combined 3D/2D ESDF sees the dynamic object as distance == 0.0m at z=1.525m
  dyn_layer.compute_combined_esdf_3d(mapper, esdf_int, ecfg, 16u);
  qublox::EsdfLayer esdf_present(kVoxelSize);
  esdf_int.download_esdf_layer(mapper, ecfg, esdf_present);
  const auto* ev_present = sample_esdf(esdf_present, {0.025f, 0.025f, 1.525f});
  expect_true(ev_present != nullptr && ev_present->is_site == 1u && ev_present->distance_m < 0.05f,
              "Combined ESDF marks dynamic object at z=1.525m as obstacle site");

  // Phase C: Dynamic object leaves -> background observed + fast occupancy decay (8 frames)
  for (int f = 0; f < 8; ++f) {
    mapper.integrate_depth(bg_depth, cam, qublox::Transform::identity(), &empty_mask);
    dyn_layer.integrate_dynamic_occupancy(mapper, true);
    dyn_layer.decay_dynamic_occupancy(mapper);
  }

  const size_t dyn_occ_after = dyn_layer.count_dynamic_occupied_voxels(mapper);
  expect_true(dyn_occ_after == 0u, "Dynamic Occupancy fully decayed to 0 after object leaves");

  // Recompute combined ESDF and verify z=1.525m recovers to freespace (~1.5m from wall at z=3.0m)
  const auto estats = dyn_layer.compute_combined_esdf_3d(mapper, esdf_int, ecfg, 16u);
  qublox::EsdfLayer esdf_cleared(kVoxelSize);
  esdf_int.download_esdf_layer(mapper, ecfg, esdf_cleared);
  const auto* ev_cleared = sample_esdf(esdf_cleared, {0.025f, 0.025f, 1.525f});
  expect_true(ev_cleared != nullptr && ev_cleared->distance_m > 1.2f,
              "Combined ESDF at z=1.525m recovered to freespace (>1.2m) after object leaves");

  const auto slice_cleared = esdf_int.extract_slice_2d(mapper, ecfg);
  expect_true(slice_cleared.width > 0 && slice_cleared.height > 0, "2D ESDF slice valid");

  // Also verify compute_fast_slice_2d (Z-column squash + exact 2D EDT) directly!
  double fast_ms = 0.0;
  const auto fast_slice = dyn_layer.compute_fast_slice_2d(mapper, ecfg, true, &fast_ms);
  expect_true(fast_slice.width == slice_cleared.width && fast_slice.height == slice_cleared.height,
              "Fast 2D slice dimensions match 3D-extracted 2D slice");
  size_t fast_obs = 0;
  for (float d : fast_slice.distances) {
    if (d > qublox::kEsdfUnknownDistance * 0.5f) {
      expect_true(d >= 0.0f && d <= ecfg.max_esdf_distance_m + 1e-3f,
                  "Fast 2D slice distance in [0, max_esdf_distance_m]");
      ++fast_obs;
    }
  }
  expect_true(fast_obs > 100u, "Fast 2D slice has >100 observed cells");

  // Re-introduce dynamic object and confirm compute_fast_slice_2d drops distance near (0,0) to 0.0m!
  for (int f = 0; f < 3; ++f) {
    mapper.integrate_depth(dyn_depth, cam, qublox::Transform::identity(), &dyn_mask);
    dyn_layer.integrate_dynamic_occupancy(mapper, true);
  }
  const auto fast_with_dyn = dyn_layer.compute_fast_slice_2d(mapper, ecfg, true);
  size_t zero_cells_dyn = 0;
  for (float d : fast_with_dyn.distances) {
    if (d >= 0.0f && d < 1e-3f) ++zero_cells_dyn;
  }
  expect_true(zero_cells_dyn > 10u, "Fast 2D slice detects dynamic obstacle cells at distance == 0");

  std::cout << std::fixed << std::setprecision(3);
  std::cout << "[PASS] test_dynamic_ghost_suppression_and_esdf (hc_freespace=" << hc_freespace
            << ", dyn_occ_present=" << dyn_occ_present
            << ", dyn_occ_after=" << dyn_occ_after
            << ", esdf_cleared_d=" << ev_cleared->distance_m << "m"
            << ", fast_2d_obs=" << fast_obs << ", fast_2d_dyn_zeros=" << zero_cells_dyn
            << ", combined_esdf_ms=" << estats.total_gpu_ms
            << ", dmabuf_enabled=" << (ctx.dmabuf_import_enabled() ? "YES" : "NO") << ")\n";
}

}  // namespace

int main() {
  try {
    qublox::vk::ContextOptions opts{};
    opts.enable_validation = true;
    qublox::vk::VulkanContext ctx(opts);

    std::cout << "[test_vk_dynamic] Active device: " << ctx.device_info().device_name
              << " (" << qublox::vk::device_type_to_string(ctx.device_info().device_type) << ")"
              << ", dmabuf=" << (ctx.dmabuf_import_enabled() ? "ON" : "OFF") << "\n";

    test_dynamic_ghost_suppression_and_esdf(ctx);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
