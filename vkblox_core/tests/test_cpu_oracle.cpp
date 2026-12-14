// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/cpu_ref/cpu_integrators.hpp"
#include "vkblox/datasets/rgbd_loader.hpp"
#include "vkblox/io/ply_writer.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void expect_true(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILED: " + msg);
  }
}

void expect_near(float actual, float expected, float tol, const std::string& msg) {
  if (std::abs(actual - expected) > tol) {
    throw std::runtime_error("TEST FAILED: " + msg + " (actual=" + std::to_string(actual) +
                             ", expected=" + std::to_string(expected) +
                             ", tol=" + std::to_string(tol) + ")");
  }
}

const vkblox::TsdfVoxel* sample_tsdf_at(const vkblox::TsdfLayer& layer, const vkblox::Vec3f& p) {
  const float vs = layer.voxel_size();
  const vkblox::Index3D bidx = vkblox::position_to_block_index(p, vs);
  const auto* block = layer.get_block(bidx);
  if (block == nullptr)
    return nullptr;
  const int gx = static_cast<int>(std::floor(p.x / vs));
  const int gy = static_cast<int>(std::floor(p.y / vs));
  const int gz = static_cast<int>(std::floor(p.z / vs));
  const int vx = gx - bidx.x * vkblox::kVoxelsPerSide;
  const int vy = gy - bidx.y * vkblox::kVoxelsPerSide;
  const int vz = gz - bidx.z * vkblox::kVoxelsPerSide;
  return &block->at(vx, vy, vz);
}

const vkblox::EsdfVoxel* sample_esdf_at(const vkblox::EsdfLayer& layer, const vkblox::Vec3f& p) {
  const float vs = layer.voxel_size();
  const vkblox::Index3D bidx = vkblox::position_to_block_index(p, vs);
  const auto* block = layer.get_block(bidx);
  if (block == nullptr)
    return nullptr;
  const int gx = static_cast<int>(std::floor(p.x / vs));
  const int gy = static_cast<int>(std::floor(p.y / vs));
  const int gz = static_cast<int>(std::floor(p.z / vs));
  const int vx = gx - bidx.x * vkblox::kVoxelsPerSide;
  const int vy = gy - bidx.y * vkblox::kVoxelsPerSide;
  const int vz = gz - bidx.z * vkblox::kVoxelsPerSide;
  return &block->at(vx, vy, vz);
}

void test_synthetic_plane_tsdf_and_esdf() {
  vkblox::Camera cam{};
  cam.fx = 500.0f;
  cam.fy = 500.0f;
  cam.cx = 320.0f;
  cam.cy = 240.0f;
  cam.width = 640;
  cam.height = 480;

  constexpr float kPlaneZ = 2.0f;
  vkblox::DepthImage depth(cam.width, cam.height, kPlaneZ);
  vkblox::ColorImage color(cam.width, cam.height, vkblox::pack_rgba8(64, 128, 255, 255));

  constexpr float kVoxelSize = 0.05f;
  vkblox::TsdfLayer tsdf(kVoxelSize);
  vkblox::ColorLayer colors(kVoxelSize);
  vkblox::cpu_ref::TsdfIntegratorConfig cfg{};
  cfg.truncation_distance_vox = 4.0f;  // 0.20 m
  cfg.max_integration_distance_m = 4.0f;

  const size_t updated =
      vkblox::cpu_ref::integrate_depth_tsdf(depth, cam, vkblox::Transform::identity(), cfg, tsdf);
  expect_true(updated > 10000, "Expected >10000 updated TSDF voxels for plane");

  const size_t color_updated = vkblox::cpu_ref::integrate_color(
      color, depth, cam, vkblox::Transform::identity(), cfg, tsdf, colors);
  expect_true(color_updated > 1000, "Expected >1000 updated Color voxels for plane");

  // Check exact projective TSDF along optical axis (x=0.025, y=0.025) with default
  // kInverseSquareWeight.
  const auto* v_front_near = sample_tsdf_at(tsdf, {0.025f, 0.025f, 1.975f});
  expect_true(v_front_near != nullptr && v_front_near->weight > 0.0f, "v_front_near observed");
  expect_near(v_front_near->distance, 0.025f, 1e-4f, "TSDF at z=1.975m");
  expect_near(v_front_near->weight, 1.0f / (1.975f * 1.975f), 1e-4f,
              "InverseSquare weight at z=1.975m");

  const auto* v_front_mid = sample_tsdf_at(tsdf, {0.025f, 0.025f, 1.825f});
  expect_true(v_front_mid != nullptr && v_front_mid->weight > 0.0f, "v_front_mid observed");
  expect_near(v_front_mid->distance, 0.175f, 1e-4f, "TSDF at z=1.825m");

  const auto* v_front_trunc = sample_tsdf_at(tsdf, {0.025f, 0.025f, 1.525f});
  expect_true(v_front_trunc != nullptr && v_front_trunc->weight > 0.0f, "v_front_trunc observed");
  expect_near(v_front_trunc->distance, 0.200f, 1e-4f, "TSDF truncated at z=1.525m");

  const auto* v_behind_near = sample_tsdf_at(tsdf, {0.025f, 0.025f, 2.075f});
  expect_true(v_behind_near != nullptr && v_behind_near->weight > 0.0f, "v_behind_near observed");
  expect_near(v_behind_near->distance, -0.075f, 1e-4f, "TSDF behind surface at z=2.075m");

  const auto* v_behind_far = sample_tsdf_at(tsdf, {0.025f, 0.025f, 2.325f});
  expect_true(v_behind_far == nullptr || v_behind_far->weight == 0.0f, "Behind -trunc unobserved");

  // Compute exact 3D ESDF and 2D slice (upstream site rule: is_inside && |tsdf| <=
  // max_site_distance_m).
  vkblox::EsdfLayer esdf(kVoxelSize);
  vkblox::cpu_ref::EsdfIntegratorConfig esdf_cfg{};
  esdf_cfg.max_site_distance_vox = 1.0f;  // 0.05 m -> z=2.025 (-0.025m) is inside site
  esdf_cfg.max_esdf_distance_m = 2.0f;
  esdf_cfg.slice_min_z_m = 1.4f;
  esdf_cfg.slice_max_z_m = 2.1f;

  vkblox::cpu_ref::compute_esdf_3d(tsdf, esdf_cfg, esdf);

  const auto* e_site = sample_esdf_at(esdf, {0.025f, 0.025f, 2.025f});
  expect_true(e_site != nullptr && e_site->is_site == 1u && e_site->is_inside == 1u,
              "z=2.025m (distance=-0.025m) is upstream ESDF site");
  expect_near(e_site->distance_m, 0.0f, 1e-4f, "ESDF at site == 0");

  const auto* e_away = sample_esdf_at(esdf, {0.025f, 0.025f, 1.525f});
  expect_true(e_away != nullptr && e_away->observed == 1u, "z=1.525m observed in ESDF");
  // Nearest site is at z=2.025m -> distance = 2.025 - 1.525 = 0.50 m (10 voxels).
  expect_near(e_away->distance_m, 0.50f, 1e-4f, "Exact 3D ESDF at z=1.525m == 0.50m");

  const auto slice = vkblox::cpu_ref::extract_esdf_slice_2d(esdf, esdf_cfg);
  expect_true(slice.width > 0 && slice.height > 0, "2D ESDF slice non-empty");
  size_t observed_cells = 0;
  for (float d : slice.distances) {
    if (d > vkblox::kEsdfUnknownDistance * 0.5f) {
      ++observed_cells;
    }
  }
  expect_true(observed_cells > 100, "2D ESDF slice has >100 observed cells");

  // PLY export check
  const auto ply_path = std::filesystem::temp_directory_path() / "vkblox_test_plane.ply";
  const size_t ply_verts = vkblox::io::write_tsdf_surface_ply(tsdf, &colors, ply_path);
  expect_true(ply_verts > 500, "PLY exported >500 surface vertices");
  std::filesystem::remove(ply_path);

  std::cout << "[PASS] test_synthetic_plane_tsdf_and_esdf (updated=" << updated
            << ", ply_verts=" << ply_verts << ", slice_obs=" << observed_cells << ")\n";
}

void test_dynamic_mask_blocks_tsdf_update() {
  vkblox::Camera cam{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};
  vkblox::DepthImage depth(640, 480, 2.0f);
  vkblox::MaskImage mask(640, 480, 0u);

  // Mask out center 200x200 region.
  for (int v = 140; v < 340; ++v) {
    for (int u = 220; u < 420; ++u) {
      mask.at(u, v) = 1u;
    }
  }

  vkblox::TsdfLayer tsdf(0.05f);
  vkblox::cpu_ref::TsdfIntegratorConfig cfg{};
  vkblox::cpu_ref::integrate_depth_tsdf(depth, cam, vkblox::Transform::identity(), cfg, tsdf,
                                        &mask);

  const auto* masked_vox = sample_tsdf_at(tsdf, {0.025f, 0.025f, 1.975f});
  expect_true(masked_vox == nullptr || masked_vox->weight == 0.0f,
              "Masked center voxel must not be updated in static TSDF");

  const auto* unmasked_vox = sample_tsdf_at(tsdf, {0.825f, 0.025f, 1.975f});
  expect_true(unmasked_vox != nullptr && unmasked_vox->weight > 0.0f,
              "Unmasked outer voxel must be updated");

  std::cout << "[PASS] test_dynamic_mask_blocks_tsdf_update\n";
}

void test_3dmatch_if_available() {
  const char* env_dir = std::getenv("VKBLOX_3DMATCH_DIR");
  if (env_dir == nullptr || std::string(env_dir).empty()) {
    std::cout << "[SKIP] test_3dmatch_if_available (VKBLOX_3DMATCH_DIR not set)\n";
    return;
  }
  vkblox::datasets::ThreeDMatchLoader loader(env_dir);
  expect_true(loader.num_frames() >= 3, "3DMatch fixture has >= 3 frames");

  vkblox::TsdfLayer tsdf(0.05f);
  vkblox::ColorLayer colors(0.05f);
  vkblox::cpu_ref::TsdfIntegratorConfig cfg{};
  for (size_t i = 0; i < loader.num_frames(); ++i) {
    const auto frame = loader.load_frame(i);
    vkblox::cpu_ref::integrate_depth_tsdf(frame.depth, frame.camera, frame.T_L_C, cfg, tsdf);
    if (!frame.color.empty()) {
      vkblox::cpu_ref::integrate_color(frame.color, frame.depth, frame.camera, frame.T_L_C, cfg,
                                       tsdf, colors);
    }
  }
  expect_true(tsdf.num_blocks() > 50, "3DMatch integrated > 50 blocks");
  std::cout << "[PASS] test_3dmatch_if_available (frames=" << loader.num_frames()
            << ", blocks=" << tsdf.num_blocks() << ")\n";
}

}  // namespace

int main() {
  try {
    test_synthetic_plane_tsdf_and_esdf();
    test_dynamic_mask_blocks_tsdf_update();
    test_3dmatch_if_available();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
