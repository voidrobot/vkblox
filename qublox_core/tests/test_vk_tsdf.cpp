// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox/cpu_ref/cpu_integrators.hpp"
#include "qublox/datasets/rgbd_loader.hpp"
#include "qublox/gpu/vk_tsdf_mapper.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void expect_true(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILED: " + msg);
  }
}

void compare_tsdf_layers(const qublox::TsdfLayer& cpu_layer, const qublox::TsdfLayer& gpu_layer,
                         const std::string& label, float dist_tol, float weight_tol,
                         double min_within_tol_ratio = 1.0) {
  size_t matched = 0;
  size_t within_tol = 0;
  size_t cpu_only = 0;
  float max_dist_err = 0.0f;
  float max_weight_err = 0.0f;
  double sum_dist_err = 0.0;

  for (const auto& bidx : cpu_layer.get_all_block_indices()) {
    const auto* cb = cpu_layer.get_block(bidx);
    const auto* gb = gpu_layer.get_block(bidx);
    for (int i = 0; i < qublox::kVoxelsPerBlock; ++i) {
      const auto& cv = cb->voxels[static_cast<size_t>(i)];
      if (cv.weight <= 0.0f)
        continue;
      if (gb == nullptr || gb->voxels[static_cast<size_t>(i)].weight <= 0.0f) {
        ++cpu_only;
        continue;
      }
      const auto& gv = gb->voxels[static_cast<size_t>(i)];
      const float derr = std::abs(cv.distance - gv.distance);
      const float werr = std::abs(cv.weight - gv.weight);
      if (derr <= dist_tol && werr <= weight_tol) {
        ++within_tol;
      }
      max_dist_err = std::max(max_dist_err, derr);
      max_weight_err = std::max(max_weight_err, werr);
      sum_dist_err += static_cast<double>(derr);
      ++matched;
    }
  }

  const double mean_dist_err = (matched > 0) ? (sum_dist_err / static_cast<double>(matched)) : 0.0;
  const double within_ratio =
      (matched > 0) ? (static_cast<double>(within_tol) / static_cast<double>(matched)) : 0.0;
  std::cout << std::fixed << std::setprecision(6);
  std::cout << "[COMPARE " << label << "] cpu_blocks=" << cpu_layer.num_blocks()
            << ", gpu_blocks=" << gpu_layer.num_blocks() << ", matched_vox=" << matched
            << ", cpu_only_vox=" << cpu_only << ", within_tol=" << (within_ratio * 100.0) << "%"
            << ", mean_dist_err=" << mean_dist_err << ", max_dist_err=" << max_dist_err
            << ", max_weight_err=" << max_weight_err << "\n";

  expect_true(matched > 1000, label + ": matched voxels > 1000");
  const double miss_ratio = static_cast<double>(cpu_only) / static_cast<double>(matched + cpu_only);
  expect_true(miss_ratio < 0.002, label + ": cpu_only ratio < 0.2%");
  expect_true(mean_dist_err <= dist_tol, label + ": mean_dist_err within tolerance");
  expect_true(within_ratio >= min_within_tol_ratio, label + ": within_tol_ratio >= threshold");
  expect_true(max_weight_err <= weight_tol, label + ": max_weight_err within tolerance");
}

void test_gpu_prefix_sum_exact(const qublox::vk::VulkanContext& ctx) {
  qublox::gpu::VulkanTsdfMapperConfig cfg{};
  cfg.max_blocks = 4096u;
  cfg.hash_capacity = 16384u;
  qublox::gpu::VulkanTsdfMapper mapper(ctx, cfg);

  constexpr uint32_t kCount = 32768u;
  auto in_buf = ctx.create_storage_buffer(kCount * sizeof(uint32_t), true);
  auto out_buf = ctx.create_storage_buffer(kCount * sizeof(uint32_t), true);

  auto* in_ptr = static_cast<uint32_t*>(in_buf.mapped);
  std::vector<uint32_t> expected(kCount, 0u);
  uint32_t running = 0u;
  for (uint32_t i = 0u; i < kCount; ++i) {
    const uint32_t v = ((i * 2654435761u) >> 29u) & 1u;
    in_ptr[i] = v;
    expected[i] = running;
    running += v;
  }

  const uint32_t gpu_total = mapper.gpu_exclusive_prefix_sum(in_buf, out_buf, kCount);
  expect_true(gpu_total == running, "Prefix-sum total matches CPU");

  const auto* out_ptr = static_cast<const uint32_t*>(out_buf.mapped);
  for (uint32_t i = 0u; i < kCount; ++i) {
    if (out_ptr[i] != expected[i]) {
      ctx.destroy_buffer(out_buf);
      ctx.destroy_buffer(in_buf);
      throw std::runtime_error("Prefix-sum mismatch at index " + std::to_string(i));
    }
  }

  ctx.destroy_buffer(out_buf);
  ctx.destroy_buffer(in_buf);
  std::cout << "[PASS] test_gpu_prefix_sum_exact (N=" << kCount << ", sum=" << gpu_total << ")\n";
}

void test_gpu_vs_cpu_synthetic_plane(const qublox::vk::VulkanContext& ctx) {
  qublox::Camera cam{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};
  qublox::DepthImage depth(640, 480, 2.0f);
  qublox::ColorImage color(640, 480, qublox::pack_rgba8(40, 180, 220, 255));
  qublox::MaskImage mask(640, 480, 0u);
  for (int v = 180; v < 300; ++v) {
    for (int u = 260; u < 380; ++u) {
      mask.at(u, v) = 1u;
    }
  }

  constexpr float kVoxelSize = 0.05f;
  qublox::TsdfLayer cpu_tsdf(kVoxelSize);
  qublox::ColorLayer cpu_color(kVoxelSize);
  qublox::cpu_ref::TsdfIntegratorConfig icfg{};
  icfg.max_integration_distance_m = 5.0f;

  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = kVoxelSize;
  gcfg.max_blocks = 4096u;
  gcfg.hash_capacity = 16384u;
  gcfg.integrator = icfg;
  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);

  for (int iter = 0; iter < 3; ++iter) {
    qublox::cpu_ref::integrate_depth_tsdf(depth, cam, qublox::Transform::identity(), icfg, cpu_tsdf,
                                          &mask);
    qublox::cpu_ref::integrate_color(color, depth, cam, qublox::Transform::identity(), icfg,
                                     cpu_tsdf, cpu_color, &mask);

    mapper.integrate_depth(depth, cam, qublox::Transform::identity(), &mask);
    mapper.integrate_color(color, depth, cam, qublox::Transform::identity(), &mask);
  }

  qublox::TsdfLayer gpu_tsdf(kVoxelSize);
  qublox::ColorLayer gpu_color(kVoxelSize);
  mapper.download_tsdf_layer(gpu_tsdf);
  mapper.download_color_layer(gpu_color);

  compare_tsdf_layers(cpu_tsdf, gpu_tsdf, "SyntheticPlane", 1e-4f, 1e-4f);

  // Verify color values match
  size_t color_checked = 0;
  for (const auto& bidx : cpu_color.get_all_block_indices()) {
    const auto* cb = cpu_color.get_block(bidx);
    const auto* gb = gpu_color.get_block(bidx);
    if (gb == nullptr)
      continue;
    for (int i = 0; i < qublox::kVoxelsPerBlock; ++i) {
      if (cb->voxels[static_cast<size_t>(i)].weight <= 0.0f)
        continue;
      if (gb->voxels[static_cast<size_t>(i)].weight <= 0.0f)
        continue;
      uint8_t cr, cg, cb_, ca, gr, gg, gb_, ga;
      qublox::unpack_rgba8(cb->voxels[static_cast<size_t>(i)].rgba_packed, cr, cg, cb_, ca);
      qublox::unpack_rgba8(gb->voxels[static_cast<size_t>(i)].rgba_packed, gr, gg, gb_, ga);
      expect_true(std::abs(int(cr) - int(gr)) <= 1 && std::abs(int(cg) - int(gg)) <= 1 &&
                      std::abs(int(cb_) - int(gb_)) <= 1,
                  "Color channel matches CPU within +-1 LSB");
      ++color_checked;
    }
  }
  expect_true(color_checked > 500, "Checked >500 color voxels");
  std::cout << "[PASS] test_gpu_vs_cpu_synthetic_plane (color_checked=" << color_checked << ")\n";
}

void test_gpu_vs_cpu_3dmatch(const qublox::vk::VulkanContext& ctx) {
  const char* env_dir = std::getenv("QUBLOX_3DMATCH_DIR");
  if (env_dir == nullptr || std::string(env_dir).empty()) {
    std::cout << "[SKIP] test_gpu_vs_cpu_3dmatch (QUBLOX_3DMATCH_DIR not set)\n";
    return;
  }

  qublox::datasets::ThreeDMatchLoader loader(env_dir);
  constexpr float kVoxelSize = 0.05f;
  qublox::TsdfLayer cpu_tsdf(kVoxelSize);
  qublox::cpu_ref::TsdfIntegratorConfig icfg{};
  icfg.max_integration_distance_m = 5.0f;

  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = kVoxelSize;
  gcfg.max_blocks = 8192u;
  gcfg.hash_capacity = 32768u;
  gcfg.integrator = icfg;
  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);

  for (size_t i = 0; i < loader.num_frames(); ++i) {
    const auto frame = loader.load_frame(i);
    qublox::cpu_ref::integrate_depth_tsdf(frame.depth, frame.camera, frame.T_L_C, icfg, cpu_tsdf);
    mapper.integrate_depth(frame.depth, frame.camera, frame.T_L_C);
  }

  qublox::TsdfLayer gpu_tsdf(kVoxelSize);
  mapper.download_tsdf_layer(gpu_tsdf);
  // Real depth images have discrete pixel-edge discontinuities where FMA rounding can flip u/v by
  // 1px on <0.01% of voxels; enforce >=99.95% within 1e-4m and mean_dist_err <= 1e-4m.
  compare_tsdf_layers(cpu_tsdf, gpu_tsdf, "3DMatch_5frames", 1e-4f, 1e-4f, 0.9995);
  std::cout << "[PASS] test_gpu_vs_cpu_3dmatch\n";
}

void test_1000_frame_stress_and_decay(const qublox::vk::VulkanContext& ctx) {
  qublox::Camera cam{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};
  qublox::DepthImage depth(640, 480, 2.5f);

  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = 0.05f;
  gcfg.max_blocks = 4096u;
  gcfg.hash_capacity = 16384u;
  gcfg.integrator.max_integration_distance_m = 4.0f;
  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);

  constexpr int kTotalFrames = 1000;
  double total_gpu_ms = 0.0;
  uint32_t total_evicted = 0u;
  uint32_t max_active = 0u;

  for (int f = 0; f < kTotalFrames; ++f) {
    // Move camera along a circular path (radius 3m) to stress allocation + sliding-window decay.
    const float angle = static_cast<float>(f) * 0.05f;
    qublox::Transform tf = qublox::Transform::identity();
    tf.t = {3.0f * std::cos(angle), 3.0f * std::sin(angle), 0.5f};

    const auto st = mapper.integrate_depth(depth, cam, tf);
    expect_true(st.overflow_count == 0u, "Zero pool overflow during 1000-frame run");
    total_gpu_ms += (st.raycast_ms + st.compact_ms + st.tsdf_ms);

    if ((f + 1) % 20 == 0) {
      total_evicted += mapper.decay_blocks(tf.t, 4.5f, 30u);
    }
    if ((f + 1) % 100 == 0) {
      max_active = std::max(max_active, mapper.active_block_count());
    }
  }

  const double avg_ms = total_gpu_ms / static_cast<double>(kTotalFrames);
  std::cout << std::fixed << std::setprecision(3);
  std::cout << "[PASS] test_1000_frame_stress_and_decay (frames=" << kTotalFrames
            << ", avg_ms=" << avg_ms << ", fps=" << (1000.0 / avg_ms)
            << ", evicted=" << total_evicted
            << ", final_active_blocks=" << mapper.active_block_count()
            << ", max_sampled_active=" << max_active << ")\n";
  expect_true(total_evicted > 0u, "Sliding-window decay evicted old blocks");
}

void test_independent_pose_color_integration(const qublox::vk::VulkanContext& ctx) {
  qublox::Camera cam{200.0f, 200.0f, 80.0f, 60.0f, 160, 120};
  qublox::DepthImage depth(160, 120, 2.0f);
  qublox::ColorImage color(160, 120, qublox::pack_rgba8(40, 180, 90, 255));

  qublox::gpu::VulkanTsdfMapperConfig gcfg{};
  gcfg.voxel_size_m = 0.05f;
  gcfg.integrator.max_integration_distance_m = 4.0f;
  qublox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);

  const auto T0 = qublox::Transform::identity();
  mapper.integrate_depth(depth, cam, T0);

  // Move depth integration far away (x = +10m) so last_depth_pose_'s visible blocks no longer
  // overlap T0.
  qublox::Transform T_far = T0;
  T_far.t = {10.0f, 0.0f, 0.0f};
  mapper.integrate_depth(depth, cam, T_far);

  // Now integrate color back at T0 != last_depth_pose_: must recompute visible blocks at T0.
  const double color_ms = mapper.integrate_color(color, depth, cam, T0);
  expect_true(color_ms >= 0.0, "Independent-pose integrate_color succeeded");

  qublox::ColorLayer clayer(gcfg.voxel_size_m);
  mapper.download_color_layer(clayer);
  size_t colored_voxels_at_origin = 0;
  for (const auto& bidx : clayer.get_all_block_indices()) {
    // Only count blocks near x == 0 (T0), not x == 10m (T_far).
    if (std::abs(bidx.x) > 5)
      continue;
    const auto* blk = clayer.get_block(bidx);
    if (!blk)
      continue;
    for (const auto& v : blk->voxels) {
      if (v.weight > 0.0f) {
        const auto g = static_cast<uint8_t>((v.rgba_packed >> 8u) & 0xFFu);
        expect_true(g >= 170u && g <= 190u, "Color voxel green channel matches input ~180");
        ++colored_voxels_at_origin;
      }
    }
  }
  expect_true(colored_voxels_at_origin > 100u,
              "Independent-pose integrate_color populated >100 color voxels at T0 (x~0)");
  std::cout << "[PASS] test_independent_pose_color_integration (ms=" << color_ms
            << ", colored_voxels_at_origin=" << colored_voxels_at_origin << ")\n";
}

}  // namespace

int main() {
  try {
    qublox::vk::ContextOptions opts{};
    opts.enable_validation = true;
    qublox::vk::VulkanContext ctx(opts);

    std::cout << "[test_vk_tsdf] Active device: " << ctx.device_info().device_name << " ("
              << qublox::vk::device_type_to_string(ctx.device_info().device_type) << ")"
              << ", validation=" << (ctx.validation_enabled() ? "ON" : "OFF") << "\n";

    test_gpu_prefix_sum_exact(ctx);
    test_gpu_vs_cpu_synthetic_plane(ctx);
    test_gpu_vs_cpu_3dmatch(ctx);
    test_1000_frame_stress_and_decay(ctx);
    test_independent_pose_color_integration(ctx);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
