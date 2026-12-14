// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/gpu/vk_dynamic_mapper.hpp"
#include "vkblox/gpu/vk_esdf_mesh.hpp"
#include "vkblox/gpu/vk_tsdf_mapper.hpp"
#include "vkblox/vulkan/vk_context.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

// Ray-box intersection depth inside a 6m x 6m x 3m indoor room [-3,3] x [-3,3] x [0,3]
// to generate realistic 640x480 depth maps that allocate ~1000-2000 active blocks.
void render_room_frame(const vkblox::Camera& cam, const vkblox::Transform& T_L_C, float dyn_angle,
                       vkblox::DepthImage& depth, vkblox::ColorImage& color,
                       vkblox::MaskImage& mask) {
  const vkblox::Vec3f orig = T_L_C.t;
  const vkblox::Vec3f dyn_center{1.4f * std::cos(dyn_angle), 1.4f * std::sin(dyn_angle), 1.1f};
  constexpr float kDynRadiusSq = 0.35f * 0.35f;

  for (int v = 0; v < cam.height; ++v) {
    const float dy_c = (static_cast<float>(v) + 0.5f - cam.cy) / cam.fy;
    for (int u = 0; u < cam.width; ++u) {
      const float dx_c = (static_cast<float>(u) + 0.5f - cam.cx) / cam.fx;
      const vkblox::Vec3f dir_l = T_L_C.R * vkblox::Vec3f{dx_c, dy_c, 1.0f};

      float t_min = 5.0f;
      auto check_plane = [&](float o, float d, float plane) {
        if (std::abs(d) > 1e-6f) {
          const float t = (plane - o) / d;
          if (t > 0.2f && t < t_min)
            t_min = t;
        }
      };
      check_plane(orig.x, dir_l.x, -3.0f);
      check_plane(orig.x, dir_l.x, 3.0f);
      check_plane(orig.y, dir_l.y, -3.0f);
      check_plane(orig.y, dir_l.y, 3.0f);
      check_plane(orig.z, dir_l.z, 0.0f);
      check_plane(orig.z, dir_l.z, 3.0f);

      uint8_t is_dyn = 0u;
      // Sphere ray intersection for moving dynamic obstacle
      const vkblox::Vec3f oc = orig - dyn_center;
      const float a = dir_l.squared_norm();
      const float b = 2.0f * (oc.x * dir_l.x + oc.y * dir_l.y + oc.z * dir_l.z);
      const float c = oc.squared_norm() - kDynRadiusSq;
      const float disc = b * b - 4.0f * a * c;
      if (disc >= 0.0f) {
        const float t_s = (-b - std::sqrt(disc)) / (2.0f * a);
        if (t_s > 0.2f && t_s < t_min) {
          t_min = t_s;
          is_dyn = 1u;
        }
      }

      depth.at(u, v) = t_min;
      mask.at(u, v) = is_dyn;
      color.at(u, v) =
          is_dyn ? vkblox::pack_rgba8(220, 60, 60, 255) : vkblox::pack_rgba8(140, 170, 200, 255);
    }
  }
}

double median(std::vector<double> v) {
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double mean(const std::vector<double>& v) {
  if (v.empty())
    return 0.0;
  return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int soak_seconds = 0;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--soak-sec" && i + 1 < argc) {
        soak_seconds = std::stoi(argv[++i]);
      }
    }

    vkblox::vk::ContextOptions opts{};
    opts.enable_validation = false;
    vkblox::vk::VulkanContext ctx(opts);

    std::cout << "=== VKBLOX END-TO-END REALTIME PROFILE BENCHMARK ===\n";
    std::cout << "Device: " << ctx.device_info().device_name << " ("
              << vkblox::vk::device_type_to_string(ctx.device_info().device_type) << ")\n";

    vkblox::Camera cam{525.0f, 525.0f, 320.0f, 240.0f, 640, 480};
    constexpr float kVoxelSize = 0.05f;

    vkblox::gpu::VulkanTsdfMapperConfig gcfg{};
    gcfg.voxel_size_m = kVoxelSize;
    gcfg.max_blocks = 8192u;
    gcfg.hash_capacity = 32768u;
    gcfg.integrator.max_integration_distance_m = 5.0f;

    vkblox::gpu::VulkanTsdfMapper mapper(ctx, gcfg);
    vkblox::gpu::VulkanEsdfIntegrator esdf_int(ctx, 8192u);
    vkblox::gpu::VulkanMeshExtractor mesh_ext(ctx, 8192u, 524288u);
    vkblox::gpu::VulkanDynamicLayer dyn_layer(ctx, 8192u);

    vkblox::cpu_ref::EsdfIntegratorConfig ecfg{};
    ecfg.max_esdf_distance_m = 2.0f;
    ecfg.slice_min_z_m = 0.1f;
    ecfg.slice_max_z_m = 1.5f;

    // Pre-generate 36 keyframes (every 10 degrees around the room) to exclude CPU raytracing from
    // timing.
    constexpr int kKeyframes = 36;
    std::vector<vkblox::DepthImage> depths(kKeyframes, vkblox::DepthImage(640, 480));
    std::vector<vkblox::ColorImage> colors(kKeyframes, vkblox::ColorImage(640, 480));
    std::vector<vkblox::MaskImage> masks(kKeyframes, vkblox::MaskImage(640, 480));
    std::vector<vkblox::Transform> poses(kKeyframes);

    for (int i = 0; i < kKeyframes; ++i) {
      const float yaw = static_cast<float>(i) * (6.2831853f / static_cast<float>(kKeyframes));
      vkblox::Transform tf{};
      // Camera looks along +Z in camera frame; rotate camera around world Z axis (yaw).
      // Forward (cam +Z) = (cos yaw, sin yaw, 0), Right (cam +X) = (sin yaw, -cos yaw, 0), Down
      // (cam +Y) = (0,0,-1)
      tf.R.m[0][0] = std::sin(yaw);
      tf.R.m[0][1] = 0.0f;
      tf.R.m[0][2] = std::cos(yaw);
      tf.R.m[1][0] = -std::cos(yaw);
      tf.R.m[1][1] = 0.0f;
      tf.R.m[1][2] = std::sin(yaw);
      tf.R.m[2][0] = 0.0f;
      tf.R.m[2][1] = -1.0f;
      tf.R.m[2][2] = 0.0f;
      tf.t = {0.3f * std::cos(yaw), 0.3f * std::sin(yaw), 1.2f};
      poses[i] = tf;
      render_room_frame(cam, tf, yaw * 1.5f, depths[i], colors[i], masks[i]);
    }

    // Warmup 1 full rotation (36 frames) so all ~1,200+ room blocks are allocated.
    for (int i = 0; i < kKeyframes; ++i) {
      mapper.integrate_depth(depths[i], cam, poses[i], &masks[i]);
      mapper.integrate_color(colors[i], depths[i], cam, poses[i], &masks[i]);
      dyn_layer.integrate_dynamic_occupancy(mapper, true);
    }

    // Clear warmup dirty flags so measurement reflects steady-state incremental dirty blocks.
    (void)mapper.consume_mesh_dirty_slots();
    const uint32_t steady_blocks = mapper.active_block_count();
    std::cout << "Steady-state active blocks: " << steady_blocks << " (6m x 6m x 3m room @ 5cm)\n";

    // Measure 90 frames (3 seconds @ 30Hz target) with decoupled update rates:
    // - TSDF + Color + Dynamic Occ/Decay: every frame (30 Hz)
    // - Combined 3D ESDF + 2D Slice: every 3 frames (10 Hz)
    // - Marching Cubes Mesh: every 10 frames (3 Hz)
    constexpr int kMeasureFrames = 90;
    std::vector<double> tsdf_wall_ms, tsdf_gpu_ms;
    std::vector<double> color_wall_ms, color_gpu_ms;
    std::vector<double> dyn_wall_ms;
    std::vector<double> esdf_wall_ms, esdf_gpu_ms;
    std::vector<double> mesh_wall_ms, mesh_gpu_ms;
    uint32_t last_mesh_tris = 0;
    uint32_t last_esdf_iters = 0;
    vkblox::io::TriangleMesh mesh{};

    const auto t_total0 = std::chrono::steady_clock::now();
    for (int f = 0; f < kMeasureFrames; ++f) {
      const int idx = f % kKeyframes;

      const auto t0 = std::chrono::steady_clock::now();
      const auto st = mapper.integrate_depth(depths[idx], cam, poses[idx], &masks[idx]);
      const auto t1 = std::chrono::steady_clock::now();
      tsdf_wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
      tsdf_gpu_ms.push_back(st.raycast_ms + st.compact_ms + st.tsdf_ms);

      const auto t2 = std::chrono::steady_clock::now();
      const double c_gpu =
          mapper.integrate_color(colors[idx], depths[idx], cam, poses[idx], &masks[idx]);
      const auto t3 = std::chrono::steady_clock::now();
      color_wall_ms.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
      color_gpu_ms.push_back(c_gpu);

      const auto t4 = std::chrono::steady_clock::now();
      dyn_layer.integrate_dynamic_occupancy(mapper, true);
      dyn_layer.decay_dynamic_occupancy(mapper);
      const auto t5 = std::chrono::steady_clock::now();
      dyn_wall_ms.push_back(std::chrono::duration<double, std::milli>(t5 - t4).count());

      if ((f + 1) % 3 == 0) {
        const auto te0 = std::chrono::steady_clock::now();
        double e_gpu = 0.0;
        auto slice = dyn_layer.compute_fast_slice_2d(mapper, ecfg, true, &e_gpu);
        (void)slice;
        const auto te1 = std::chrono::steady_clock::now();
        esdf_wall_ms.push_back(std::chrono::duration<double, std::milli>(te1 - te0).count());
        esdf_gpu_ms.push_back(e_gpu);
        last_esdf_iters = 2;  // 2-pass exact 2D EDT
      }

      if ((f + 1) % 10 == 0) {
        const auto tm0 = std::chrono::steady_clock::now();
        const auto dirty = mapper.consume_mesh_dirty_slots();
        std::vector<vkblox::gpu::MeshBlockData> dirty_blocks;
        const auto mst = mesh_ext.extract_blocks_incremental(mapper, dirty, dirty_blocks);
        const auto tm1 = std::chrono::steady_clock::now();
        mesh_wall_ms.push_back(std::chrono::duration<double, std::milli>(tm1 - tm0).count());
        mesh_gpu_ms.push_back(mst.total_gpu_ms);
        last_mesh_tris = mst.total_triangles;
      }
    }
    const auto t_total1 = std::chrono::steady_clock::now();
    const double total_wall_ms =
        std::chrono::duration<double, std::milli>(t_total1 - t_total0).count();
    const double avg_e2e_ms = total_wall_ms / static_cast<double>(kMeasureFrames);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "\n--- Per-Stage Latency (median / mean ms) ---\n";
    std::cout << "  TSDF Depth (every frame)  : Wall=" << median(tsdf_wall_ms) << " / "
              << mean(tsdf_wall_ms) << " ms | GPU=" << median(tsdf_gpu_ms) << " ms\n";
    std::cout << "  Color      (every frame)  : Wall=" << median(color_wall_ms) << " / "
              << mean(color_wall_ms) << " ms | GPU=" << median(color_gpu_ms) << " ms\n";
    std::cout << "  Dyn Occ+Decay (every fr)  : Wall=" << median(dyn_wall_ms) << " / "
              << mean(dyn_wall_ms) << " ms\n";
    std::cout << "  ESDF 3D+2D (every 3 fr)   : Wall=" << median(esdf_wall_ms) << " / "
              << mean(esdf_wall_ms) << " ms | GPU=" << median(esdf_gpu_ms)
              << " ms (iters=" << last_esdf_iters << ")\n";
    std::cout << "  Mesh MC    (every 10 fr)  : Wall=" << median(mesh_wall_ms) << " / "
              << mean(mesh_wall_ms) << " ms | GPU=" << median(mesh_gpu_ms)
              << " ms (tris=" << last_mesh_tris << ")\n";
    std::cout << "\n--- Combined Pipeline Throughput (Decoupled Rates) ---\n";
    std::cout << "  Total 90 frames wall-clock: " << total_wall_ms << " ms\n";
    std::cout << "  Effective frame time      : " << avg_e2e_ms << " ms (" << (1000.0 / avg_e2e_ms)
              << " FPS)\n";

    if (soak_seconds > 0) {
      auto read_vm_rss_mib = []() -> double {
        std::ifstream f("/proc/self/status");
        std::string line;
        while (std::getline(f, line)) {
          if (line.starts_with("VmRSS:")) {
            size_t kb = 0;
            std::sscanf(line.c_str(), "VmRSS: %zu kB", &kb);
            return static_cast<double>(kb) / 1024.0;
          }
        }
        return 0.0;
      };

      std::cout << "\n=== CONTINUOUS SOAK TEST (" << soak_seconds << " s) ===\n";
      const auto t_soak_start = std::chrono::steady_clock::now();
      auto t_win = t_soak_start;
      uint64_t total_frames = 0;
      uint64_t win_frames = 0;
      uint32_t total_evicted = 0;
      double min_rss = 1e9, max_rss = 0.0;

      while (true) {
        const auto now = std::chrono::steady_clock::now();
        const double elapsed_s = std::chrono::duration<double>(now - t_soak_start).count();
        if (elapsed_s >= static_cast<double>(soak_seconds)) {
          break;
        }
        const int idx = static_cast<int>(total_frames % kKeyframes);
        mapper.integrate_depth(depths[idx], cam, poses[idx], &masks[idx]);
        mapper.integrate_color(colors[idx], depths[idx], cam, poses[idx], &masks[idx]);
        dyn_layer.integrate_dynamic_occupancy(mapper, true);
        dyn_layer.decay_dynamic_occupancy(mapper);
        if ((total_frames + 1) % 3 == 0) {
          (void)dyn_layer.compute_fast_slice_2d(mapper, ecfg, true);
        }
        if ((total_frames + 1) % 10 == 0) {
          mesh_ext.extract_mesh(mapper, mesh);
        }
        if ((total_frames + 1) % 30 == 0) {
          total_evicted += mapper.decay_blocks(poses[idx].t, 5.5f, 60u);
        }
        ++total_frames;
        ++win_frames;

        const double win_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_win).count();
        if (win_s >= 10.0) {
          const double rss = read_vm_rss_mib();
          min_rss = std::min(min_rss, rss);
          max_rss = std::max(max_rss, rss);
          std::cout << "  t=" << std::setw(5) << elapsed_s
                    << "s | win_fps=" << (static_cast<double>(win_frames) / win_s)
                    << " | active_blocks=" << mapper.active_block_count() << " | VmRSS=" << rss
                    << " MiB | evicted=" << total_evicted << "\n";
          win_frames = 0;
          t_win = std::chrono::steady_clock::now();
        }
      }
      const double final_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t_soak_start).count();
      const double final_rss = read_vm_rss_mib();
      max_rss = std::max(max_rss, final_rss);
      std::cout << "  SOAK SUMMARY: frames=" << total_frames
                << ", avg_fps=" << (static_cast<double>(total_frames) / final_s)
                << ", VmRSS_min/max=" << min_rss << "/" << max_rss << " MiB"
                << ", total_evicted=" << total_evicted << "\n";
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
