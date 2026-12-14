// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/cpu_ref/cpu_integrators.hpp"
#include "vkblox/datasets/rgbd_loader.hpp"
#include "vkblox/io/ply_writer.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

int main(int argc, char** argv) {
  try {
    std::string mode;
    std::string dataset_dir;
    std::string out_ply;
    size_t max_frames = 30;
    float voxel_size = 0.05f;
    float slice_min_z = 0.1f;
    float slice_max_z = 1.5f;

    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--3dmatch" && i + 1 < argc) {
        mode = "3dmatch";
        dataset_dir = argv[++i];
      } else if (arg == "--tum" && i + 1 < argc) {
        mode = "tum";
        dataset_dir = argv[++i];
      } else if (arg == "--max-frames" && i + 1 < argc) {
        max_frames = static_cast<size_t>(std::stoul(argv[++i]));
      } else if (arg == "--voxel-size" && i + 1 < argc) {
        voxel_size = std::stof(argv[++i]);
      } else if (arg == "--out-ply" && i + 1 < argc) {
        out_ply = argv[++i];
      } else if (arg == "--slice-min-z" && i + 1 < argc) {
        slice_min_z = std::stof(argv[++i]);
      } else if (arg == "--slice-max-z" && i + 1 < argc) {
        slice_max_z = std::stof(argv[++i]);
      }
    }

    if (mode.empty() || dataset_dir.empty()) {
      std::cerr << "Usage: vkblox_cpu_oracle (--3dmatch <dir> | --tum <dir>) "
                << "[--max-frames N] [--voxel-size 0.05] [--out-ply path.ply]\n";
      return 1;
    }

    vkblox::TsdfLayer tsdf(voxel_size);
    vkblox::ColorLayer colors(voxel_size);
    vkblox::cpu_ref::TsdfIntegratorConfig tsdf_cfg{};
    tsdf_cfg.truncation_distance_vox = 4.0f;
    tsdf_cfg.max_integration_distance_m = 5.0f;

    const auto t_start = std::chrono::steady_clock::now();
    size_t integrated_frames = 0;
    size_t total_tsdf_updates = 0;

    if (mode == "3dmatch") {
      vkblox::datasets::ThreeDMatchLoader loader(dataset_dir);
      const size_t n = std::min(max_frames, loader.num_frames());
      for (size_t i = 0; i < n; ++i) {
        auto frame = loader.load_frame(i);
        total_tsdf_updates += vkblox::cpu_ref::integrate_depth_tsdf(frame.depth, frame.camera,
                                                                    frame.T_L_C, tsdf_cfg, tsdf);
        if (!frame.color.empty()) {
          vkblox::cpu_ref::integrate_color(frame.color, frame.depth, frame.camera, frame.T_L_C,
                                           tsdf_cfg, tsdf, colors);
        }
        ++integrated_frames;
      }
    } else if (mode == "tum") {
      vkblox::datasets::TumRgbdLoader loader(dataset_dir);
      const size_t n = std::min(max_frames, loader.num_frames());
      for (size_t i = 0; i < n; ++i) {
        auto frame = loader.load_frame(i);
        total_tsdf_updates += vkblox::cpu_ref::integrate_depth_tsdf(frame.depth, frame.camera,
                                                                    frame.T_L_C, tsdf_cfg, tsdf);
        if (!frame.color.empty()) {
          vkblox::cpu_ref::integrate_color(frame.color, frame.depth, frame.camera, frame.T_L_C,
                                           tsdf_cfg, tsdf, colors);
        }
        ++integrated_frames;
      }
    }

    const auto t_tsdf = std::chrono::steady_clock::now();

    vkblox::EsdfLayer esdf(voxel_size);
    vkblox::cpu_ref::EsdfIntegratorConfig esdf_cfg{};
    esdf_cfg.slice_min_z_m = slice_min_z;
    esdf_cfg.slice_max_z_m = slice_max_z;
    vkblox::cpu_ref::compute_esdf_3d(tsdf, esdf_cfg, esdf);
    const auto slice = vkblox::cpu_ref::extract_esdf_slice_2d(esdf, esdf_cfg);

    const auto t_esdf = std::chrono::steady_clock::now();

    size_t observed_tsdf_voxels = 0;
    double tsdf_dist_sum = 0.0;
    for (const auto& bidx : tsdf.get_all_block_indices()) {
      const auto* b = tsdf.get_block(bidx);
      for (const auto& v : b->voxels) {
        if (v.weight > 0.0f) {
          ++observed_tsdf_voxels;
          tsdf_dist_sum += static_cast<double>(v.distance);
        }
      }
    }

    size_t slice_observed = 0;
    float slice_min_d = std::numeric_limits<float>::infinity();
    float slice_max_d = -std::numeric_limits<float>::infinity();
    for (float d : slice.distances) {
      if (d > vkblox::kEsdfUnknownDistance * 0.5f) {
        ++slice_observed;
        slice_min_d = std::min(slice_min_d, d);
        slice_max_d = std::max(slice_max_d, d);
      }
    }

    size_t ply_verts = 0;
    if (!out_ply.empty()) {
      ply_verts = vkblox::io::write_tsdf_surface_ply(tsdf, &colors, out_ply);
    }

    const double tsdf_ms = std::chrono::duration<double, std::milli>(t_tsdf - t_start).count();
    const double esdf_ms = std::chrono::duration<double, std::milli>(t_esdf - t_tsdf).count();

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "=== VKBLOX CPU ORACLE GOLDEN SUMMARY ===\n";
    std::cout << "Dataset             : " << mode << " (" << dataset_dir << ")\n";
    std::cout << "Frames Integrated   : " << integrated_frames << "\n";
    std::cout << "Voxel Size (m)      : " << voxel_size << "\n";
    std::cout << "TSDF Blocks         : " << tsdf.num_blocks() << "\n";
    std::cout << "Color Blocks        : " << colors.num_blocks() << "\n";
    std::cout << "TSDF Observed Vox   : " << observed_tsdf_voxels << "\n";
    std::cout << "TSDF Updates Total  : " << total_tsdf_updates << "\n";
    std::cout << "TSDF Dist Mean (m)  : "
              << (observed_tsdf_voxels > 0 ? tsdf_dist_sum / observed_tsdf_voxels : 0.0) << "\n";
    std::cout << "ESDF 2D Slice Dim   : " << slice.width << " x " << slice.height << "\n";
    std::cout << "ESDF 2D Observed    : " << slice_observed << "\n";
    if (slice_observed > 0) {
      std::cout << "ESDF 2D Min/Max (m) : " << slice_min_d << " / " << slice_max_d << "\n";
    }
    if (!out_ply.empty()) {
      std::cout << "PLY Surface Verts   : " << ply_verts << " (" << out_ply << ")\n";
    }
    std::cout << "Timing (ms)         : TSDF=" << tsdf_ms << ", ESDF=" << esdf_ms << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
