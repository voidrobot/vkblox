// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include "vkblox/core/types.hpp"
#include "vkblox/sensors/camera.hpp"
#include "vkblox/sensors/image.hpp"

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace vkblox::datasets {

struct RgbdFrame {
  double timestamp_s = 0.0;
  DepthImage depth;
  ColorImage color;
  Camera camera;
  Transform T_L_C;
};

// Loads a 16-bit grayscale PNG depth image into meters (raw_u16 / depth_scale).
DepthImage load_depth_png_16bit(const std::filesystem::path& path, float depth_scale = 1000.0f,
                                uint16_t invalid_max_value = 65535u);

// Loads an 8-bit RGB or RGBA PNG into packed RGBA8 ColorImage.
ColorImage load_color_png_rgba8(const std::filesystem::path& path);

class ThreeDMatchLoader {
 public:
  explicit ThreeDMatchLoader(const std::filesystem::path& dataset_root,
                             const std::string& sequence = "seq-01");

  size_t num_frames() const { return frame_prefixes_.size(); }
  RgbdFrame load_frame(size_t index) const;

 private:
  std::filesystem::path seq_dir_;
  Camera camera_;
  std::vector<std::string> frame_prefixes_;
};

class TumRgbdLoader {
 public:
  explicit TumRgbdLoader(const std::filesystem::path& dataset_root, double max_time_diff_s = 0.02);

  size_t num_frames() const { return entries_.size(); }
  RgbdFrame load_frame(size_t index) const;

 private:
  struct MatchedEntry {
    double timestamp_s = 0.0;
    std::filesystem::path depth_path;
    std::filesystem::path rgb_path;
    Transform T_L_C;
  };

  Camera camera_;
  std::vector<MatchedEntry> entries_;
};

}  // namespace vkblox::datasets
