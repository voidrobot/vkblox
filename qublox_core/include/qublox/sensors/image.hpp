// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <cstdint>
#include <vector>

namespace qublox {

struct DepthImage {
  int width = 0;
  int height = 0;
  std::vector<float> data;  // Depth in meters; <= 0.0f indicates invalid.

  DepthImage() = default;
  DepthImage(int w, int h, float init_val = 0.0f)
      : width(w), height(h), data(static_cast<size_t>(w) * static_cast<size_t>(h), init_val) {}

  float at(int u, int v) const {
    return data[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
  }
  float& at(int u, int v) {
    return data[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
  }
  bool empty() const { return data.empty(); }
};

struct ColorImage {
  int width = 0;
  int height = 0;
  // Packed RGBA8 (uint32_t) to match Adreno A623 32-bit SSBO alignment (VK_KHR_8bit_storage=NO).
  std::vector<uint32_t> data;

  ColorImage() = default;
  ColorImage(int w, int h, uint32_t init_rgba = 0xFF000000u)
      : width(w), height(h), data(static_cast<size_t>(w) * static_cast<size_t>(h), init_rgba) {}

  uint32_t at(int u, int v) const {
    return data[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
  }
  uint32_t& at(int u, int v) {
    return data[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
  }
  bool empty() const { return data.empty(); }
};

struct MaskImage {
  int width = 0;
  int height = 0;
  // 0 = static/background, >0 = dynamic object mask.
  std::vector<uint8_t> data;

  MaskImage() = default;
  MaskImage(int w, int h, uint8_t init_val = 0u)
      : width(w), height(h), data(static_cast<size_t>(w) * static_cast<size_t>(h), init_val) {}

  uint8_t at(int u, int v) const {
    return data[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
  }
  uint8_t& at(int u, int v) {
    return data[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
  }
  bool empty() const { return data.empty(); }
};

}  // namespace qublox
