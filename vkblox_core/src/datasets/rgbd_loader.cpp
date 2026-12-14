// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "vkblox/datasets/rgbd_loader.hpp"

#include <png.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace vkblox::datasets {

namespace {

struct FileGuard {
  FILE* fp = nullptr;
  explicit FileGuard(FILE* f) : fp(f) {}
  ~FileGuard() {
    if (fp != nullptr) {
      std::fclose(fp);
    }
  }
  FileGuard(const FileGuard&) = delete;
  FileGuard& operator=(const FileGuard&) = delete;
};

struct PngReadGuard {
  png_structp png = nullptr;
  png_infop info = nullptr;
  ~PngReadGuard() {
    if (png != nullptr) {
      png_destroy_read_struct(&png, info != nullptr ? &info : nullptr, nullptr);
    }
  }
};

struct TimestampedPath {
  double ts = 0.0;
  std::string rel_path;
};

struct TimestampedPose {
  double ts = 0.0;
  Transform tf;
};

std::vector<TimestampedPath> parse_tum_index_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open TUM index file: " + path.string());
  }
  std::vector<TimestampedPath> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream iss(line);
    TimestampedPath entry{};
    if (iss >> entry.ts >> entry.rel_path) {
      out.push_back(std::move(entry));
    }
  }
  return out;
}

std::vector<TimestampedPose> parse_tum_groundtruth(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open TUM groundtruth file: " + path.string());
  }
  std::vector<TimestampedPose> out;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::istringstream iss(line);
    double ts = 0.0;
    Vec3f t{};
    Quatf q{};
    if (iss >> ts >> t.x >> t.y >> t.z >> q.x >> q.y >> q.z >> q.w) {
      out.push_back(TimestampedPose{ts, Transform::from_translation_quaternion(t, q)});
    }
  }
  return out;
}

Transform load_matrix4x4_txt(const std::filesystem::path& path) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open pose file: " + path.string());
  }
  float m[16] = {};
  for (float& val : m) {
    if (!(in >> val)) {
      throw std::runtime_error("Invalid 4x4 matrix in file: " + path.string());
    }
  }
  Transform tf{};
  tf.R.m[0][0] = m[0];
  tf.R.m[0][1] = m[1];
  tf.R.m[0][2] = m[2];
  tf.t.x = m[3];
  tf.R.m[1][0] = m[4];
  tf.R.m[1][1] = m[5];
  tf.R.m[1][2] = m[6];
  tf.t.y = m[7];
  tf.R.m[2][0] = m[8];
  tf.R.m[2][1] = m[9];
  tf.R.m[2][2] = m[10];
  tf.t.z = m[11];
  return tf;
}

Camera load_intrinsics_3x3_txt(const std::filesystem::path& path, int width, int height) {
  std::ifstream in(path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open camera intrinsics file: " + path.string());
  }
  float k[9] = {};
  for (float& val : k) {
    if (!(in >> val)) {
      throw std::runtime_error("Invalid 3x3 intrinsics in file: " + path.string());
    }
  }
  Camera cam{};
  cam.fx = k[0];
  cam.cx = k[2];
  cam.fy = k[4];
  cam.cy = k[5];
  cam.width = width;
  cam.height = height;
  return cam;
}

bool png_read_header_safe(png_structp png, png_infop info, FILE* fp) {
  if (setjmp(png_jmpbuf(png))) {
    return false;
  }
  png_init_io(png, fp);
  png_read_info(png, info);
  return true;
}

bool png_read_update_info_safe(png_structp png, png_infop info) {
  if (setjmp(png_jmpbuf(png))) {
    return false;
  }
  png_read_update_info(png, info);
  return true;
}

bool png_read_image_safe(png_structp png, png_bytep* row_ptrs) {
  if (setjmp(png_jmpbuf(png))) {
    return false;
  }
  png_read_image(png, row_ptrs);
  return true;
}

}  // namespace

DepthImage load_depth_png_16bit(const std::filesystem::path& path, float depth_scale,
                                uint16_t invalid_max_value) {
  FileGuard fg(std::fopen(path.c_str(), "rb"));
  if (fg.fp == nullptr) {
    throw std::runtime_error("Failed to open depth PNG: " + path.string());
  }

  PngReadGuard pg{};
  pg.png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (pg.png == nullptr) {
    throw std::runtime_error("png_create_read_struct failed for: " + path.string());
  }
  pg.info = png_create_info_struct(pg.png);
  if (pg.info == nullptr) {
    throw std::runtime_error("png_create_info_struct failed for: " + path.string());
  }
  if (!png_read_header_safe(pg.png, pg.info, fg.fp)) {
    throw std::runtime_error("libpng read error on depth PNG header: " + path.string());
  }

  const uint32_t width = png_get_image_width(pg.png, pg.info);
  const uint32_t height = png_get_image_height(pg.png, pg.info);
  const png_byte bit_depth = png_get_bit_depth(pg.png, pg.info);
  const png_byte color_type = png_get_color_type(pg.png, pg.info);

  if (bit_depth != 16 || color_type != PNG_COLOR_TYPE_GRAY) {
    throw std::runtime_error("Expected 16-bit grayscale PNG for depth: " + path.string());
  }

  // PNG stores 16-bit samples in big-endian; swap to host little-endian.
  png_set_swap(pg.png);
  if (!png_read_update_info_safe(pg.png, pg.info)) {
    throw std::runtime_error("libpng update_info error on depth PNG: " + path.string());
  }

  std::vector<uint16_t> raw(static_cast<size_t>(width) * static_cast<size_t>(height));
  std::vector<png_bytep> row_ptrs(height);
  for (uint32_t y = 0; y < height; ++y) {
    row_ptrs[y] = reinterpret_cast<png_bytep>(&raw[static_cast<size_t>(y) * width]);
  }
  if (!png_read_image_safe(pg.png, row_ptrs.data())) {
    throw std::runtime_error("libpng read error on depth PNG body: " + path.string());
  }

  DepthImage img(static_cast<int>(width), static_cast<int>(height), 0.0f);
  const float inv_scale = 1.0f / depth_scale;
  for (size_t i = 0; i < raw.size(); ++i) {
    const uint16_t v = raw[i];
    img.data[i] = (v == 0u || v >= invalid_max_value) ? 0.0f : (static_cast<float>(v) * inv_scale);
  }
  return img;
}

ColorImage load_color_png_rgba8(const std::filesystem::path& path) {
  FileGuard fg(std::fopen(path.c_str(), "rb"));
  if (fg.fp == nullptr) {
    throw std::runtime_error("Failed to open color PNG: " + path.string());
  }

  PngReadGuard pg{};
  pg.png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (pg.png == nullptr) {
    throw std::runtime_error("png_create_read_struct failed for: " + path.string());
  }
  pg.info = png_create_info_struct(pg.png);
  if (pg.info == nullptr) {
    throw std::runtime_error("png_create_info_struct failed for: " + path.string());
  }
  if (!png_read_header_safe(pg.png, pg.info, fg.fp)) {
    throw std::runtime_error("libpng read error on color PNG header: " + path.string());
  }

  const uint32_t width = png_get_image_width(pg.png, pg.info);
  const uint32_t height = png_get_image_height(pg.png, pg.info);
  const png_byte bit_depth = png_get_bit_depth(pg.png, pg.info);
  const png_byte color_type = png_get_color_type(pg.png, pg.info);

  if (bit_depth == 16)
    png_set_strip_16(pg.png);
  if (color_type == PNG_COLOR_TYPE_PALETTE)
    png_set_palette_to_rgb(pg.png);
  if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
    png_set_expand_gray_1_2_4_to_8(pg.png);
  if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA) {
    png_set_gray_to_rgb(pg.png);
  }
  if (png_get_valid(pg.png, pg.info, PNG_INFO_tRNS))
    png_set_tRNS_to_alpha(pg.png);
  if (color_type == PNG_COLOR_TYPE_RGB || color_type == PNG_COLOR_TYPE_GRAY ||
      color_type == PNG_COLOR_TYPE_PALETTE) {
    png_set_filler(pg.png, 0xFF, PNG_FILLER_AFTER);
  }

  if (!png_read_update_info_safe(pg.png, pg.info)) {
    throw std::runtime_error("libpng update_info error on color PNG: " + path.string());
  }

  ColorImage img(static_cast<int>(width), static_cast<int>(height), 0xFF000000u);
  std::vector<png_bytep> row_ptrs(height);
  for (uint32_t y = 0; y < height; ++y) {
    row_ptrs[y] = reinterpret_cast<png_bytep>(&img.data[static_cast<size_t>(y) * width]);
  }
  if (!png_read_image_safe(pg.png, row_ptrs.data())) {
    throw std::runtime_error("libpng read error on color PNG body: " + path.string());
  }
  return img;
}

ThreeDMatchLoader::ThreeDMatchLoader(const std::filesystem::path& dataset_root,
                                     const std::string& sequence)
    : seq_dir_(dataset_root / sequence) {
  if (!std::filesystem::exists(seq_dir_)) {
    throw std::runtime_error("3DMatch sequence directory not found: " + seq_dir_.string());
  }

  const std::string suffix = ".depth.png";
  for (const auto& entry : std::filesystem::directory_iterator(seq_dir_)) {
    const std::string fname = entry.path().filename().string();
    if (fname.size() > suffix.size() &&
        fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0) {
      frame_prefixes_.push_back(fname.substr(0, fname.size() - suffix.size()));
    }
  }
  std::sort(frame_prefixes_.begin(), frame_prefixes_.end());
  if (frame_prefixes_.empty()) {
    throw std::runtime_error("No 3DMatch depth frames found in: " + seq_dir_.string());
  }

  // Probe first depth image dimensions to populate Camera.
  const DepthImage first = load_depth_png_16bit(seq_dir_ / (frame_prefixes_[0] + ".depth.png"));
  camera_ =
      load_intrinsics_3x3_txt(dataset_root / "camera-intrinsics.txt", first.width, first.height);
}

RgbdFrame ThreeDMatchLoader::load_frame(size_t index) const {
  if (index >= frame_prefixes_.size()) {
    throw std::out_of_range("3DMatch frame index out of range.");
  }
  const std::string& prefix = frame_prefixes_[index];
  RgbdFrame frame{};
  frame.timestamp_s = static_cast<double>(index) * (1.0 / 30.0);
  frame.camera = camera_;
  frame.depth = load_depth_png_16bit(seq_dir_ / (prefix + ".depth.png"), 1000.0f);
  const auto color_path = seq_dir_ / (prefix + ".color.png");
  if (std::filesystem::exists(color_path)) {
    frame.color = load_color_png_rgba8(color_path);
  }
  frame.T_L_C = load_matrix4x4_txt(seq_dir_ / (prefix + ".pose.txt"));
  return frame;
}

TumRgbdLoader::TumRgbdLoader(const std::filesystem::path& dataset_root, double max_time_diff_s) {
  // Standard TUM Freiburg1 RGB-D intrinsics (640x480).
  camera_.fx = 517.3f;
  camera_.fy = 516.5f;
  camera_.cx = 318.6f;
  camera_.cy = 255.3f;
  camera_.width = 640;
  camera_.height = 480;

  const auto depths = parse_tum_index_file(dataset_root / "depth.txt");
  const auto rgbs = parse_tum_index_file(dataset_root / "rgb.txt");
  const auto poses = parse_tum_groundtruth(dataset_root / "groundtruth.txt");

  if (depths.empty() || poses.empty()) {
    throw std::runtime_error("TUM RGB-D dataset has empty depth or groundtruth entries.");
  }

  for (const auto& d : depths) {
    // Find nearest pose
    size_t best_pose = 0;
    double best_pose_diff = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < poses.size(); ++i) {
      const double diff = std::abs(poses[i].ts - d.ts);
      if (diff < best_pose_diff) {
        best_pose_diff = diff;
        best_pose = i;
      }
    }
    if (best_pose_diff > max_time_diff_s) {
      continue;
    }

    // Find nearest RGB
    std::filesystem::path matched_rgb;
    if (!rgbs.empty()) {
      size_t best_rgb = 0;
      double best_rgb_diff = std::numeric_limits<double>::infinity();
      for (size_t i = 0; i < rgbs.size(); ++i) {
        const double diff = std::abs(rgbs[i].ts - d.ts);
        if (diff < best_rgb_diff) {
          best_rgb_diff = diff;
          best_rgb = i;
        }
      }
      if (best_rgb_diff <= max_time_diff_s) {
        matched_rgb = dataset_root / rgbs[best_rgb].rel_path;
      }
    }

    entries_.push_back(MatchedEntry{
        d.ts,
        dataset_root / d.rel_path,
        matched_rgb,
        poses[best_pose].tf,
    });
  }
}

RgbdFrame TumRgbdLoader::load_frame(size_t index) const {
  if (index >= entries_.size()) {
    throw std::out_of_range("TUM RGB-D frame index out of range.");
  }
  const auto& e = entries_[index];
  RgbdFrame frame{};
  frame.timestamp_s = e.timestamp_s;
  frame.camera = camera_;
  frame.depth = load_depth_png_16bit(e.depth_path, 5000.0f);
  if (!e.rgb_path.empty() && std::filesystem::exists(e.rgb_path)) {
    frame.color = load_color_png_rgba8(e.rgb_path);
  }
  frame.T_L_C = e.T_L_C;
  return frame;
}

}  // namespace vkblox::datasets
