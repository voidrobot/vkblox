// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "qublox/core/types.hpp"
#include "qublox/core/weighting_function.hpp"
#include "qublox/cpu_ref/cpu_integrators.hpp"
#include "qublox/datasets/rgbd_loader.hpp"
#include "qublox/io/ply_writer.hpp"
#include "qublox/sensors/camera.hpp"
#include "qublox/sensors/lidar.hpp"
#include "qublox/vulkan/vk_context.hpp"

#include <png.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

void expect_near(float a, float b, float tol, const std::string& msg) {
  if (std::abs(a - b) > tol) {
    throw std::runtime_error("TEST FAILED: " + msg + " (actual=" + std::to_string(a) +
                             ", expected=" + std::to_string(b) + ")");
  }
}

template <typename Fn>
void expect_throws(Fn&& fn, const std::string& msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  expect_true(threw, msg);
}

void write_test_depth_png_16bit(const std::filesystem::path& path, int w, int h,
                                uint16_t fill_val) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  expect_true(fp != nullptr, "open test depth png for write");
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  png_init_io(png, fp);
  png_set_IHDR(png, info, w, h, 16, PNG_COLOR_TYPE_GRAY, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  png_set_swap(png);
  std::vector<uint16_t> row(static_cast<size_t>(w), fill_val);
  for (int y = 0; y < h; ++y) {
    png_write_row(png, reinterpret_cast<png_bytep>(row.data()));
  }
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  std::fclose(fp);
}

void write_test_rgb_png_8bit(const std::filesystem::path& path, int w, int h, uint8_t r, uint8_t g,
                             uint8_t b) {
  FILE* fp = std::fopen(path.c_str(), "wb");
  expect_true(fp != nullptr, "open test rgb png for write");
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  png_init_io(png, fp);
  png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  std::vector<uint8_t> row(static_cast<size_t>(w) * 3u);
  for (int x = 0; x < w; ++x) {
    row[x * 3 + 0] = r;
    row[x * 3 + 1] = g;
    row[x * 3 + 2] = b;
  }
  for (int y = 0; y < h; ++y) {
    png_write_row(png, row.data());
  }
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  std::fclose(fp);
}

void test_all_weighting_functions() {
  using qublox::WeightingFunctionType;
  constexpr float kTrunc = 0.2f;

  // 1. kConstantWeight
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kConstantWeight, 2.0f,
                                                  1.5f, kTrunc),
              1.0f, 1e-6f, "kConstantWeight == 1.0");

  // 2. kConstantDropoffWeight (in front, behind within band, behind beyond band, tiny trunc)
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kConstantDropoffWeight,
                                                  2.0f, 1.8f, kTrunc),
              1.0f, 1e-6f, "Dropoff in front == 1.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kConstantDropoffWeight,
                                                  2.0f, 2.1f, kTrunc),
              0.5f, 1e-5f, "Dropoff half behind == 0.5");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kConstantDropoffWeight,
                                                  2.0f, 2.25f, kTrunc),
              0.0f, 1e-6f, "Dropoff beyond trunc == 0.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kConstantDropoffWeight,
                                                  2.0f, 2.0f, qublox::kWeightEpsilon),
              0.0f, 1e-6f, "Dropoff trunc == kWeightEpsilon == 0.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kConstantDropoffWeight,
                                                  2.0f, 2.0f, 0.005f),
              0.0f, 1e-6f, "Dropoff tiny trunc == 0.0");

  // 3. kInverseSquareWeight (near cam, exact epsilon, normal, at/beyond trunc behind)
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kInverseSquareWeight, 2.0f,
                                                  qublox::kWeightEpsilon, kTrunc),
              1.0f, 1e-6f, "InvSq at kWeightEpsilon == 1.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kInverseSquareWeight, 2.0f,
                                                  0.005f, kTrunc),
              1.0f, 1e-6f, "InvSq near cam == 1.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kInverseSquareWeight, 2.0f,
                                                  2.0f, kTrunc),
              0.25f, 1e-6f, "InvSq at 2m == 0.25");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kInverseSquareWeight, 2.0f,
                                                  2.25f, 0.25f),
              0.0f, 1e-6f, "InvSq at exact binary trunc behind == 0.0");

  // 4. kInverseSquareDropoffWeight
  expect_near(qublox::evaluate_weighting_function(
                  WeightingFunctionType::kInverseSquareDropoffWeight, 2.0f, 2.1f, kTrunc),
              (1.0f / (2.1f * 2.1f)) * 0.5f, 1e-5f, "InvSqDropoff half behind");

  // 5. kInverseSquareTsdfDistancePenalty (inside vs exact binary boundary vs outside trunc band)
  expect_near(qublox::evaluate_weighting_function(
                  WeightingFunctionType::kInverseSquareTsdfDistancePenalty, 2.0f, 1.9f, kTrunc),
              1.0f / (1.9f * 1.9f), 1e-5f, "TsdfPenalty inside band == 1.0 * inv_sq");
  expect_near(qublox::evaluate_weighting_function(
                  WeightingFunctionType::kInverseSquareTsdfDistancePenalty, 2.0f, 1.75f, 0.25f),
              0.1f / (1.75f * 1.75f), 1e-5f, "TsdfPenalty exact binary boundary == 0.1 * inv_sq");
  expect_near(qublox::evaluate_weighting_function(
                  WeightingFunctionType::kInverseSquareTsdfDistancePenalty, 2.0f, 1.5f, kTrunc),
              0.1f / (1.5f * 1.5f), 1e-5f, "TsdfPenalty outside band == 0.1 * inv_sq");

  // 6. kLinearWithMax (<= 1.0 vs > 1.0)
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kLinearWithMax, 2.0f, 0.8f,
                                                  kTrunc),
              1.0f, 1e-6f, "LinearWithMax <= 1m == 1.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kLinearWithMax, 2.0f, 1.0f,
                                                  kTrunc),
              1.0f, 1e-6f, "LinearWithMax == 1m == 1.0");
  expect_near(qublox::evaluate_weighting_function(WeightingFunctionType::kLinearWithMax, 2.0f, 4.0f,
                                                  kTrunc),
              0.25f, 1e-6f, "LinearWithMax at 4m == 0.25");

  std::cout << "[PASS] test_all_weighting_functions\n";
}

void test_geometry_camera_lidar_invariants() {
  // Transform inverse roundtrip invariant
  const qublox::Transform tf = qublox::Transform::from_translation_quaternion(
      {1.5f, -2.3f, 0.7f}, {0.2f, -0.4f, 0.5f, 0.75f});
  const qublox::Transform inv = tf.inverse();
  const qublox::Vec3f p{3.2f, -1.1f, 4.4f};
  const qublox::Vec3f roundtrip = inv.transform_point(tf.transform_point(p));
  expect_near(roundtrip.x, p.x, 1e-4f, "Transform inverse roundtrip x");
  expect_near(roundtrip.y, p.y, 1e-4f, "Transform inverse roundtrip y");
  expect_near(roundtrip.z, p.z, 1e-4f, "Transform inverse roundtrip z");

  // Voxel origin vs center offset (+0.5 * voxel_size)
  const qublox::Vec3f orig = qublox::voxel_origin_position({1, -1, 0}, 2, 3, 4, 0.05f);
  const qublox::Vec3f ctr = qublox::voxel_center_position({1, -1, 0}, 2, 3, 4, 0.05f);
  expect_near(ctr.x - orig.x, 0.025f, 1e-6f, "Center - origin == half voxel x");
  expect_near(ctr.y - orig.y, 0.025f, 1e-6f, "Center - origin == half voxel y");
  expect_near(ctr.z - orig.z, 0.025f, 1e-6f, "Center - origin == half voxel z");

  // Camera project / unproject & exact boundary checks
  qublox::Camera cam{500.0f, 500.0f, 320.0f, 240.0f, 640, 480};
  qublox::Vec2f uv{};
  expect_true(!cam.project({0.0f, 0.0f, 0.0f}, uv), "Camera rejects z == 0");
  expect_true(!cam.project({0.0f, 0.0f, -1.0f}, uv), "Camera rejects z < 0");
  // Off-center non-unit depth point (kills div/mul and unproject mutants)
  expect_true(cam.project({0.5f, -0.3f, 2.0f}, uv), "Camera projects off-center point");
  expect_near(uv.x, 445.0f, 1e-4f, "Off-center u == 500*(0.5/2)+320");
  expect_near(uv.y, 165.0f, 1e-4f, "Off-center v == 500*(-0.3/2)+240");
  const qublox::Vec3f unp = cam.unproject(uv.x, uv.y, 2.0f);
  expect_near(unp.x, 0.5f, 1e-4f, "Unproject off-center x");
  expect_near(unp.y, -0.3f, 1e-4f, "Unproject off-center y");
  expect_near(unp.z, 2.0f, 1e-4f, "Unproject off-center z");
  // Exact image edge boundaries: (0,0) valid; (width, *) and (*, height) invalid
  expect_true(cam.project({-320.0f / 500.0f * 2.0f, -240.0f / 500.0f * 2.0f, 2.0f}, uv),
              "Camera accepts exact (0, 0) corner");
  expect_near(uv.x, 0.0f, 1e-4f, "Corner u == 0");
  expect_near(uv.y, 0.0f, 1e-4f, "Corner v == 0");
  expect_true(!cam.project({320.0f / 500.0f * 2.0f, 0.0f, 2.0f}, uv),
              "Camera rejects exact u == width");
  expect_true(!cam.project({0.0f, 240.0f / 500.0f * 2.0f, 2.0f}, uv),
              "Camera rejects exact v == height");

  // Lidar project boundaries, azimuth wrapping, and elevation mapping
  qublox::Lidar lidar{};
  float range = 0.0f;
  expect_true(!lidar.project({0.05f, 0.0f, 0.0f}, uv, range), "Lidar rejects < min_range");
  expect_true(lidar.project({lidar.min_valid_range_m, 0.0f, 0.0f}, uv, range),
              "Lidar accepts exact min_range");
  expect_near(uv.x, 0.0f, 1e-4f, "Lidar azimuth == 0 maps to u == 0 (not 1024)");
  expect_true(lidar.project({lidar.max_valid_range_m, 0.0f, 0.0f}, uv, range),
              "Lidar accepts exact max_range");
  expect_true(!lidar.project({50.0f, 0.0f, 0.0f}, uv, range), "Lidar rejects > max_range");
  expect_true(!lidar.project({1.0f, 0.0f, 5.0f}, uv, range), "Lidar rejects > +half_vfov");
  expect_true(!lidar.project({1.0f, 0.0f, -5.0f}, uv, range), "Lidar rejects < -half_vfov");
  // Exact elevation boundaries (+/- half_vfov)
  const float half_vfov = 0.5f * lidar.vertical_fov_rad;
  expect_true(
      lidar.project({5.0f * std::cos(half_vfov), 0.0f, 5.0f * std::sin(half_vfov)}, uv, range),
      "Lidar accepts exact +half_vfov");
  expect_near(uv.y, 0.0f, 1e-3f, "Lidar +half_vfov maps to v == 0");
  expect_true(
      lidar.project({5.0f * std::cos(half_vfov), 0.0f, -5.0f * std::sin(half_vfov)}, uv, range),
      "Lidar accepts exact -half_vfov");
  expect_near(uv.y, static_cast<float>(lidar.num_elevation_divisions), 1e-3f,
              "Lidar -half_vfov maps to v == num_elevation_divisions");
  // Positive & negative azimuth + non-zero elevation
  expect_true(lidar.project({3.0f, 3.0f, 0.5f}, uv, range), "Lidar positive azimuth + elevation");
  expect_near(uv.x, 0.125f * static_cast<float>(lidar.num_azimuth_divisions), 1e-2f,
              "Lidar +pi/4 azimuth u == 128");
  const float exp_elev = std::atan2(0.5f, std::sqrt(18.0f));
  const float exp_v = ((half_vfov - exp_elev) / lidar.vertical_fov_rad) *
                      static_cast<float>(lidar.num_elevation_divisions);
  expect_near(uv.y, exp_v, 1e-2f, "Lidar non-zero elevation v");
  expect_true(lidar.project({3.0f, -3.0f, 0.0f}, uv, range), "Lidar negative azimuth");
  expect_near(uv.x, 0.875f * static_cast<float>(lidar.num_azimuth_divisions), 1e-2f,
              "Lidar -pi/4 azimuth wraps to u == 896");
  expect_near(uv.y, 0.5f * static_cast<float>(lidar.num_elevation_divisions), 1e-2f,
              "Lidar zero elevation v == num_elevation_divisions / 2");

  std::cout << "[PASS] test_geometry_camera_lidar_invariants\n";
}

void test_tum_loader_and_error_paths() {
  const auto tmp = std::filesystem::temp_directory_path() / "qublox_test_tum_synth";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp / "depth");
  std::filesystem::create_directories(tmp / "rgb");

  // Depth value 10000 / 5000.0 = 2.0m
  write_test_depth_png_16bit(tmp / "depth/1000.000.png", 16, 12, 10000u);
  write_test_depth_png_16bit(tmp / "depth/1005.000.png", 16, 12,
                             15000u);  // No matching pose (>0.02s)
  write_test_rgb_png_8bit(tmp / "rgb/1000.005.png", 16, 12, 12, 34, 56);

  {
    std::ofstream f(tmp / "depth.txt");
    f << "# comment line\n1000.000 depth/1000.000.png\n1005.000 depth/1005.000.png\n";
  }
  {
    std::ofstream f(tmp / "rgb.txt");
    f << "# comment\n1000.005 rgb/1000.005.png\n";
  }
  {
    std::ofstream f(tmp / "groundtruth.txt");
    f << "# comment\n1000.010 1.0 2.0 3.0 0.0 0.0 0.0 1.0\n";
  }

  qublox::datasets::TumRgbdLoader loader(tmp, 0.02);
  expect_true(loader.num_frames() == 1u, "TUM loader matches only frame within 0.02s");
  const auto fr = loader.load_frame(0);
  expect_true(fr.depth.width == 16 && fr.depth.height == 12, "TUM depth dimensions");
  expect_near(fr.depth.at(0, 0), 2.0f, 1e-4f, "TUM depth scale 10000/5000 == 2.0m");
  expect_near(fr.T_L_C.t.x, 1.0f, 1e-5f, "TUM pose tx");
  expect_near(fr.T_L_C.t.y, 2.0f, 1e-5f, "TUM pose ty");
  expect_near(fr.T_L_C.t.z, 3.0f, 1e-5f, "TUM pose tz");
  uint8_t r = 0, g = 0, b = 0, a = 0;
  qublox::unpack_rgba8(fr.color.at(0, 0), r, g, b, a);
  expect_true(r == 12 && g == 34 && b == 56 && a == 255, "TUM RGB color values");

  expect_throws([&]() { (void)loader.load_frame(1); }, "TUM out-of-range throws");
  expect_throws([&]() { qublox::datasets::TumRgbdLoader bad(tmp / "missing"); },
                "Missing TUM dir throws");
  expect_throws([&]() { (void)qublox::datasets::load_depth_png_16bit(tmp / "rgb/1000.005.png"); },
                "8-bit RGB passed to 16-bit depth loader throws");

  std::filesystem::remove_all(tmp);
  std::cout << "[PASS] test_tum_loader_and_error_paths\n";
}

void test_ply_writer_exact_output() {
  const auto tmp = std::filesystem::temp_directory_path() / "qublox_test_ply_unit";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp);

  // 1. write_triangle_mesh_ply with 2 triangles, normals, and RGBA colors
  qublox::io::TriangleMesh mesh;
  mesh.vertices = {
      {0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
      {1.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
  };
  mesh.normals = {
      {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f},
      {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f},
  };
  mesh.rgba_colors = {
      qublox::pack_rgba8(10, 20, 30, 255),    qublox::pack_rgba8(40, 50, 60, 255),
      qublox::pack_rgba8(70, 80, 90, 255),    qublox::pack_rgba8(100, 110, 120, 255),
      qublox::pack_rgba8(130, 140, 150, 255), qublox::pack_rgba8(160, 170, 180, 255),
  };

  const auto mesh_path = tmp / "mesh.ply";
  expect_true(qublox::io::write_triangle_mesh_ply(mesh, mesh_path) == 2u,
              "write_triangle_mesh_ply returns 2 triangles");
  std::ifstream in(mesh_path);
  expect_true(static_cast<bool>(in), "open mesh.ply for read");
  std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  expect_true(content.find("element vertex 6\n") != std::string::npos,
              "mesh.ply vertex count == 6");
  expect_true(content.find("element face 2\n") != std::string::npos, "mesh.ply face count == 2");
  expect_true(content.find("10 20 30\n") != std::string::npos, "mesh.ply vertex 0 color");
  expect_true(content.find("160 170 180\n") != std::string::npos, "mesh.ply vertex 5 color");
  expect_true(content.find("3 0 1 2\n") != std::string::npos, "mesh.ply face 0 indices");
  expect_true(content.find("3 3 4 5\n") != std::string::npos, "mesh.ply face 1 indices");
  expect_true(content.find("3 6 7 8\n") == std::string::npos, "mesh.ply has no extra face 2");

  // 2. write_triangle_mesh_ply fallback when normals/colors are empty
  qublox::io::TriangleMesh bare_mesh;
  bare_mesh.vertices = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
  const auto bare_path = tmp / "bare.ply";
  expect_true(qublox::io::write_triangle_mesh_ply(bare_mesh, bare_path) == 1u,
              "write_triangle_mesh_ply bare returns 1 triangle");
  std::ifstream in_bare(bare_path);
  std::string bare_content((std::istreambuf_iterator<char>(in_bare)),
                           std::istreambuf_iterator<char>());
  expect_true(bare_content.find("element vertex 3\n") != std::string::npos, "bare.ply vertex == 3");
  expect_true(bare_content.find("180 180 180\n") != std::string::npos,
              "bare.ply default gray color");
  expect_true(bare_content.find("3 0 1 2\n") != std::string::npos, "bare.ply face 0");

  // 3. write_tsdf_surface_ply with color layer & exact filtering boundaries
  qublox::TsdfLayer tsdf(0.1f);
  qublox::ColorLayer colors(0.1f);
  auto* tb = tsdf.allocate_block({0, 0, 0});
  auto* cb = colors.allocate_block({0, 0, 0});
  // Voxel (1,2,3): weight == 1.0 >= 0.5, |dist| == 0.05 <= 0.1*0.75 (0.075) -> INCLUDED with color
  tb->at(1, 2, 3) = {0.05f, 1.0f};
  cb->at(1, 2, 3) = {qublox::pack_rgba8(11, 22, 33, 255), 1.0f};
  // Voxel (2,2,3): weight == 0.5 (exact min_weight), |dist| == 0.075 (exact dist_thresh) ->
  // INCLUDED without color weight
  tb->at(2, 2, 3) = {0.075f, 0.5f};
  cb->at(2, 2, 3) = {qublox::pack_rgba8(99, 99, 99, 255), 0.0f};
  // Voxel (3,2,3): weight < min_weight -> EXCLUDED
  tb->at(3, 2, 3) = {0.0f, 0.49f};
  // Voxel (4,2,3): |dist| > dist_thresh -> EXCLUDED
  tb->at(4, 2, 3) = {0.08f, 1.0f};

  const auto surf_path = tmp / "surf.ply";
  const size_t nsurf = qublox::io::write_tsdf_surface_ply(tsdf, &colors, surf_path, 0.5f, 0.75f);
  expect_true(nsurf == 2u, "write_tsdf_surface_ply exports exactly 2 surface voxels");
  std::ifstream in_surf(surf_path);
  std::string surf_content((std::istreambuf_iterator<char>(in_surf)),
                           std::istreambuf_iterator<char>());
  expect_true(surf_content.find("element vertex 2\n") != std::string::npos, "surf.ply vertex == 2");
  expect_true(surf_content.find("11 22 33\n") != std::string::npos, "surf.ply colored voxel");
  expect_true(surf_content.find("180 180 180\n") != std::string::npos,
              "surf.ply zero-weight color fallback");

  const auto surf_nocol_path = tmp / "surf_nocol.ply";
  expect_true(qublox::io::write_tsdf_surface_ply(tsdf, nullptr, surf_nocol_path, 0.5f, 0.75f) == 2u,
              "write_tsdf_surface_ply nullptr color_layer exports 2 voxels");

  std::filesystem::remove_all(tmp);
  std::cout << "[PASS] test_ply_writer_exact_output\n";
}

void test_dmabuf_error_paths() {
  qublox::vk::ContextOptions opts{};
  opts.enable_validation = true;
  qublox::vk::VulkanContext ctx(opts);

  expect_throws([&]() { (void)ctx.import_dmabuf_storage_buffer(-1, 4096); },
                "Negative dmabuf_fd throws");
  expect_throws([&]() { (void)ctx.import_dmabuf_storage_buffer(99999, 0); },
                "Zero size dmabuf throws");
  expect_throws([&]() { (void)ctx.import_dmabuf_storage_buffer(99999, 4096); },
                "Invalid dmabuf fd throws");

  std::cout << "[PASS] test_dmabuf_error_paths\n";
}

void test_3dmatch_and_matrix_loaders() {
  const auto tmp = std::filesystem::temp_directory_path() / "qublox_test_3dmatch";
  std::filesystem::remove_all(tmp);
  std::filesystem::create_directories(tmp / "seq-01");

  // 1. Missing directory throws
  expect_throws([&]() { qublox::datasets::ThreeDMatchLoader loader(tmp / "nonexistent"); },
                "Missing 3DMatch directory throws");

  // 2. Missing camera-intrinsics.txt throws
  expect_throws([&]() { qublox::datasets::ThreeDMatchLoader loader(tmp); },
                "Missing camera-intrinsics.txt throws");

  // 3. Valid camera-intrinsics.txt + empty seq-01 throws (no frames)
  {
    std::ofstream out(tmp / "camera-intrinsics.txt");
    out << "525.0 0.0 319.5\n0.0 525.0 239.5\n0.0 0.0 1.0\n";
  }
  expect_throws([&]() { qublox::datasets::ThreeDMatchLoader loader(tmp); },
                "Empty 3DMatch sequence throws");

  // 4. Malformed camera-intrinsics.txt throws
  {
    std::ofstream out(tmp / "camera-intrinsics.txt");
    out << "525.0 0.0\n";
  }
  expect_throws([&]() { qublox::datasets::ThreeDMatchLoader loader(tmp); },
                "Malformed camera-intrinsics.txt throws");

  std::filesystem::remove_all(tmp);
  std::cout << "[PASS] test_3dmatch_and_matrix_loaders\n";
}

}  // namespace

int main() {
  try {
    test_all_weighting_functions();
    test_geometry_camera_lidar_invariants();
    test_tum_loader_and_error_paths();
    test_ply_writer_exact_output();
    test_dmabuf_error_paths();
    test_3dmatch_and_matrix_loaders();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
