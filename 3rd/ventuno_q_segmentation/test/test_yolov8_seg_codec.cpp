// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include "ventuno_q_segmentation/yolov8_seg_codec.hpp"

namespace ventuno_q_segmentation {
namespace {

TEST(Yolov8SegCodecTest, ResolveTargetClassIds) {
  const auto ids = resolveTargetClassIds({"person", "car", "0", "2"});
  ASSERT_EQ(ids.size(), 2U);
  EXPECT_EQ(ids[0], 0);
  EXPECT_EQ(ids[1], 2);
  EXPECT_THROW(resolveTargetClassIds({"not_a_coco_class"}), std::invalid_argument);
}

TEST(Yolov8SegCodecTest, PreprocessLetterbox640x400) {
  cv::Mat rgb(400, 640, CV_8UC3, cv::Scalar(255, 255, 255));
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> shape;

  const LetterboxMeta meta = preprocessYolov8Seg(
      rgb, 640, InputLayout::kNHWC, InputDtype::kFloat32, bytes, shape);
  EXPECT_EQ(meta.orig_h, 400);
  EXPECT_EQ(meta.orig_w, 640);
  EXPECT_EQ(meta.pad_x, 0);
  EXPECT_EQ(meta.pad_y, 120);
  EXPECT_NEAR(meta.scale, 1.0f, 1e-5f);
  ASSERT_EQ(shape.size(), 4U);
  EXPECT_EQ(shape[0], 1U);
  EXPECT_EQ(shape[1], 640U);
  EXPECT_EQ(shape[2], 640U);
  EXPECT_EQ(shape[3], 3U);

  const float* fdata = reinterpret_cast<const float*>(bytes.data());
  // Top padding pixel (row 10, col 320) == 114 / 255
  EXPECT_NEAR(fdata[(10 * 640 + 320) * 3], 114.0f / 255.0f, 1e-4f);
  // Center content pixel (row 320, col 320) == 1.0
  EXPECT_NEAR(fdata[(320 * 640 + 320) * 3], 1.0f, 1e-4f);
}

TEST(Yolov8SegCodecTest, PostprocessPersonUnletterboxAndClassFilter) {
  cv::Mat rgb(400, 640, CV_8UC3, cv::Scalar(0, 0, 0));
  std::vector<uint8_t> bytes;
  std::vector<uint32_t> shape;
  const LetterboxMeta meta = preprocessYolov8Seg(
      rgb, 640, InputLayout::kNHWC, InputDtype::kFloat32, bytes, shape);

  // Synthetic (1, 116, 8400) det + (1, 32, 160, 160) protos
  constexpr int kAnchors = 8400;
  std::vector<float> det(116 * kAnchors, 0.0f);
  det[0 * kAnchors + 0] = 320.0f;
  det[1 * kAnchors + 0] = 320.0f;
  det[2 * kAnchors + 0] = 160.0f;
  det[3 * kAnchors + 0] = 160.0f;
  det[(4 + 0) * kAnchors + 0] = 0.92f;  // COCO 'person'
  det[84 * kAnchors + 0] = 6.0f;        // proto channel 0

  std::vector<float> protos(32 * 160 * 160, -6.0f);
  std::fill(protos.begin(), protos.begin() + 160 * 160, 6.0f);

  TensorView det_v{det.data(), {1, 116, kAnchors}};
  TensorView proto_v{protos.data(), {1, 32, 160, 160}};

  PostprocessConfig cfg;
  cfg.target_class_ids = {0};
  const cv::Mat mask = postprocessYolov8Seg(det_v, proto_v, meta, cfg);
  ASSERT_EQ(mask.rows, 400);
  ASSERT_EQ(mask.cols, 640);
  EXPECT_EQ(mask.type(), CV_8UC1);
  EXPECT_EQ(mask.at<uint8_t>(200, 320), 255U);
  EXPECT_EQ(mask.at<uint8_t>(10, 10), 0U);

  // Non-target class (chair=56) must produce empty mask when filtering for person=0
  std::fill(det.begin(), det.end(), 0.0f);
  det[0 * kAnchors + 0] = 320.0f;
  det[1 * kAnchors + 0] = 320.0f;
  det[2 * kAnchors + 0] = 160.0f;
  det[3 * kAnchors + 0] = 160.0f;
  det[(4 + 56) * kAnchors + 0] = 0.95f;
  det[84 * kAnchors + 0] = 6.0f;
  const cv::Mat empty = postprocessYolov8Seg(det_v, proto_v, meta, cfg);
  EXPECT_EQ(cv::countNonZero(empty), 0);
}

}  // namespace
}  // namespace ventuno_q_segmentation
