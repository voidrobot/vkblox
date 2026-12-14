// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ventuno_q_segmentation {

struct LetterboxMeta {
  int orig_h = 0;
  int orig_w = 0;
  int input_size = 640;
  float scale = 1.0f;
  int pad_x = 0;
  int pad_y = 0;
};

struct TensorView {
  const float* data = nullptr;
  std::vector<int> shape;
};

enum class InputLayout {
  kNHWC,
  kNCHW,
};

enum class InputDtype {
  kFloat32,
  kUint8,
};

struct PostprocessConfig {
  std::vector<int> target_class_ids{0};  // Default: COCO 'person' (0)
  float conf_threshold = 0.35f;
  float iou_threshold = 0.45f;
  float mask_threshold = 0.5f;
  int max_detections = 64;
  int num_classes = 80;
  int num_mask_coeffs = 32;
};

/// Resolve COCO class names (e.g. "person", "car") or integer IDs into sorted unique IDs.
std::vector<int> resolveTargetClassIds(const std::vector<std::string>& target_classes);

/// Letterbox-resize an HxWx3 RGB uint8 cv::Mat into raw bytes (float32 or uint8, NHWC or NCHW).
LetterboxMeta preprocessYolov8Seg(
    const cv::Mat& rgb_image,
    int input_size,
    InputLayout layout,
    InputDtype dtype,
    std::vector<uint8_t>& out_bytes,
    std::vector<uint32_t>& out_shape,
    uint8_t pad_value = 114);

/// Decode YOLOv8n-seg detection + prototype tensors into an orig_h x orig_w mono8 mask (0 or 255).
cv::Mat postprocessYolov8Seg(
    const TensorView& det_tensor,
    const TensorView& proto_tensor,
    const LetterboxMeta& meta,
    const PostprocessConfig& cfg);

/// Blend a red foreground overlay onto an HxWx3 RGB uint8 image for debugging.
cv::Mat renderMaskOverlay(const cv::Mat& rgb_image, const cv::Mat& mono8_mask);

}  // namespace ventuno_q_segmentation
