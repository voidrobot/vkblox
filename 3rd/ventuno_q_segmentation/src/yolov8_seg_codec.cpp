// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "ventuno_q_segmentation/yolov8_seg_codec.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <numeric>
#include <set>
#include <stdexcept>
#include <unordered_map>

#include <opencv2/imgproc.hpp>

namespace ventuno_q_segmentation {
namespace {

constexpr std::array<const char*, 80> kCocoClassNames = {
    "person",       "bicycle",      "car",          "motorcycle",   "airplane",
    "bus",          "train",        "truck",        "boat",         "traffic light",
    "fire hydrant", "stop sign",    "parking meter","bench",        "bird",
    "cat",          "dog",          "horse",        "sheep",        "cow",
    "elephant",     "bear",         "zebra",        "giraffe",      "backpack",
    "umbrella",     "handbag",      "tie",          "suitcase",     "frisbee",
    "skis",         "snowboard",    "sports ball",  "kite",         "baseball bat",
    "baseball glove","skateboard",  "surfboard",    "tennis racket","bottle",
    "wine glass",   "cup",          "fork",         "knife",        "spoon",
    "bowl",         "banana",       "apple",        "sandwich",     "orange",
    "broccoli",     "carrot",       "hot dog",      "pizza",        "donut",
    "cake",         "chair",        "couch",        "potted plant", "bed",
    "dining table", "toilet",       "tv",           "laptop",       "mouse",
    "remote",       "keyboard",     "cell phone",   "microwave",    "oven",
    "toaster",      "sink",         "refrigerator", "book",         "clock",
    "vase",         "scissors",     "teddy bear",   "hair drier",   "toothbrush",
};

std::string toLowerTrimmed(const std::string& raw) {
  size_t b = 0;
  while (b < raw.size() && std::isspace(static_cast<unsigned char>(raw[b]))) {
    ++b;
  }
  size_t e = raw.size();
  while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) {
    --e;
  }
  std::string out;
  out.reserve(e - b);
  for (size_t i = b; i < e; ++i) {
    out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
  }
  return out;
}

struct DetCandidate {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int row_idx = 0;
};

float computeIoU(const DetCandidate& a, const DetCandidate& b) {
  const float xx1 = std::max(a.x1, b.x1);
  const float yy1 = std::max(a.y1, b.y1);
  const float xx2 = std::min(a.x2, b.x2);
  const float yy2 = std::min(a.y2, b.y2);
  const float inter = std::max(0.0f, xx2 - xx1) * std::max(0.0f, yy2 - yy1);
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  return inter / (area_a + area_b - inter + 1e-6f);
}

}  // namespace

std::vector<int> resolveTargetClassIds(const std::vector<std::string>& target_classes) {
  static const std::unordered_map<std::string, int> kNameToId = [] {
    std::unordered_map<std::string, int> m;
    for (int i = 0; i < static_cast<int>(kCocoClassNames.size()); ++i) {
      m.emplace(kCocoClassNames[static_cast<size_t>(i)], i);
    }
    return m;
  }();

  std::set<int> ids;
  for (const auto& item : target_classes) {
    const std::string key = toLowerTrimmed(item);
    if (key.empty()) {
      continue;
    }
    const bool all_digits = std::all_of(key.begin(), key.end(), [](unsigned char c) {
      return std::isdigit(c) != 0;
    });
    if (all_digits) {
      const int cid = std::stoi(key);
      if (cid < 0 || cid >= static_cast<int>(kCocoClassNames.size())) {
        throw std::invalid_argument("COCO class id out of range: " + key);
      }
      ids.insert(cid);
    } else {
      const auto it = kNameToId.find(key);
      if (it == kNameToId.end()) {
        throw std::invalid_argument("Unknown COCO class name: '" + item + "'");
      }
      ids.insert(it->second);
    }
  }
  return std::vector<int>(ids.begin(), ids.end());
}

LetterboxMeta preprocessYolov8Seg(
    const cv::Mat& rgb_image,
    int input_size,
    InputLayout layout,
    InputDtype dtype,
    std::vector<uint8_t>& out_bytes,
    std::vector<uint32_t>& out_shape,
    uint8_t pad_value) {
  if (rgb_image.empty() || rgb_image.type() != CV_8UC3) {
    throw std::invalid_argument("Expected non-empty CV_8UC3 RGB image");
  }

  const int orig_h = rgb_image.rows;
  const int orig_w = rgb_image.cols;
  const float scale = std::min(
      static_cast<float>(input_size) / static_cast<float>(orig_w),
      static_cast<float>(input_size) / static_cast<float>(orig_h));
  const int new_w = std::max(1, static_cast<int>(std::lround(orig_w * scale)));
  const int new_h = std::max(1, static_cast<int>(std::lround(orig_h * scale)));

  cv::Mat resized;
  cv::resize(rgb_image, resized, cv::Size(new_w, new_h), 0.0, 0.0, cv::INTER_LINEAR);

  const int pad_x = (input_size - new_w) / 2;
  const int pad_y = (input_size - new_h) / 2;

  cv::Mat canvas(input_size, input_size, CV_8UC3, cv::Scalar(pad_value, pad_value, pad_value));
  resized.copyTo(canvas(cv::Rect(pad_x, pad_y, new_w, new_h)));

  const size_t num_pixels = static_cast<size_t>(input_size) * static_cast<size_t>(input_size);
  const size_t num_elems = num_pixels * 3U;

  if (layout == InputLayout::kNHWC) {
    out_shape = {1U, static_cast<uint32_t>(input_size), static_cast<uint32_t>(input_size), 3U};
    if (dtype == InputDtype::kUint8) {
      out_bytes.resize(num_elems);
      std::memcpy(out_bytes.data(), canvas.data, num_elems);
    } else {
      out_bytes.resize(num_elems * sizeof(float));
      float* dst = reinterpret_cast<float*>(out_bytes.data());
      const uint8_t* src = canvas.data;
      constexpr float kInv255 = 1.0f / 255.0f;
      for (size_t i = 0; i < num_elems; ++i) {
        dst[i] = static_cast<float>(src[i]) * kInv255;
      }
    }
  } else {
    out_shape = {1U, 3U, static_cast<uint32_t>(input_size), static_cast<uint32_t>(input_size)};
    if (dtype == InputDtype::kUint8) {
      out_bytes.resize(num_elems);
      uint8_t* dst = out_bytes.data();
      const uint8_t* src = canvas.data;
      for (size_t i = 0; i < num_pixels; ++i) {
        dst[i] = src[3 * i + 0];
        dst[num_pixels + i] = src[3 * i + 1];
        dst[2 * num_pixels + i] = src[3 * i + 2];
      }
    } else {
      out_bytes.resize(num_elems * sizeof(float));
      float* dst = reinterpret_cast<float*>(out_bytes.data());
      const uint8_t* src = canvas.data;
      constexpr float kInv255 = 1.0f / 255.0f;
      for (size_t i = 0; i < num_pixels; ++i) {
        dst[i] = static_cast<float>(src[3 * i + 0]) * kInv255;
        dst[num_pixels + i] = static_cast<float>(src[3 * i + 1]) * kInv255;
        dst[2 * num_pixels + i] = static_cast<float>(src[3 * i + 2]) * kInv255;
      }
    }
  }

  return LetterboxMeta{orig_h, orig_w, input_size, scale, pad_x, pad_y};
}

cv::Mat postprocessYolov8Seg(
    const TensorView& det_tensor,
    const TensorView& proto_tensor,
    const LetterboxMeta& meta,
    const PostprocessConfig& cfg) {
  cv::Mat empty_mask = cv::Mat::zeros(meta.orig_h, meta.orig_w, CV_8UC1);
  if (cfg.target_class_ids.empty() || det_tensor.data == nullptr || proto_tensor.data == nullptr) {
    return empty_mask;
  }

  const int expected_ch = 4 + cfg.num_classes + cfg.num_mask_coeffs;

  // Normalize det shape to (d0, d1)
  int det_d0 = 0;
  int det_d1 = 0;
  if (det_tensor.shape.size() == 3 && det_tensor.shape[0] == 1) {
    det_d0 = det_tensor.shape[1];
    det_d1 = det_tensor.shape[2];
  } else if (det_tensor.shape.size() == 2) {
    det_d0 = det_tensor.shape[0];
    det_d1 = det_tensor.shape[1];
  } else {
    throw std::invalid_argument("Unsupported YOLOv8-seg detection tensor rank");
  }

  bool det_ch_first = false;
  int num_anchors = 0;
  if (det_d0 == expected_ch && det_d1 != expected_ch) {
    det_ch_first = true;
    num_anchors = det_d1;
  } else if (det_d1 == expected_ch) {
    det_ch_first = false;
    num_anchors = det_d0;
  } else {
    throw std::invalid_argument("Detection tensor channel count does not match YOLOv8-seg");
  }

  auto detAt = [&](int anchor, int ch) -> float {
    return det_ch_first ? det_tensor.data[static_cast<size_t>(ch) * num_anchors + anchor]
                        : det_tensor.data[static_cast<size_t>(anchor) * expected_ch + ch];
  };

  // Normalize proto shape to (M, mh, mw) or (mh, mw, M)
  int p0 = 0;
  int p1 = 0;
  int p2 = 0;
  if (proto_tensor.shape.size() == 4 && proto_tensor.shape[0] == 1) {
    p0 = proto_tensor.shape[1];
    p1 = proto_tensor.shape[2];
    p2 = proto_tensor.shape[3];
  } else if (proto_tensor.shape.size() == 3) {
    p0 = proto_tensor.shape[0];
    p1 = proto_tensor.shape[1];
    p2 = proto_tensor.shape[2];
  } else {
    throw std::invalid_argument("Unsupported YOLOv8-seg proto tensor rank");
  }

  bool proto_ch_first = false;
  int mh = 0;
  int mw = 0;
  if (p0 == cfg.num_mask_coeffs && p2 != cfg.num_mask_coeffs) {
    proto_ch_first = true;
    mh = p1;
    mw = p2;
  } else if (p2 == cfg.num_mask_coeffs) {
    proto_ch_first = false;
    mh = p0;
    mw = p1;
  } else {
    throw std::invalid_argument("Proto tensor channel count does not match mask coeffs");
  }

  std::vector<DetCandidate> candidates;
  candidates.reserve(64);
  float max_box_val = 0.0f;

  for (int a = 0; a < num_anchors; ++a) {
    float best_score = -1.0f;
    for (int cid : cfg.target_class_ids) {
      const float s = detAt(a, 4 + cid);
      if (s > best_score) {
        best_score = s;
      }
    }
    if (best_score < cfg.conf_threshold) {
      continue;
    }
    const float cx = detAt(a, 0);
    const float cy = detAt(a, 1);
    const float bw = detAt(a, 2);
    const float bh = detAt(a, 3);
    max_box_val = std::max(
        max_box_val,
        std::max({std::abs(cx), std::abs(cy), std::abs(bw), std::abs(bh)}));
    candidates.push_back(DetCandidate{cx, cy, bw, bh, best_score, a});
  }

  if (candidates.empty()) {
    return empty_mask;
  }

  const float coord_scale = (max_box_val <= 2.0f) ? static_cast<float>(meta.input_size) : 1.0f;
  const float max_coord = static_cast<float>(meta.input_size);
  for (auto& c : candidates) {
    const float cx = c.x1 * coord_scale;
    const float cy = c.y1 * coord_scale;
    const float bw = c.x2 * coord_scale;
    const float bh = c.y2 * coord_scale;
    c.x1 = std::clamp(cx - 0.5f * bw, 0.0f, max_coord);
    c.y1 = std::clamp(cy - 0.5f * bh, 0.0f, max_coord);
    c.x2 = std::clamp(cx + 0.5f * bw, 0.0f, max_coord);
    c.y2 = std::clamp(cy + 0.5f * bh, 0.0f, max_coord);
  }

  std::sort(candidates.begin(), candidates.end(), [](const DetCandidate& a, const DetCandidate& b) {
    return a.score > b.score;
  });

  std::vector<DetCandidate> kept;
  kept.reserve(std::min(static_cast<int>(candidates.size()), cfg.max_detections));
  for (const auto& c : candidates) {
    bool suppressed = false;
    for (const auto& k : kept) {
      if (computeIoU(c, k) > cfg.iou_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push_back(c);
      if (static_cast<int>(kept.size()) >= cfg.max_detections) {
        break;
      }
    }
  }

  if (kept.empty()) {
    return empty_mask;
  }

  const float scale_x = static_cast<float>(mw) / static_cast<float>(meta.input_size);
  const float scale_y = static_cast<float>(mh) / static_cast<float>(meta.input_size);
  const size_t proto_plane = static_cast<size_t>(mh) * static_cast<size_t>(mw);
  const float logit_thresh =
      std::log(std::clamp(cfg.mask_threshold, 1e-5f, 1.0f - 1e-5f) /
               (1.0f - std::clamp(cfg.mask_threshold, 1e-5f, 1.0f - 1e-5f)));

  cv::Mat combined_proto = cv::Mat::zeros(mh, mw, CV_8UC1);
  bool any_fg = false;
  std::vector<float> coeffs(static_cast<size_t>(cfg.num_mask_coeffs));

  for (const auto& k : kept) {
    const int x1 = std::clamp(static_cast<int>(std::floor(k.x1 * scale_x)), 0, mw);
    const int y1 = std::clamp(static_cast<int>(std::floor(k.y1 * scale_y)), 0, mh);
    const int x2 = std::clamp(static_cast<int>(std::ceil(k.x2 * scale_x)), x1, mw);
    const int y2 = std::clamp(static_cast<int>(std::ceil(k.y2 * scale_y)), y1, mh);
    if (x2 <= x1 || y2 <= y1) {
      continue;
    }

    for (int m = 0; m < cfg.num_mask_coeffs; ++m) {
      coeffs[static_cast<size_t>(m)] = detAt(k.row_idx, 4 + cfg.num_classes + m);
    }

    for (int y = y1; y < y2; ++y) {
      uint8_t* dst_row = combined_proto.ptr<uint8_t>(y);
      for (int x = x1; x < x2; ++x) {
        if (dst_row[x] != 0U) {
          continue;
        }
        float acc = 0.0f;
        const size_t pix_idx = static_cast<size_t>(y) * static_cast<size_t>(mw) + x;
        if (proto_ch_first) {
          for (int m = 0; m < cfg.num_mask_coeffs; ++m) {
            acc += coeffs[static_cast<size_t>(m)] *
                   proto_tensor.data[static_cast<size_t>(m) * proto_plane + pix_idx];
          }
        } else {
          const float* p_pix = proto_tensor.data + pix_idx * cfg.num_mask_coeffs;
          for (int m = 0; m < cfg.num_mask_coeffs; ++m) {
            acc += coeffs[static_cast<size_t>(m)] * p_pix[m];
          }
        }
        if (acc >= logit_thresh) {
          dst_row[x] = 255U;
          any_fg = true;
        }
      }
    }
  }

  if (!any_fg) {
    return empty_mask;
  }

  cv::Mat mask_letterbox;
  cv::resize(
      combined_proto, mask_letterbox, cv::Size(meta.input_size, meta.input_size),
      0.0, 0.0, cv::INTER_NEAREST);

  const int unpad_w = std::max(1, static_cast<int>(std::lround(meta.orig_w * meta.scale)));
  const int unpad_h = std::max(1, static_cast<int>(std::lround(meta.orig_h * meta.scale)));
  const int crop_w = std::min(unpad_w, meta.input_size - meta.pad_x);
  const int crop_h = std::min(unpad_h, meta.input_size - meta.pad_y);
  cv::Mat mask_unpadded = mask_letterbox(cv::Rect(meta.pad_x, meta.pad_y, crop_w, crop_h));

  cv::Mat mask_orig;
  cv::resize(mask_unpadded, mask_orig, cv::Size(meta.orig_w, meta.orig_h), 0.0, 0.0, cv::INTER_NEAREST);
  return mask_orig;
}

cv::Mat renderMaskOverlay(const cv::Mat& rgb_image, const cv::Mat& mono8_mask) {
  cv::Mat overlay = rgb_image.clone();
  for (int y = 0; y < overlay.rows; ++y) {
    const uint8_t* mrow = mono8_mask.ptr<uint8_t>(y);
    cv::Vec3b* orow = overlay.ptr<cv::Vec3b>(y);
    for (int x = 0; x < overlay.cols; ++x) {
      if (mrow[x] > 0U) {
        orow[x][0] = static_cast<uint8_t>(std::min(255, static_cast<int>(orow[x][0]) / 2 + 127));
        orow[x][1] = static_cast<uint8_t>(orow[x][1] / 2);
        orow[x][2] = static_cast<uint8_t>(orow[x][2] / 2);
      }
    }
  }
  return overlay;
}

}  // namespace ventuno_q_segmentation
