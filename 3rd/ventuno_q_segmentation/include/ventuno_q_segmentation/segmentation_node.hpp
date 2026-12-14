// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <std_msgs/msg/header.hpp>

#if VKBLOX_HAS_QRB_TENSOR_MSGS
#include <qrb_ros_tensor_list_msgs/msg/tensor_list.hpp>
#endif

#include "ventuno_q_segmentation/yolov8_seg_codec.hpp"

namespace ventuno_q_segmentation {

/// Zero-copy intra-process rclcpp_components node for VENTUNO Q YOLOv8n-seg segmentation.
class SegmentationNode : public rclcpp::Node {
 public:
  explicit SegmentationNode(const rclcpp::NodeOptions& options);
  ~SegmentationNode() override;

 private:
  struct PendingFrame {
    int64_t stamp_ns = 0;
    LetterboxMeta meta;
    cv::Mat rgb_for_overlay;  // Only populated when debug_overlay has subscribers
  };

  void onImage(sensor_msgs::msg::Image::UniquePtr msg);
  void publishMaskAndOverlay(
      const cv::Mat& mask,
      const std_msgs::msg::Header& header,
      const cv::Mat& rgb_for_overlay);

#if VKBLOX_HAS_QRB_TENSOR_MSGS
  void onQrbTensorList(qrb_ros_tensor_list_msgs::msg::TensorList::UniquePtr msg);
#endif

#if VKBLOX_HAS_TFLITE_QNN
  void initTfliteQnnBackend(const std::string& model_path);
  void tfliteWorkerLoop();
  void cleanupTfliteQnnBackend();

  void* tflite_model_ = nullptr;
  void* tflite_options_ = nullptr;
  void* tflite_delegate_ = nullptr;
  void* tflite_interpreter_ = nullptr;

  struct LatestFrame {
    cv::Mat rgb;
    std_msgs::msg::Header header;
    bool need_overlay = false;
    bool valid = false;
  };
  std::mutex worker_mutex_;
  std::condition_variable worker_cv_;
  LatestFrame latest_frame_;
  std::atomic<bool> stop_worker_{false};
  std::thread worker_thread_;
#endif

  struct QuantParam {
    float scale = 1.0f;
    int32_t zero_point = 0;
  };

  void loadTfliteQuantParams(const std::string& model_path);

  std::string backend_;
  int input_size_ = 640;
  int mask_dilation_px_ = 4;
  InputLayout input_layout_ = InputLayout::kNHWC;
  InputDtype input_dtype_ = InputDtype::kUint8;
  PostprocessConfig post_cfg_;
  std::string qrb_input_tensor_name_;
  std::unordered_map<std::string, QuantParam> quant_by_name_;
  std::vector<QuantParam> quant_by_index_;
  std::atomic<int64_t> inference_sent_ns_{0};

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr mask_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr relay_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr overlay_pub_;

#if VKBLOX_HAS_QRB_TENSOR_MSGS
  rclcpp::Publisher<qrb_ros_tensor_list_msgs::msg::TensorList>::SharedPtr tensor_pub_;
  rclcpp::Subscription<qrb_ros_tensor_list_msgs::msg::TensorList>::SharedPtr tensor_sub_;
#endif

  std::mutex pending_mutex_;
  std::deque<PendingFrame> pending_frames_;
  static constexpr size_t kMaxPendingFrames = 32U;
};

}  // namespace ventuno_q_segmentation
