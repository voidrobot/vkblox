// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "ventuno_q_segmentation/segmentation_node.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>
#include <rclcpp_components/register_node_macro.hpp>

namespace ventuno_q_segmentation {
namespace {

constexpr int32_t kQrbDtypeUint8 = 0;
constexpr int32_t kQrbDtypeFloat32 = 2;

std::string toLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return s;
}

int64_t stampToNs(const std_msgs::msg::Header& h) {
  return static_cast<int64_t>(h.stamp.sec) * 1000000000LL +
         static_cast<int64_t>(h.stamp.nanosec);
}

cv::Mat imageMsgToRgb(const sensor_msgs::msg::Image& msg) {
  const std::string enc = toLower(msg.encoding);
  const int h = static_cast<int>(msg.height);
  const int w = static_cast<int>(msg.width);
  const size_t step = static_cast<size_t>(msg.step);

  if (enc == "rgb8") {
    cv::Mat view(h, w, CV_8UC3, const_cast<uint8_t*>(msg.data.data()), step);
    return view.clone();
  }
  if (enc == "bgr8") {
    cv::Mat view(h, w, CV_8UC3, const_cast<uint8_t*>(msg.data.data()), step);
    cv::Mat rgb;
    cv::cvtColor(view, rgb, cv::COLOR_BGR2RGB);
    return rgb;
  }
  if (enc == "rgba8" || enc == "bgra8") {
    cv::Mat view(h, w, CV_8UC4, const_cast<uint8_t*>(msg.data.data()), step);
    cv::Mat rgb;
    cv::cvtColor(view, rgb, enc == "bgra8" ? cv::COLOR_BGRA2RGB : cv::COLOR_RGBA2RGB);
    return rgb;
  }
  throw std::invalid_argument("Unsupported image encoding: '" + msg.encoding + "'");
}

sensor_msgs::msg::Image::UniquePtr mono8ToImageMsg(
    const cv::Mat& mask, const std_msgs::msg::Header& header) {
  auto msg = std::make_unique<sensor_msgs::msg::Image>();
  msg->header = header;
  msg->height = static_cast<uint32_t>(mask.rows);
  msg->width = static_cast<uint32_t>(mask.cols);
  msg->encoding = "mono8";
  msg->is_bigendian = 0;
  msg->step = static_cast<uint32_t>(mask.cols);
  const size_t nbytes = static_cast<size_t>(mask.rows) * static_cast<size_t>(mask.cols);
  msg->data.resize(nbytes);
  if (mask.isContinuous()) {
    std::memcpy(msg->data.data(), mask.data, nbytes);
  } else {
    for (int y = 0; y < mask.rows; ++y) {
      std::memcpy(msg->data.data() + static_cast<size_t>(y) * mask.cols, mask.ptr<uint8_t>(y),
                  static_cast<size_t>(mask.cols));
    }
  }
  return msg;
}

sensor_msgs::msg::Image::UniquePtr rgbToImageMsg(
    const cv::Mat& rgb, const std_msgs::msg::Header& header) {
  auto msg = std::make_unique<sensor_msgs::msg::Image>();
  msg->header = header;
  msg->height = static_cast<uint32_t>(rgb.rows);
  msg->width = static_cast<uint32_t>(rgb.cols);
  msg->encoding = "rgb8";
  msg->is_bigendian = 0;
  msg->step = static_cast<uint32_t>(rgb.cols * 3);
  const size_t nbytes = static_cast<size_t>(rgb.rows) * static_cast<size_t>(rgb.cols) * 3U;
  msg->data.resize(nbytes);
  if (rgb.isContinuous()) {
    std::memcpy(msg->data.data(), rgb.data, nbytes);
  } else {
    for (int y = 0; y < rgb.rows; ++y) {
      std::memcpy(msg->data.data() + static_cast<size_t>(y) * rgb.cols * 3U, rgb.ptr<uint8_t>(y),
                  static_cast<size_t>(rgb.cols) * 3U);
    }
  }
  return msg;
}

}  // namespace

SegmentationNode::SegmentationNode(const rclcpp::NodeOptions& options)
    : Node("ventuno_q_segmentation_node", options) {
  backend_ = toLower(this->declare_parameter<std::string>("backend", "qrb_ros"));
  const auto input_topic =
      this->declare_parameter<std::string>("input_image_topic", "/front_stereo_camera/left/image_raw");
  const auto relay_topic = this->declare_parameter<std::string>("relay_image_topic", "");
  const auto output_topic =
      this->declare_parameter<std::string>("output_mask_topic", "/npu_segmentation/mask");
  const auto overlay_topic =
      this->declare_parameter<std::string>("debug_overlay_topic", "~/debug_overlay");
  const auto qos_name = this->declare_parameter<std::string>("qos_profile", "DEFAULT");
  const auto target_classes =
      this->declare_parameter<std::vector<std::string>>("target_classes", {"person"});

  input_size_ = this->declare_parameter<int>("input_size", 640);
  const auto layout_str = toLower(this->declare_parameter<std::string>("input_layout", "NHWC"));
  const auto dtype_str = toLower(this->declare_parameter<std::string>("input_dtype", "float32"));
  input_layout_ = (layout_str == "nchw") ? InputLayout::kNCHW : InputLayout::kNHWC;
  input_dtype_ = (dtype_str == "uint8") ? InputDtype::kUint8 : InputDtype::kFloat32;

  post_cfg_.target_class_ids = resolveTargetClassIds(target_classes);
  post_cfg_.conf_threshold =
      static_cast<float>(this->declare_parameter<double>("conf_threshold", 0.35));
  post_cfg_.iou_threshold =
      static_cast<float>(this->declare_parameter<double>("iou_threshold", 0.45));
  post_cfg_.mask_threshold =
      static_cast<float>(this->declare_parameter<double>("mask_threshold", 0.5));
  post_cfg_.max_detections = this->declare_parameter<int>("max_detections", 64);

  const auto qrb_in_topic =
      this->declare_parameter<std::string>("qrb_input_tensor_topic", "qrb_inference_input_tensor");
  const auto qrb_out_topic =
      this->declare_parameter<std::string>("qrb_output_tensor_topic", "qrb_inference_output_tensor");
  qrb_input_tensor_name_ = this->declare_parameter<std::string>("qrb_input_tensor_name", "images");

  rclcpp::QoS sub_qos = (qos_name == "SENSOR_DATA")
                            ? rclcpp::SensorDataQoS().keep_last(10)
                            : rclcpp::QoS(rclcpp::KeepLast(10)).reliable();
  // RELIABLE publishers are compatible with both RELIABLE (RViz2) and BEST_EFFORT (vkblox_node)
  rclcpp::QoS pub_qos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable();

  mask_pub_ = this->create_publisher<sensor_msgs::msg::Image>(output_topic, pub_qos);
  if (!relay_topic.empty()) {
    relay_pub_ = this->create_publisher<sensor_msgs::msg::Image>(relay_topic, pub_qos);
  }
  if (!overlay_topic.empty()) {
    overlay_pub_ = this->create_publisher<sensor_msgs::msg::Image>(overlay_topic, pub_qos);
  }

  if (backend_ == "qrb_ros") {
#if VKBLOX_HAS_QRB_TENSOR_MSGS
    tensor_pub_ =
        this->create_publisher<qrb_ros_tensor_list_msgs::msg::TensorList>(qrb_in_topic, pub_qos);
    tensor_sub_ = this->create_subscription<qrb_ros_tensor_list_msgs::msg::TensorList>(
        qrb_out_topic, pub_qos,
        [this](qrb_ros_tensor_list_msgs::msg::TensorList::UniquePtr msg) {
          this->onQrbTensorList(std::move(msg));
        });
#else
    RCLCPP_WARN(
        this->get_logger(),
        "qrb_ros_tensor_list_msgs not found at compile time; falling back to passthrough_empty");
    backend_ = "passthrough_empty";
#endif
  } else if (backend_ != "passthrough_empty") {
    throw std::invalid_argument(
        "Unsupported backend '" + backend_ + "'. Expected 'qrb_ros' or 'passthrough_empty'.");
  }

  image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
      input_topic, sub_qos,
      [this](sensor_msgs::msg::Image::UniquePtr msg) { this->onImage(std::move(msg)); });

  RCLCPP_INFO(
      this->get_logger(),
      "Initialized C++ ventuno_q_segmentation_node (backend=%s, in=%s, relay=%s, out=%s, "
      "qos=%s, size=%d, intra_process=%s)",
      backend_.c_str(), input_topic.c_str(), relay_topic.c_str(), output_topic.c_str(),
      qos_name.c_str(), input_size_,
      this->get_node_options().use_intra_process_comms() ? "ON" : "OFF");
}

void SegmentationNode::publishMaskAndOverlay(
    const cv::Mat& mask,
    const std_msgs::msg::Header& header,
    const cv::Mat& rgb_for_overlay) {
  mask_pub_->publish(mono8ToImageMsg(mask, header));
  if (overlay_pub_ && !rgb_for_overlay.empty() && overlay_pub_->get_subscription_count() > 0U) {
    overlay_pub_->publish(rgbToImageMsg(renderMaskOverlay(rgb_for_overlay, mask), header));
  }
}

void SegmentationNode::onImage(sensor_msgs::msg::Image::UniquePtr msg) {
  if (!msg) {
    return;
  }

  const auto header = msg->header;
  const int height = static_cast<int>(msg->height);
  const int width = static_cast<int>(msg->width);

  const bool need_overlay = overlay_pub_ && overlay_pub_->get_subscription_count() > 0U;
  const bool need_rgb = (backend_ != "passthrough_empty") || need_overlay;

  cv::Mat rgb;
  if (need_rgb) {
    try {
      rgb = imageMsgToRgb(*msg);
    } catch (const std::exception& e) {
      RCLCPP_ERROR_THROTTLE(this->get_logger(), *this->get_clock(), 2000, "%s", e.what());
      return;
    }
  }

  // Zero-copy intra-process relay: move the incoming UniquePtr directly to relay_pub_!
  if (relay_pub_ && relay_pub_->get_subscription_count() > 0U) {
    relay_pub_->publish(std::move(msg));
  }

  if (backend_ == "passthrough_empty") {
    cv::Mat empty_mask = cv::Mat::zeros(height, width, CV_8UC1);
    publishMaskAndOverlay(empty_mask, header, need_overlay ? rgb : cv::Mat());
    return;
  }

#if VKBLOX_HAS_QRB_TENSOR_MSGS
  auto tl_msg = std::make_unique<qrb_ros_tensor_list_msgs::msg::TensorList>();
  tl_msg->header = header;
  tl_msg->tensor_list.resize(1);
  auto& t = tl_msg->tensor_list[0];
  t.name = qrb_input_tensor_name_;
  t.data_type = (input_dtype_ == InputDtype::kFloat32) ? kQrbDtypeFloat32 : kQrbDtypeUint8;

  const LetterboxMeta meta = preprocessYolov8Seg(
      rgb, input_size_, input_layout_, input_dtype_, t.data, t.shape);

  {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    pending_frames_.push_back(PendingFrame{stampToNs(header), meta, need_overlay ? rgb : cv::Mat()});
    while (pending_frames_.size() > kMaxPendingFrames) {
      pending_frames_.pop_front();
    }
  }

  tensor_pub_->publish(std::move(tl_msg));
#endif
}

#if VKBLOX_HAS_QRB_TENSOR_MSGS
void SegmentationNode::onQrbTensorList(qrb_ros_tensor_list_msgs::msg::TensorList::UniquePtr msg) {
  if (!msg || msg->tensor_list.size() < 2U) {
    RCLCPP_ERROR_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Expected 2 YOLOv8-seg output tensors (det, protos), got %zu",
        msg ? msg->tensor_list.size() : 0U);
    return;
  }

  PendingFrame pending;
  {
    std::lock_guard<std::mutex> lock(pending_mutex_);
    if (pending_frames_.empty()) {
      return;
    }
    const int64_t target_ns = stampToNs(msg->header);
    auto it = std::find_if(
        pending_frames_.begin(), pending_frames_.end(),
        [target_ns](const PendingFrame& f) { return f.stamp_ns == target_ns; });
    if (it != pending_frames_.end()) {
      pending = std::move(*it);
      pending_frames_.erase(pending_frames_.begin(), std::next(it));
    } else {
      pending = std::move(pending_frames_.front());
      pending_frames_.pop_front();
    }
  }

  std::vector<TensorView> views;
  views.reserve(msg->tensor_list.size());
  for (const auto& t : msg->tensor_list) {
    if (t.data_type != kQrbDtypeFloat32) {
      RCLCPP_ERROR_THROTTLE(
          this->get_logger(), *this->get_clock(), 2000,
          "Unsupported QRB output tensor data_type=%d (expected float32=2)", t.data_type);
      return;
    }
    TensorView v;
    v.data = reinterpret_cast<const float*>(t.data.data());
    v.shape.reserve(t.shape.size());
    for (uint32_t d : t.shape) {
      v.shape.push_back(static_cast<int>(d));
    }
    views.push_back(std::move(v));
  }

  // Identify det (rank 2/3) vs proto (rank 4 or rank 3 with 32 channels)
  const TensorView* det_v = nullptr;
  const TensorView* proto_v = nullptr;
  for (const auto& v : views) {
    const bool is_proto = (v.shape.size() == 4) ||
                          (v.shape.size() == 3 &&
                           (v.shape[0] == post_cfg_.num_mask_coeffs ||
                            v.shape[2] == post_cfg_.num_mask_coeffs) &&
                           v.shape[1] >= post_cfg_.num_mask_coeffs);
    if (is_proto && proto_v == nullptr) {
      proto_v = &v;
    } else if (det_v == nullptr) {
      det_v = &v;
    }
  }
  if (det_v == nullptr || proto_v == nullptr) {
    det_v = &views[0];
    proto_v = &views[1];
  }

  const cv::Mat mask = postprocessYolov8Seg(*det_v, *proto_v, pending.meta, post_cfg_);
  publishMaskAndOverlay(mask, msg->header, pending.rgb_for_overlay);
}
#endif

}  // namespace ventuno_q_segmentation

RCLCPP_COMPONENTS_REGISTER_NODE(ventuno_q_segmentation::SegmentationNode)
