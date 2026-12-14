// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 void (voidrobot)

#include "ventuno_q_segmentation/segmentation_node.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#if VKBLOX_HAS_TFLITE_QNN
#include <QNN/TFLiteDelegate/QnnTFLiteDelegate.h>
#include <tensorflow/lite/c/c_api.h>
#endif

namespace ventuno_q_segmentation {
namespace {

constexpr int32_t kQrbDtypeUint8 = 0;
constexpr int32_t kQrbDtypeInt8 = 1;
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
  const auto dtype_str = toLower(this->declare_parameter<std::string>("input_dtype", "uint8"));
  const auto model_path = this->declare_parameter<std::string>("model_path", "");
  input_layout_ = (layout_str == "nchw") ? InputLayout::kNCHW : InputLayout::kNHWC;
  input_dtype_ = (dtype_str == "float32") ? InputDtype::kFloat32 : InputDtype::kUint8;

  // Default EdgeFirst yolov8n-seg-int8.tflite quantization params (overridden dynamically if model_path is a .tflite)
  quant_by_index_ = {
      {0.03351554f, -120},  // protos [1,160,160,32]
      {0.00407031f, -126},  // boxes  [1,4,8400]
      {0.00390625f, -128},  // scores [1,80,8400]
      {0.02754275f, 39},    // coeffs [1,32,8400]
  };
  if (!model_path.empty()) {
    loadTfliteQuantParams(model_path);
  }

  post_cfg_.target_class_ids = resolveTargetClassIds(target_classes);
  post_cfg_.conf_threshold =
      static_cast<float>(this->declare_parameter<double>("conf_threshold", 0.35));
  post_cfg_.iou_threshold =
      static_cast<float>(this->declare_parameter<double>("iou_threshold", 0.45));
  post_cfg_.mask_threshold =
      static_cast<float>(this->declare_parameter<double>("mask_threshold", 0.5));
  post_cfg_.max_detections = this->declare_parameter<int>("max_detections", 64);
  mask_dilation_px_ = std::max(0, static_cast<int>(this->declare_parameter<int>("mask_dilation_px", 4)));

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

  if (backend_ == "tflite_qnn") {
#if VKBLOX_HAS_TFLITE_QNN
    initTfliteQnnBackend(model_path);
#else
    RCLCPP_WARN(
        this->get_logger(),
        "TFLite QNN delegate not found at compile time; falling back to passthrough_empty");
    backend_ = "passthrough_empty";
#endif
  } else if (backend_ == "qrb_ros") {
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
        "Unsupported backend '" + backend_ +
        "'. Expected 'tflite_qnn', 'qrb_ros', or 'passthrough_empty'.");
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

SegmentationNode::~SegmentationNode() {
#if VKBLOX_HAS_TFLITE_QNN
  cleanupTfliteQnnBackend();
#endif
}

void SegmentationNode::publishMaskAndOverlay(
    const cv::Mat& mask,
    const std_msgs::msg::Header& header,
    const cv::Mat& rgb_for_overlay) {
  cv::Mat out_mask = mask;
  if (mask_dilation_px_ > 0 && cv::countNonZero(mask) > 0) {
    const int k = 2 * mask_dilation_px_ + 1;
    static const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
    cv::dilate(mask, out_mask, kernel);
  }
  mask_pub_->publish(mono8ToImageMsg(out_mask, header));
  if (overlay_pub_ && !rgb_for_overlay.empty() && overlay_pub_->get_subscription_count() > 0U) {
    overlay_pub_->publish(rgbToImageMsg(renderMaskOverlay(rgb_for_overlay, out_mask), header));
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

  if (backend_ == "tflite_qnn") {
#if VKBLOX_HAS_TFLITE_QNN
    {
      std::lock_guard<std::mutex> lock(worker_mutex_);
      latest_frame_.rgb = std::move(rgb);
      latest_frame_.header = header;
      latest_frame_.need_overlay = need_overlay;
      latest_frame_.valid = true;
    }
    worker_cv_.notify_one();
#endif
    return;
  }

#if VKBLOX_HAS_QRB_TENSOR_MSGS
  // Wait until qrb_ros_nn_inference is subscribed so initial frames are never lost
  if (!tensor_pub_ || tensor_pub_->get_subscription_count() == 0U) {
    return;
  }

  // Prevent NPU queue buildup with a 1.0s watchdog timeout so a dropped reply never deadlocks
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  int64_t prev_ns = inference_sent_ns_.load(std::memory_order_relaxed);
  constexpr int64_t kInFlightTimeoutNs = 1000000000LL;  // 1.0 s
  if (prev_ns != 0 && (now_ns - prev_ns) < kInFlightTimeoutNs) {
    return;
  }
  if (!inference_sent_ns_.compare_exchange_strong(prev_ns, now_ns)) {
    return;
  }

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

void SegmentationNode::loadTfliteQuantParams(const std::string& model_path) {
  if (model_path.size() < 7 || model_path.substr(model_path.size() - 7) != ".tflite") {
    return;
  }
  void* handle = dlopen("libtensorflowlite_c.so.2", RTLD_LAZY);
  if (!handle) {
    return;
  }
  struct TfLiteQuant {
    float scale;
    int32_t zero_point;
  };
  using CreateModelFn = void* (*)(const char*);
  using DeleteModelFn = void (*)(void*);
  using CreateOptsFn = void* (*)();
  using DeleteOptsFn = void (*)(void*);
  using CreateInterpFn = void* (*)(void*, void*);
  using DeleteInterpFn = void (*)(void*);
  using GetCountFn = int32_t (*)(void*);
  using GetTensorFn = void* (*)(void*, int32_t);
  using GetNameFn = const char* (*)(void*);
  using GetQuantFn = TfLiteQuant (*)(void*);

  auto create_model = reinterpret_cast<CreateModelFn>(dlsym(handle, "TfLiteModelCreateFromFile"));
  auto delete_model = reinterpret_cast<DeleteModelFn>(dlsym(handle, "TfLiteModelDelete"));
  auto create_opts = reinterpret_cast<CreateOptsFn>(dlsym(handle, "TfLiteInterpreterOptionsCreate"));
  auto delete_opts = reinterpret_cast<DeleteOptsFn>(dlsym(handle, "TfLiteInterpreterOptionsDelete"));
  auto create_interp = reinterpret_cast<CreateInterpFn>(dlsym(handle, "TfLiteInterpreterCreate"));
  auto delete_interp = reinterpret_cast<DeleteInterpFn>(dlsym(handle, "TfLiteInterpreterDelete"));
  auto get_cnt = reinterpret_cast<GetCountFn>(dlsym(handle, "TfLiteInterpreterGetOutputTensorCount"));
  auto get_t = reinterpret_cast<GetTensorFn>(dlsym(handle, "TfLiteInterpreterGetOutputTensor"));
  auto get_name = reinterpret_cast<GetNameFn>(dlsym(handle, "TfLiteTensorName"));
  auto get_q = reinterpret_cast<GetQuantFn>(dlsym(handle, "TfLiteTensorQuantizationParams"));

  if (!create_model || !create_opts || !create_interp || !get_cnt || !get_t || !get_q) {
    dlclose(handle);
    return;
  }
  void* model = create_model(model_path.c_str());
  void* opts = create_opts();
  void* interp = model ? create_interp(model, opts) : nullptr;
  if (interp) {
    const int32_t n = get_cnt(interp);
    quant_by_index_.clear();
    quant_by_name_.clear();
    for (int32_t i = 0; i < n; ++i) {
      void* t = get_t(interp, i);
      const TfLiteQuant q = get_q(t);
      QuantParam qp{q.scale > 0.0f ? q.scale : 1.0f, q.zero_point};
      quant_by_index_.push_back(qp);
      if (get_name && get_name(t)) {
        quant_by_name_[get_name(t)] = qp;
      }
    }
    RCLCPP_INFO(
        this->get_logger(), "Loaded %d TFLite output quantization params from '%s'",
        n, model_path.c_str());
    if (delete_interp) delete_interp(interp);
  }
  if (opts && delete_opts) delete_opts(opts);
  if (model && delete_model) delete_model(model);
  dlclose(handle);
}

#if VKBLOX_HAS_QRB_TENSOR_MSGS
void SegmentationNode::onQrbTensorList(qrb_ros_tensor_list_msgs::msg::TensorList::UniquePtr msg) {
  inference_sent_ns_.store(0, std::memory_order_relaxed);
  if (!msg || msg->tensor_list.size() < 2U) {
    RCLCPP_ERROR_THROTTLE(
        this->get_logger(), *this->get_clock(), 2000,
        "Expected >= 2 YOLOv8-seg output tensors, got %zu",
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

  // Dequantize int8/uint8 tensors to float32 when needed
  std::vector<std::vector<float>> owned_floats(msg->tensor_list.size());
  std::vector<TensorView> views;
  views.reserve(msg->tensor_list.size());

  for (size_t idx = 0; idx < msg->tensor_list.size(); ++idx) {
    const auto& t = msg->tensor_list[idx];
    TensorView v;
    v.shape.reserve(t.shape.size());
    size_t elems = 1U;
    for (uint32_t d : t.shape) {
      v.shape.push_back(static_cast<int>(d));
      elems *= static_cast<size_t>(d);
    }

    if (t.data_type == kQrbDtypeFloat32) {
      v.data = reinterpret_cast<const float*>(t.data.data());
    } else if (t.data_type == kQrbDtypeInt8 || t.data_type == kQrbDtypeUint8) {
      QuantParam qp{1.0f, 0};
      auto it_q = quant_by_name_.find(t.name);
      if (it_q != quant_by_name_.end()) {
        qp = it_q->second;
      } else if (idx < quant_by_index_.size()) {
        qp = quant_by_index_[idx];
      }
      auto& buf = owned_floats[idx];
      buf.resize(elems);
      if (t.data_type == kQrbDtypeInt8) {
        const auto* src = reinterpret_cast<const int8_t*>(t.data.data());
        for (size_t i = 0; i < elems; ++i) {
          buf[i] = (static_cast<float>(src[i]) - static_cast<float>(qp.zero_point)) * qp.scale;
        }
      } else {
        const uint8_t* src = t.data.data();
        for (size_t i = 0; i < elems; ++i) {
          buf[i] = (static_cast<float>(src[i]) - static_cast<float>(qp.zero_point)) * qp.scale;
        }
      }
      v.data = buf.data();
    } else {
      RCLCPP_ERROR_THROTTLE(
          this->get_logger(), *this->get_clock(), 2000,
          "Unsupported QRB output tensor data_type=%d", t.data_type);
      return;
    }
    views.push_back(std::move(v));
  }

  // Case A: 4-tensor split YOLOv8-seg output (boxes [1,4,N], scores [1,80,N], coeffs [1,32,N], protos [1,160,160,32])
  std::vector<float> combined_det;
  TensorView det_view;
  const TensorView* det_v = nullptr;
  const TensorView* proto_v = nullptr;

  if (views.size() == 4U) {
    const TensorView* boxes_v = nullptr;
    const TensorView* scores_v = nullptr;
    const TensorView* coeffs_v = nullptr;
    for (const auto& v : views) {
      if (v.shape.size() == 4) {
        proto_v = &v;
      } else if (v.shape.size() == 3 && v.shape[0] == 1) {
        if (v.shape[1] == 4) {
          boxes_v = &v;
        } else if (v.shape[1] == post_cfg_.num_classes) {
          scores_v = &v;
        } else if (v.shape[1] == post_cfg_.num_mask_coeffs) {
          coeffs_v = &v;
        }
      }
    }
    if (proto_v && boxes_v && scores_v && coeffs_v) {
      const int anchors = boxes_v->shape[2];
      const int total_ch = 4 + post_cfg_.num_classes + post_cfg_.num_mask_coeffs;
      combined_det.resize(static_cast<size_t>(total_ch) * static_cast<size_t>(anchors));
      std::memcpy(combined_det.data(), boxes_v->data, 4U * anchors * sizeof(float));
      std::memcpy(
          combined_det.data() + 4U * anchors, scores_v->data,
          static_cast<size_t>(post_cfg_.num_classes) * anchors * sizeof(float));
      std::memcpy(
          combined_det.data() + static_cast<size_t>(4 + post_cfg_.num_classes) * anchors,
          coeffs_v->data,
          static_cast<size_t>(post_cfg_.num_mask_coeffs) * anchors * sizeof(float));
      det_view = TensorView{combined_det.data(), {1, total_ch, anchors}};
      det_v = &det_view;
    }
  }

  // Case B: Standard 2-tensor YOLOv8-seg output (det [1,116,N], protos [1,32,160,160])
  if (det_v == nullptr || proto_v == nullptr) {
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
  }
  if (det_v == nullptr || proto_v == nullptr) {
    det_v = &views[0];
    proto_v = &views[1];
  }

  const cv::Mat mask = postprocessYolov8Seg(*det_v, *proto_v, pending.meta, post_cfg_);
  publishMaskAndOverlay(mask, msg->header, pending.rgb_for_overlay);
}
#endif

#if VKBLOX_HAS_TFLITE_QNN
void SegmentationNode::initTfliteQnnBackend(const std::string& model_path) {
  if (model_path.empty()) {
    throw std::invalid_argument("Parameter 'model_path' is required for backend='tflite_qnn'");
  }
  TfLiteModel* model = TfLiteModelCreateFromFile(model_path.c_str());
  if (!model) {
    throw std::runtime_error("Failed to load TFLite model: " + model_path);
  }
  tflite_model_ = model;

  const std::string cache_dir = "/tmp/vkblox_qnn_cache";
  std::error_code ec;
  std::filesystem::create_directories(cache_dir, ec);

  TfLiteQnnDelegateOptions qnn_opts = TfLiteQnnDelegateOptionsDefault();
  qnn_opts.backend_type = kHtpBackend;
  qnn_opts.htp_options.performance_mode = kHtpSustainedHighPerformance;
  qnn_opts.cache_dir = cache_dir.c_str();
  qnn_opts.model_token = "yolov8n_seg_int8";

  TfLiteDelegate* delegate = TfLiteQnnDelegateCreate(&qnn_opts);
  if (!delegate) {
    cleanupTfliteQnnBackend();
    throw std::runtime_error("TfLiteQnnDelegateCreate(kHtpBackend) failed");
  }
  tflite_delegate_ = delegate;

  TfLiteInterpreterOptions* opts = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(opts, 2);
  // Register QNN HTP delegate BEFORE interpreter creation so it claims the graph ahead of XNNPACK!
  TfLiteInterpreterOptionsAddDelegate(opts, delegate);
  tflite_options_ = opts;

  TfLiteInterpreter* interp = TfLiteInterpreterCreate(model, opts);
  if (!interp || TfLiteInterpreterAllocateTensors(interp) != kTfLiteOk) {
    if (interp) {
      TfLiteInterpreterDelete(interp);
    }
    cleanupTfliteQnnBackend();
    throw std::runtime_error("TfLiteInterpreterCreate/AllocateTensors failed for " + model_path);
  }
  tflite_interpreter_ = interp;

  const int32_t out_cnt = TfLiteInterpreterGetOutputTensorCount(interp);
  RCLCPP_INFO(
      this->get_logger(),
      "Direct TFLite+QNN HTP NPU initialized: model='%s' outputs=%d (XNNPACK bypassed)",
      model_path.c_str(), out_cnt);

  stop_worker_.store(false);
  worker_thread_ = std::thread(&SegmentationNode::tfliteWorkerLoop, this);
}

void SegmentationNode::cleanupTfliteQnnBackend() {
  stop_worker_.store(true);
  worker_cv_.notify_all();
  if (worker_thread_.joinable()) {
    worker_thread_.join();
  }
  if (tflite_interpreter_) {
    TfLiteInterpreterDelete(static_cast<TfLiteInterpreter*>(tflite_interpreter_));
    tflite_interpreter_ = nullptr;
  }
  if (tflite_options_) {
    TfLiteInterpreterOptionsDelete(static_cast<TfLiteInterpreterOptions*>(tflite_options_));
    tflite_options_ = nullptr;
  }
  if (tflite_delegate_) {
    TfLiteQnnDelegateDelete(static_cast<TfLiteDelegate*>(tflite_delegate_));
    tflite_delegate_ = nullptr;
  }
  if (tflite_model_) {
    TfLiteModelDelete(static_cast<TfLiteModel*>(tflite_model_));
    tflite_model_ = nullptr;
  }
}

void SegmentationNode::tfliteWorkerLoop() {
  auto* interp = static_cast<TfLiteInterpreter*>(tflite_interpreter_);
  TfLiteTensor* in_tensor = TfLiteInterpreterGetInputTensor(interp, 0);
  const TfLiteType in_type = TfLiteTensorType(in_tensor);
  const InputDtype run_dtype =
      (in_type == kTfLiteFloat32) ? InputDtype::kFloat32 : InputDtype::kUint8;
  const int32_t out_cnt = TfLiteInterpreterGetOutputTensorCount(interp);

  std::vector<uint8_t> in_bytes;
  std::vector<uint32_t> in_shape;
  std::vector<std::vector<float>> owned_floats(static_cast<size_t>(out_cnt));
  std::vector<float> combined_det;

  double sum_invoke_ms = 0.0;
  double sum_post_ms = 0.0;
  int prof_frames = 0;
  auto last_log = std::chrono::steady_clock::now();

  while (!stop_worker_.load()) {
    LatestFrame frame;
    {
      std::unique_lock<std::mutex> lock(worker_mutex_);
      worker_cv_.wait(lock, [this]() { return stop_worker_.load() || latest_frame_.valid; });
      if (stop_worker_.load()) {
        break;
      }
      frame = std::move(latest_frame_);
      latest_frame_.valid = false;
    }

    const LetterboxMeta meta = preprocessYolov8Seg(
        frame.rgb, input_size_, InputLayout::kNHWC, run_dtype, in_bytes, in_shape);
    if (TfLiteTensorCopyFromBuffer(in_tensor, in_bytes.data(), in_bytes.size()) != kTfLiteOk) {
      continue;
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (TfLiteInterpreterInvoke(interp) != kTfLiteOk) {
      RCLCPP_ERROR_THROTTLE(
          this->get_logger(), *this->get_clock(), 2000, "TfLiteInterpreterInvoke failed");
      continue;
    }
    const auto t1 = std::chrono::steady_clock::now();

    std::vector<TensorView> views;
    views.reserve(static_cast<size_t>(out_cnt));
    for (int32_t i = 0; i < out_cnt; ++i) {
      const TfLiteTensor* ot = TfLiteInterpreterGetOutputTensor(interp, i);
      const int32_t ndims = TfLiteTensorNumDims(ot);
      TensorView v;
      size_t elems = 1U;
      v.shape.reserve(static_cast<size_t>(ndims));
      for (int32_t d = 0; d < ndims; ++d) {
        const int32_t dim = TfLiteTensorDim(ot, d);
        v.shape.push_back(dim);
        elems *= static_cast<size_t>(dim);
      }

      const TfLiteType otype = TfLiteTensorType(ot);
      const void* raw = TfLiteTensorData(ot);
      if (otype == kTfLiteFloat32) {
        v.data = static_cast<const float*>(raw);
      } else {
        const TfLiteQuantizationParams qp = TfLiteTensorQuantizationParams(ot);
        const float scale = (qp.scale > 0.0f) ? qp.scale : 1.0f;
        const float zp = static_cast<float>(qp.zero_point);
        auto& buf = owned_floats[static_cast<size_t>(i)];
        buf.resize(elems);
        if (otype == kTfLiteInt8) {
          const auto* src = static_cast<const int8_t*>(raw);
          for (size_t k = 0; k < elems; ++k) {
            buf[k] = (static_cast<float>(src[k]) - zp) * scale;
          }
        } else {
          const auto* src = static_cast<const uint8_t*>(raw);
          for (size_t k = 0; k < elems; ++k) {
            buf[k] = (static_cast<float>(src[k]) - zp) * scale;
          }
        }
        v.data = buf.data();
      }
      views.push_back(std::move(v));
    }

    TensorView det_view;
    const TensorView* det_v = nullptr;
    const TensorView* proto_v = nullptr;
    if (views.size() == 4U) {
      const TensorView* boxes_v = nullptr;
      const TensorView* scores_v = nullptr;
      const TensorView* coeffs_v = nullptr;
      for (const auto& v : views) {
        if (v.shape.size() == 4) {
          proto_v = &v;
        } else if (v.shape.size() == 3 && v.shape[0] == 1) {
          if (v.shape[1] == 4) {
            boxes_v = &v;
          } else if (v.shape[1] == post_cfg_.num_classes) {
            scores_v = &v;
          } else if (v.shape[1] == post_cfg_.num_mask_coeffs) {
            coeffs_v = &v;
          }
        }
      }
      if (proto_v && boxes_v && scores_v && coeffs_v) {
        const int anchors = boxes_v->shape[2];
        const int total_ch = 4 + post_cfg_.num_classes + post_cfg_.num_mask_coeffs;
        combined_det.resize(static_cast<size_t>(total_ch) * static_cast<size_t>(anchors));
        std::memcpy(combined_det.data(), boxes_v->data, 4U * anchors * sizeof(float));
        std::memcpy(
            combined_det.data() + 4U * anchors, scores_v->data,
            static_cast<size_t>(post_cfg_.num_classes) * anchors * sizeof(float));
        std::memcpy(
            combined_det.data() + static_cast<size_t>(4 + post_cfg_.num_classes) * anchors,
            coeffs_v->data,
            static_cast<size_t>(post_cfg_.num_mask_coeffs) * anchors * sizeof(float));
        det_view = TensorView{combined_det.data(), {1, total_ch, anchors}};
        det_v = &det_view;
      }
    }
    if (det_v == nullptr || proto_v == nullptr) {
      det_v = &views[0];
      proto_v = &views[1];
    }

    const cv::Mat mask = postprocessYolov8Seg(*det_v, *proto_v, meta, post_cfg_);
    const auto t2 = std::chrono::steady_clock::now();
    publishMaskAndOverlay(mask, frame.header, frame.need_overlay ? frame.rgb : cv::Mat());

    sum_invoke_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    sum_post_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
    ++prof_frames;
    if (std::chrono::duration<double>(t2 - last_log).count() >= 5.0 && prof_frames > 0) {
      const double avg_inv = sum_invoke_ms / prof_frames;
      const double avg_post = sum_post_ms / prof_frames;
      RCLCPP_INFO(
          this->get_logger(),
          "[NPU perf] invoke=%.2f ms, post=%.2f ms, total=%.2f ms (%.1f FPS, n=%d)",
          avg_inv, avg_post, avg_inv + avg_post, 1000.0 / (avg_inv + avg_post), prof_frames);
      sum_invoke_ms = 0.0;
      sum_post_ms = 0.0;
      prof_frames = 0;
      last_log = t2;
    }
  }
}
#endif

}  // namespace ventuno_q_segmentation

RCLCPP_COMPONENTS_REGISTER_NODE(ventuno_q_segmentation::SegmentationNode)
