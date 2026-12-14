# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""ROS 2 node for Arduino VENTUNO Q YOLOv8n-seg 2D dynamic object segmentation."""

from collections import OrderedDict
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Header

from ventuno_q_segmentation.yolov8_seg_codec import (
    LetterboxMeta,
    postprocess_yolov8_seg,
    preprocess_yolov8_seg,
    render_mask_overlay,
    resolve_target_class_ids,
)

# qrb_ros_tensor_list_msgs/msg/Tensor data_type constants
_QRB_DTYPE_UINT8 = 0
_QRB_DTYPE_INT8 = 1
_QRB_DTYPE_FLOAT32 = 2
_QRB_DTYPE_FLOAT64 = 3

_QRB_TO_NUMPY_DTYPE = {
    _QRB_DTYPE_UINT8: np.uint8,
    _QRB_DTYPE_INT8: np.int8,
    _QRB_DTYPE_FLOAT32: np.float32,
    _QRB_DTYPE_FLOAT64: np.float64,
}


def image_msg_to_rgb(msg: Image) -> np.ndarray:
    """Convert a ROS 2 sensor_msgs/Image into an HxWx3 RGB uint8 numpy array."""
    enc = msg.encoding.lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ("rgb8", "bgr8"):
        img = raw.reshape((msg.height, msg.step))[:, :msg.width * 3].reshape(
            (msg.height, msg.width, 3)
        )
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if enc == "bgr8" else img.copy()

    if enc in ("rgba8", "bgra8"):
        img = raw.reshape((msg.height, msg.step))[:, :msg.width * 4].reshape(
            (msg.height, msg.width, 4)
        )
        code = cv2.COLOR_BGRA2RGB if enc == "bgra8" else cv2.COLOR_RGBA2RGB
        return cv2.cvtColor(img, code)

    raise ValueError(f"Unsupported image encoding for segmentation: '{msg.encoding}'")


def mono8_to_image_msg(mask: np.ndarray, header: Header) -> Image:
    """Wrap an HxW uint8 mask into a ROS 2 mono8 Image preserving the source header."""
    mask_u8 = np.ascontiguousarray(mask, dtype=np.uint8)
    msg = Image()
    msg.header = header
    msg.height = int(mask_u8.shape[0])
    msg.width = int(mask_u8.shape[1])
    msg.encoding = "mono8"
    msg.is_bigendian = 0
    msg.step = int(mask_u8.shape[1])
    msg.data = mask_u8.tobytes()
    return msg


def rgb_to_image_msg(rgb: np.ndarray, header: Header) -> Image:
    """Wrap an HxWx3 RGB uint8 image into a ROS 2 rgb8 Image preserving the source header."""
    rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
    msg = Image()
    msg.header = header
    msg.height = int(rgb_u8.shape[0])
    msg.width = int(rgb_u8.shape[1])
    msg.encoding = "rgb8"
    msg.is_bigendian = 0
    msg.step = int(rgb_u8.shape[1] * 3)
    msg.data = rgb_u8.tobytes()
    return msg


def _stamp_key(header: Header) -> Tuple[int, int]:
    return (int(header.stamp.sec), int(header.stamp.nanosec))


class VentunoQSegmentationNode(Node):
    """YOLOv8n-seg ROS 2 node publishing mono8 dynamic masks compatible with vkblox_node.

    Supported backends:
      - ``qrb_ros``: Offloads inference to Qualcomm ``qrb_ros_nn_inference`` on Hexagon NPU
        via ``qrb_ros_tensor_list_msgs/TensorList``.
      - ``onnx``: Runs local ``onnxruntime`` inference (CPU / QNN EP) inside this node.
      - ``passthrough_empty``: Publishes empty mono8 masks with matching header & resolution
        for model-free pipeline / QoS / sync smoke tests.
    """

    def __init__(self) -> None:
        super().__init__("ventuno_q_segmentation_node")

        self.declare_parameter("backend", "qrb_ros")
        self.declare_parameter("input_image_topic", "/front_stereo_camera/left/image_raw")
        self.declare_parameter("relay_image_topic", "")
        self.declare_parameter("output_mask_topic", "/npu_segmentation/mask")
        self.declare_parameter("debug_overlay_topic", "~/debug_overlay")
        self.declare_parameter("qos_profile", "DEFAULT")
        self.declare_parameter("target_classes", ["person"])
        self.declare_parameter("input_size", 640)
        self.declare_parameter("input_layout", "NHWC")
        self.declare_parameter("input_dtype", "float32")
        self.declare_parameter("conf_threshold", 0.35)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("mask_threshold", 0.5)
        self.declare_parameter("max_detections", 64)
        self.declare_parameter("model_path", "")
        self.declare_parameter("qrb_input_tensor_topic", "qrb_inference_input_tensor")
        self.declare_parameter("qrb_output_tensor_topic", "qrb_inference_output_tensor")
        self.declare_parameter("qrb_input_tensor_name", "images")

        self._backend = str(self.get_parameter("backend").value).strip().lower()
        input_topic = str(self.get_parameter("input_image_topic").value)
        relay_topic = str(self.get_parameter("relay_image_topic").value)
        output_topic = str(self.get_parameter("output_mask_topic").value)
        overlay_topic = str(self.get_parameter("debug_overlay_topic").value)
        qos_name = str(self.get_parameter("qos_profile").value).strip().upper()
        self._target_class_ids = resolve_target_class_ids(
            list(self.get_parameter("target_classes").value)
        )
        self._input_size = int(self.get_parameter("input_size").value)
        self._input_layout = str(self.get_parameter("input_layout").value)
        self._input_dtype = str(self.get_parameter("input_dtype").value)
        self._conf_threshold = float(self.get_parameter("conf_threshold").value)
        self._iou_threshold = float(self.get_parameter("iou_threshold").value)
        self._mask_threshold = float(self.get_parameter("mask_threshold").value)
        self._max_detections = int(self.get_parameter("max_detections").value)
        self._model_path = str(self.get_parameter("model_path").value)

        reliability = (
            ReliabilityPolicy.BEST_EFFORT
            if qos_name == "SENSOR_DATA"
            else ReliabilityPolicy.RELIABLE
        )
        io_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=reliability,
        )

        self._mask_pub = self.create_publisher(Image, output_topic, io_qos)
        self._relay_pub = (
            self.create_publisher(Image, relay_topic, io_qos) if relay_topic else None
        )
        self._overlay_pub = (
            self.create_publisher(Image, overlay_topic, io_qos) if overlay_topic else None
        )

        self._pending_frames: OrderedDict = OrderedDict()
        self._max_pending_frames = 32
        self._tensor_pub = None
        self._tensor_sub = None
        self._tensor_msg_types = None
        self._ort_session = None
        self._ort_input_name = None

        if self._backend == "qrb_ros":
            self._init_qrb_ros_backend(io_qos)
        elif self._backend == "onnx":
            self._init_onnx_backend()
        elif self._backend == "passthrough_empty":
            pass
        else:
            raise ValueError(
                f"Unsupported backend '{self._backend}'. "
                "Expected 'qrb_ros', 'onnx', or 'passthrough_empty'."
            )

        self._image_sub = self.create_subscription(
            Image, input_topic, self._on_image, io_qos
        )

        self.get_logger().info(
            f"Initialized ventuno_q_segmentation_node (backend={self._backend}, "
            f"in={input_topic}, out={output_topic}, qos={qos_name}, "
            f"classes={self._target_class_ids}, size={self._input_size})"
        )

    def _init_qrb_ros_backend(self, qos: QoSProfile) -> None:
        from qrb_ros_tensor_list_msgs.msg import Tensor, TensorList

        self._tensor_msg_types = (Tensor, TensorList)
        qrb_in = str(self.get_parameter("qrb_input_tensor_topic").value)
        qrb_out = str(self.get_parameter("qrb_output_tensor_topic").value)
        self._qrb_input_name = str(self.get_parameter("qrb_input_tensor_name").value)

        self._tensor_pub = self.create_publisher(TensorList, qrb_in, qos)
        self._tensor_sub = self.create_subscription(
            TensorList, qrb_out, self._on_qrb_tensor_list, qos
        )

    def _init_onnx_backend(self) -> None:
        if not self._model_path:
            raise ValueError("Parameter 'model_path' is required when backend='onnx'.")
        import onnxruntime as ort

        available = ort.get_available_providers()
        providers = [p for p in ("QNNExecutionProvider", "CPUExecutionProvider") if p in available]
        self._ort_session = ort.InferenceSession(self._model_path, providers=providers)
        self._ort_input_name = self._ort_session.get_inputs()[0].name
        self.get_logger().info(
            f"Loaded ONNX model '{self._model_path}' with providers={providers}"
        )

    def _publish_mask_and_overlay(
        self,
        mask: np.ndarray,
        header: Header,
        rgb: Optional[np.ndarray] = None,
    ) -> None:
        self._mask_pub.publish(mono8_to_image_msg(mask, header))
        if (
            self._overlay_pub is not None
            and rgb is not None
            and self._overlay_pub.get_subscription_count() > 0
        ):
            self._overlay_pub.publish(rgb_to_image_msg(render_mask_overlay(rgb, mask), header))

    def _on_image(self, msg: Image) -> None:
        if self._relay_pub is not None and self._relay_pub.get_subscription_count() > 0:
            self._relay_pub.publish(msg)

        try:
            rgb = image_msg_to_rgb(msg)
        except ValueError as exc:
            self.get_logger().error(str(exc))
            return

        if self._backend == "passthrough_empty":
            mask = np.zeros((msg.height, msg.width), dtype=np.uint8)
            self._publish_mask_and_overlay(mask, msg.header, rgb)
            return

        tensor, meta = preprocess_yolov8_seg(
            rgb,
            input_size=self._input_size,
            layout=self._input_layout,
            dtype=self._input_dtype,
        )

        if self._backend == "onnx":
            outputs = self._ort_session.run(None, {self._ort_input_name: tensor})
            det_out, proto_out = _select_det_and_proto(outputs)
            mask = postprocess_yolov8_seg(
                det_out,
                proto_out,
                meta,
                target_class_ids=self._target_class_ids,
                conf_threshold=self._conf_threshold,
                iou_threshold=self._iou_threshold,
                mask_threshold=self._mask_threshold,
                max_detections=self._max_detections,
            )
            self._publish_mask_and_overlay(mask, msg.header, rgb)
            return

        # qrb_ros backend: cache geometry metadata and send TensorList to qrb_ros_nn_inference.
        need_overlay = (
            self._overlay_pub is not None and self._overlay_pub.get_subscription_count() > 0
        )
        key = _stamp_key(msg.header)
        self._pending_frames[key] = (meta, rgb if need_overlay else None)
        while len(self._pending_frames) > self._max_pending_frames:
            self._pending_frames.popitem(last=False)

        tensor_cls, tensor_list_cls = self._tensor_msg_types
        t_msg = tensor_cls()
        t_msg.name = self._qrb_input_name
        t_msg.data_type = _QRB_DTYPE_FLOAT32 if tensor.dtype == np.float32 else _QRB_DTYPE_UINT8
        t_msg.shape = [int(d) for d in tensor.shape]
        t_msg.data = tensor.tobytes()

        tl_msg = tensor_list_cls()
        tl_msg.header = msg.header
        tl_msg.tensor_list = [t_msg]
        self._tensor_pub.publish(tl_msg)

    def _on_qrb_tensor_list(self, msg) -> None:
        key = _stamp_key(msg.header)
        cached = self._pending_frames.pop(key, None)
        if cached is None:
            if not self._pending_frames:
                return
            _, cached = self._pending_frames.popitem(last=False)

        meta, rgb = cached
        arrays = []
        for t in msg.tensor_list:
            np_dtype = _QRB_TO_NUMPY_DTYPE.get(int(t.data_type))
            if np_dtype is None:
                self.get_logger().error(f"Unsupported qrb Tensor data_type={t.data_type}")
                return
            arr = np.frombuffer(bytes(t.data), dtype=np_dtype).reshape(
                tuple(int(d) for d in t.shape)
            )
            arrays.append(arr)

        if len(arrays) < 2:
            self.get_logger().error(
                f"Expected 2 YOLOv8-seg output tensors (det, protos), got {len(arrays)}"
            )
            return

        det_out, proto_out = _select_det_and_proto(arrays)
        mask = postprocess_yolov8_seg(
            det_out,
            proto_out,
            meta,
            target_class_ids=self._target_class_ids,
            conf_threshold=self._conf_threshold,
            iou_threshold=self._iou_threshold,
            mask_threshold=self._mask_threshold,
            max_detections=self._max_detections,
        )
        self._publish_mask_and_overlay(mask, msg.header, rgb)


def _select_det_and_proto(outputs) -> Tuple[np.ndarray, np.ndarray]:
    """Identify detection (2D/3D) and mask prototype (3D/4D) tensors from model outputs."""
    det_out = None
    proto_out = None
    for arr in outputs:
        ndim = arr.ndim
        if ndim == 4 or (ndim == 3 and 32 in (arr.shape[0], arr.shape[2]) and arr.shape[1] >= 32):
            if proto_out is None:
                proto_out = arr
                continue
        if det_out is None:
            det_out = arr
    if det_out is None or proto_out is None:
        return outputs[0], outputs[1]
    return det_out, proto_out


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VentunoQSegmentationNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
