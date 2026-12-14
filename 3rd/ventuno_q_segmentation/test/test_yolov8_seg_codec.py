# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Unit tests for YOLOv8n-seg codec and VentunoQSegmentationNode."""

import numpy as np
import pytest

from ventuno_q_segmentation.yolov8_seg_codec import (
    postprocess_yolov8_seg,
    preprocess_yolov8_seg,
    render_mask_overlay,
    resolve_target_class_ids,
)


def test_resolve_target_class_ids() -> None:
    assert resolve_target_class_ids(["person"]) == (0,)
    assert resolve_target_class_ids(["person", "car", 0, "2"]) == (0, 2)
    with pytest.raises(ValueError):
        resolve_target_class_ids(["nonexistent_class"])


def test_preprocess_letterbox_640x400_nhwc_and_nchw() -> None:
    # Isaac Sim front_stereo_camera resolution: 640x400
    rgb = np.full((400, 640, 3), 255, dtype=np.uint8)
    tensor_nhwc, meta = preprocess_yolov8_seg(rgb, input_size=640, layout="NHWC", dtype="float32")
    assert tensor_nhwc.shape == (1, 640, 640, 3)
    assert tensor_nhwc.dtype == np.float32
    assert meta.orig_h == 400 and meta.orig_w == 640
    assert meta.pad_x == 0 and meta.pad_y == 120
    assert meta.scale == pytest.approx(1.0)
    # Top letterbox padding must equal 114/255, center content must equal 1.0
    assert tensor_nhwc[0, 10, 320, 0] == pytest.approx(114.0 / 255.0, abs=1e-4)
    assert tensor_nhwc[0, 320, 320, 0] == pytest.approx(1.0, abs=1e-4)

    tensor_nchw, _ = preprocess_yolov8_seg(rgb, input_size=640, layout="NCHW", dtype="uint8")
    assert tensor_nchw.shape == (1, 3, 640, 640)
    assert tensor_nchw.dtype == np.uint8
    assert tensor_nchw[0, 0, 320, 320] == 255


def _make_synthetic_yolov8_outputs(
    box_xywh=(320.0, 320.0, 160.0, 160.0),
    class_id=0,
    score=0.92,
    transposed=False,
):
    det = np.zeros((1, 116, 8400), dtype=np.float32)
    det[0, 0:4, 0] = box_xywh
    det[0, 4 + class_id, 0] = score
    det[0, 84, 0] = 6.0  # strong positive weight on proto channel 0

    protos = np.full((1, 32, 160, 160), -6.0, dtype=np.float32)
    protos[0, 0, :, :] = 6.0  # channel 0 active everywhere inside cropped box

    if transposed:
        det = np.transpose(det, (0, 2, 1))
        protos = np.transpose(protos, (0, 2, 3, 1))
    return det, protos


@pytest.mark.parametrize("transposed", [False, True])
def test_postprocess_person_mask_unletterbox_640x400(transposed: bool) -> None:
    rgb = np.zeros((400, 640, 3), dtype=np.uint8)
    _, meta = preprocess_yolov8_seg(rgb, input_size=640)
    # Center of 640x640 letterbox (pad_y=120) maps to (x=320, y=200) in 640x400 image.
    det, protos = _make_synthetic_yolov8_outputs(
        box_xywh=(320.0, 320.0, 160.0, 160.0),
        class_id=0,
        score=0.9,
        transposed=transposed,
    )
    mask = postprocess_yolov8_seg(det, protos, meta, target_class_ids=(0,))
    assert mask.shape == (400, 640)
    assert mask.dtype == np.uint8
    assert mask[200, 320] == 255
    assert mask[10, 10] == 0
    assert mask[390, 630] == 0


def test_postprocess_filters_non_target_class() -> None:
    rgb = np.zeros((400, 640, 3), dtype=np.uint8)
    _, meta = preprocess_yolov8_seg(rgb, input_size=640)
    # Class 56 is 'chair' — must be ignored when target_class_ids=(0,) ('person').
    det, protos = _make_synthetic_yolov8_outputs(class_id=56, score=0.95)
    mask = postprocess_yolov8_seg(det, protos, meta, target_class_ids=(0,))
    assert mask.shape == (400, 640)
    assert not np.any(mask)


def test_render_mask_overlay() -> None:
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 255
    out = render_mask_overlay(rgb, mask)
    assert out.shape == rgb.shape
    assert out[15, 15, 0] > 100
    assert out[0, 0, 0] == 0


def test_ros2_node_passthrough_preserves_header_and_resolution() -> None:
    import rclpy
    from sensor_msgs.msg import Image
    from std_msgs.msg import Header

    from ventuno_q_segmentation.segmentation_node import (
        VentunoQSegmentationNode,
        rgb_to_image_msg,
    )

    rclpy.init(
        args=[
            "--ros-args",
            "-p", "backend:=passthrough_empty",
            "-p", "input_image_topic:=/test/rgb",
            "-p", "output_mask_topic:=/test/mask",
            "-p", "debug_overlay_topic:=''",
        ]
    )
    try:
        seg = VentunoQSegmentationNode()
        probe = rclpy.create_node("test_seg_probe")
        received = []
        probe.create_subscription(Image, "/test/mask", received.append, 10)
        pub = probe.create_publisher(Image, "/test/rgb", 10)

        hdr = Header()
        hdr.stamp.sec = 123
        hdr.stamp.nanosec = 456789
        hdr.frame_id = "front_stereo_camera_left_optical"
        img_msg = rgb_to_image_msg(np.zeros((400, 640, 3), dtype=np.uint8), hdr)

        for _ in range(15):
            pub.publish(img_msg)
            rclpy.spin_once(seg, timeout_sec=0.05)
            rclpy.spin_once(probe, timeout_sec=0.05)
            if received:
                break

        assert len(received) >= 1
        out = received[0]
        assert out.width == 640 and out.height == 400
        assert out.encoding == "mono8"
        assert out.step == 640
        assert out.header.stamp.sec == 123
        assert out.header.stamp.nanosec == 456789
        assert out.header.frame_id == "front_stereo_camera_left_optical"

        probe.destroy_node()
        seg.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
