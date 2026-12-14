# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Launch Arduino VENTUNO Q YOLOv8n-seg node (with optional qrb_ros_nn_inference)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, Node
from launch_ros.descriptions import ComposableNode


def generate_launch_description() -> LaunchDescription:
    backend = LaunchConfiguration("backend")
    model_path = LaunchConfiguration("model_path")
    backend_option = LaunchConfiguration("backend_option")
    launch_qrb_inference = LaunchConfiguration("launch_qrb_inference")
    input_image_topic = LaunchConfiguration("input_image_topic")
    relay_image_topic = LaunchConfiguration("relay_image_topic")
    output_mask_topic = LaunchConfiguration("output_mask_topic")
    qos_profile = LaunchConfiguration("qos_profile")
    use_sim_time = LaunchConfiguration("use_sim_time")

    qrb_container = ComposableNodeContainer(
        name="qrb_nn_inference_container",
        namespace="",
        package="rclcpp_components",
        executable="component_container",
        condition=IfCondition(launch_qrb_inference),
        composable_node_descriptions=[
            ComposableNode(
                package="qrb_ros_nn_inference",
                plugin="qrb_ros::nn_inference::QrbRosInferenceNode",
                name="qrb_ros_nn_inference",
                parameters=[{
                    "model_path": model_path,
                    "backend_option": backend_option,
                    "use_sim_time": use_sim_time,
                }],
            ),
        ],
        output="screen",
    )

    seg_node = Node(
        package="ventuno_q_segmentation",
        executable="segmentation_node",
        name="ventuno_q_segmentation_node",
        output="screen",
        parameters=[{
            "backend": backend,
            "model_path": model_path,
            "input_image_topic": input_image_topic,
            "relay_image_topic": relay_image_topic,
            "output_mask_topic": output_mask_topic,
            "qos_profile": qos_profile,
            "target_classes": ["person"],
            "input_size": 640,
            "input_layout": "NHWC",
            "input_dtype": "float32",
            "use_sim_time": use_sim_time,
        }],
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "backend",
            default_value="qrb_ros",
            description="Inference backend: qrb_ros | onnx | passthrough_empty",
        ),
        DeclareLaunchArgument(
            "model_path",
            default_value="",
            description="Path to yolov8n-seg model (.bin QNN context binary, .tflite, or .onnx).",
        ),
        DeclareLaunchArgument(
            "backend_option",
            default_value="/usr/lib/libQnnHtp.so",
            description="QNN backend shared library path for qrb_ros_nn_inference.",
        ),
        DeclareLaunchArgument(
            "launch_qrb_inference",
            default_value="False",
            description="Launch qrb_ros_nn_inference ComposableNode alongside segmentation_node.",
        ),
        DeclareLaunchArgument(
            "input_image_topic",
            default_value="/front_stereo_camera/left/image_raw",
            description="Input RGB camera topic (matches vkblox Isaac Sim demo by default).",
        ),
        DeclareLaunchArgument(
            "relay_image_topic",
            default_value="",
            description="Optional local RGB relay topic to avoid duplicate LAN subscriptions.",
        ),
        DeclareLaunchArgument(
            "output_mask_topic",
            default_value="/semantic_conversion/front_stereo_camera/semantic_mono8",
            description="Output mono8 mask topic consumed by vkblox_node camera_0/mask/image.",
        ),
        DeclareLaunchArgument(
            "qos_profile",
            default_value="DEFAULT",
            description="QoS reliability: DEFAULT (RELIABLE) or SENSOR_DATA (BEST_EFFORT).",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="True"),
        qrb_container,
        seg_node,
    ])
