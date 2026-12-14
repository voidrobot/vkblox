# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Full onboard autonomous navigation stack for Arduino VENTUNO Q.

Runs all C++ robotics nodes inside a single multi-threaded ComposableNodeContainer
with intra-process zero-copy communication enabled:
  - vkblox::ros::VkbloxNode (Adreno A623 Vulkan 3D TSDF/ESDF/Mesh)
  - Nav2 + vkblox_nav2 (Controller, Smoother, Planner, Behaviors, BT Navigator,
    Waypoint Follower, Velocity Smoother, Lifecycle Manager)
  - Optional qrb_ros::nn_inference::QrbRosInferenceNode (Hexagon NPU)

Python ventuno_q_segmentation (RGB relay + YOLOv8n-seg pre/post-processing) and
RViz2 (vkblox_rviz_plugin) run alongside the container. Host PC runs only
Isaac Sim 6.2.0 with native ROS 2 DDS (no host ROS container).
"""

import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import ComposableNodeContainer, LoadComposableNodes, Node, SetParameter
from launch_ros.descriptions import ComposableNode
from launch_ros.parameter_descriptions import ParameterFile, ParameterValue


def generate_launch_description() -> LaunchDescription:
    global_frame = LaunchConfiguration("global_frame")
    voxel_size = LaunchConfiguration("voxel_size")
    mapping_type = LaunchConfiguration("mapping_type")
    max_blocks = LaunchConfiguration("max_blocks")
    decay_radius_m = LaunchConfiguration("decay_radius_m")
    use_sim_time = LaunchConfiguration("use_sim_time")

    navigation = LaunchConfiguration("navigation")
    rviz = LaunchConfiguration("rviz")
    enable_segmentation = LaunchConfiguration("enable_segmentation")
    seg_backend = LaunchConfiguration("seg_backend")
    seg_model_path = LaunchConfiguration("seg_model_path")
    seg_backend_option = LaunchConfiguration("seg_backend_option")
    launch_qrb_inference = LaunchConfiguration("launch_qrb_inference")
    input_image_topic = LaunchConfiguration("input_image_topic")
    mask_topic = LaunchConfiguration("mask_topic")

    vkblox_examples_dir = get_package_share_directory("vkblox_examples")

    base_nav_params = os.path.join(vkblox_examples_dir, "config", "carter_nav2.yaml")
    helper_spec = importlib.util.spec_from_file_location(
        "_nav2_params", os.path.join(vkblox_examples_dir, "launch", "_nav2_params.py")
    )
    helper_mod = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper_mod)

    base_rviz_config = os.path.join(vkblox_examples_dir, "rviz", "isaac_sim_warehouse.rviz")
    nav_params_path = helper_mod.build_nav2_params_file(base_nav_params, "vkblox")
    local_rgb_topic = "/ventuno_q/camera/image_raw"
    rviz_config_path = helper_mod.build_rviz_config_file(
        base_rviz_config, "vkblox", rgb_image_topic=local_rgb_topic
    )

    perception_container_name = "vkblox_perception_container"
    nav2_container_name = "vkblox_nav2_container"
    ipc_extra = [{"use_intra_process_comms": True}]
    nav_param_file = ParameterFile(nav_params_path, allow_substs=True)

    # Perception container: zero-copy intra-process RGB relay, QRB NPU TensorList, and mono8 mask
    perception_container = ComposableNodeContainer(
        name=perception_container_name,
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        output="screen",
        composable_node_descriptions=[
            ComposableNode(
                package="vkblox_ros",
                plugin="vkblox::ros::VkbloxNode",
                name="vkblox_node",
                parameters=[{
                    "global_frame": global_frame,
                    "voxel_size": voxel_size,
                    "mapping_type": mapping_type,
                    "max_blocks": ParameterValue(max_blocks, value_type=int),
                    "max_integration_distance_m": 5.0,
                    "decay_radius_m": ParameterValue(decay_radius_m, value_type=float),
                    "input_qos": "SENSOR_DATA",
                    "esdf_mode": "2d",
                    "esdf_slice_min_height": 0.25,
                    "esdf_slice_max_height": 0.65,
                    "esdf_slice_height": 0.25,
                    "integrate_color_rate_hz": 5.0,
                    "update_esdf_rate_hz": 10.0,
                    "update_mesh_rate_hz": 5.0,
                    "use_sim_time": use_sim_time,
                }],
                remappings=[
                    ("camera_0/depth/image", "/front_stereo_camera/depth/ground_truth"),
                    ("camera_0/depth/camera_info", "/front_stereo_camera/left/camera_info"),
                    ("camera_0/color/image", local_rgb_topic),
                    ("camera_0/mask/image", mask_topic),
                ],
                extra_arguments=ipc_extra,
            ),
        ],
    )

    # Dedicated Nav2 container (matches upstream nav2_bringup composition architecture;
    # avoids thread-pool contention with Vulkan GPU / camera callbacks)
    nav2_container = ComposableNodeContainer(
        condition=IfCondition(navigation),
        name=nav2_container_name,
        namespace="",
        package="rclcpp_components",
        executable="component_container_mt",
        parameters=[nav_param_file],
        output="screen",
        composable_node_descriptions=[
            ComposableNode(
                package="nav2_controller",
                plugin="nav2_controller::ControllerServer",
                name="controller_server",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                remappings=[("cmd_vel", "cmd_vel_nav")],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_smoother",
                plugin="nav2_smoother::SmootherServer",
                name="smoother_server",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_planner",
                plugin="nav2_planner::PlannerServer",
                name="planner_server",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_behaviors",
                plugin="behavior_server::BehaviorServer",
                name="behavior_server",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                remappings=[("cmd_vel", "cmd_vel_nav")],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_bt_navigator",
                plugin="nav2_bt_navigator::BtNavigator",
                name="bt_navigator",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_waypoint_follower",
                plugin="nav2_waypoint_follower::WaypointFollower",
                name="waypoint_follower",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_velocity_smoother",
                plugin="nav2_velocity_smoother::VelocitySmoother",
                name="velocity_smoother",
                parameters=[nav_param_file, {"use_sim_time": use_sim_time}],
                remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")],
                extra_arguments=ipc_extra,
            ),
            ComposableNode(
                package="nav2_lifecycle_manager",
                plugin="nav2_lifecycle_manager::LifecycleManager",
                name="lifecycle_manager_navigation",
                parameters=[{
                    "use_sim_time": use_sim_time,
                    "autostart": True,
                    "node_names": [
                        "controller_server",
                        "smoother_server",
                        "planner_server",
                        "behavior_server",
                        "bt_navigator",
                        "waypoint_follower",
                        "velocity_smoother",
                    ],
                }],
                extra_arguments=ipc_extra,
            ),
        ],
    )

    # Optionally load C++ ventuno_q_segmentation component into perception_container
    load_segmentation_node = LoadComposableNodes(
        condition=IfCondition(enable_segmentation),
        target_container=perception_container_name,
        composable_node_descriptions=[
            ComposableNode(
                package="ventuno_q_segmentation",
                plugin="ventuno_q_segmentation::SegmentationNode",
                name="ventuno_q_segmentation_node",
                parameters=[{
                    "backend": seg_backend,
                    "model_path": seg_model_path,
                    "input_image_topic": input_image_topic,
                    "relay_image_topic": local_rgb_topic,
                    "output_mask_topic": mask_topic,
                    "qos_profile": "SENSOR_DATA",
                    "target_classes": ["person"],
                    "input_size": 640,
                    "input_layout": "NHWC",
                    "input_dtype": "uint8",
                    "use_sim_time": use_sim_time,
                }],
                extra_arguments=ipc_extra,
            ),
        ],
    )

    # Optionally load Qualcomm Hexagon NPU inference node into perception_container
    load_qrb_inference = LoadComposableNodes(
        condition=IfCondition(launch_qrb_inference),
        target_container=perception_container_name,
        composable_node_descriptions=[
            ComposableNode(
                package="qrb_ros_nn_inference",
                plugin="qrb_ros::nn_inference::QrbRosInferenceNode",
                name="qrb_ros_nn_inference",
                parameters=[{
                    "model_path": seg_model_path,
                    "backend_option": seg_backend_option,
                    "use_sim_time": use_sim_time,
                }],
                extra_arguments=ipc_extra,
            ),
        ],
    )

    actions = [
        DeclareLaunchArgument("global_frame", default_value="odom"),
        DeclareLaunchArgument("voxel_size", default_value="0.05"),
        DeclareLaunchArgument("mapping_type", default_value="dynamic"),
        DeclareLaunchArgument("max_blocks", default_value="0"),
        DeclareLaunchArgument("decay_radius_m", default_value="15.0"),
        DeclareLaunchArgument("use_sim_time", default_value="True"),
        DeclareLaunchArgument("navigation", default_value="True"),
        DeclareLaunchArgument("rviz", default_value="True"),
        DeclareLaunchArgument("enable_segmentation", default_value="True"),
        DeclareLaunchArgument(
            "seg_backend",
            default_value="tflite_qnn",
            description="ventuno_q_segmentation backend: tflite_qnn | qrb_ros | passthrough_empty",
        ),
        DeclareLaunchArgument(
            "seg_model_path",
            default_value="/home/arduino/models/yolov8n-seg-int8.tflite",
            description="Path to yolov8n-seg model (.tflite QNN delegate or .bin QNN context binary).",
        ),
        DeclareLaunchArgument(
            "seg_backend_option",
            default_value="htp",
            description="QNN backend option for qrb_ros_nn_inference ('htp' for .tflite, or libQnnHtp.so for .bin).",
        ),
        DeclareLaunchArgument(
            "launch_qrb_inference",
            default_value="False",
            description="Load qrb_ros_nn_inference into perception_container (only for seg_backend:=qrb_ros).",
        ),
        DeclareLaunchArgument(
            "input_image_topic",
            default_value="/front_stereo_camera/left/image_raw",
        ),
        DeclareLaunchArgument(
            "mask_topic",
            default_value="/npu_segmentation/mask",
        ),
        SetParameter("use_sim_time", use_sim_time),
        # Static map -> odom transform matching upstream nvblox_carter_navigation.launch.py
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="map_to_odom_static_tf",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "map",
                "--child-frame-id", "odom",
            ],
            output="screen",
        ),
        # Bridge Isaac Sim 6.2 TF tree (front_stereo_camera_left_rgb) to camera optical frame_id
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="front_cam_rgb_to_optical_tf",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "front_stereo_camera_left_rgb",
                "--child-frame-id", "front_stereo_camera_left_optical",
            ],
            output="screen",
        ),
        perception_container,
        load_segmentation_node,
        load_qrb_inference,
        nav2_container,
        # Onboard RViz2 visualization with vkblox_rviz_plugin
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_config_path],
            parameters=[{"use_sim_time": use_sim_time}],
            output="screen",
            condition=IfCondition(rviz),
        ),
    ]

    return LaunchDescription(actions)
