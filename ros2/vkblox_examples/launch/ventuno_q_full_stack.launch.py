# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Full onboard autonomous navigation stack for Arduino VENTUNO Q.

Runs all robotics layers natively on the target board without a host ROS container:
  - ventuno_q_segmentation (Hexagon NPU YOLOv8n-seg -> mono8 mask)
  - vkblox_node (Adreno A623 Vulkan 3D TSDF/ESDF/Mesh)
  - Nav2 + vkblox_nav2 (2D costmap, planner, controller -> /cmd_vel)
  - RViz2 + vkblox_rviz_plugin (onboard visualization)

Host PC runs only Isaac Sim 6.2.0 with its native isaacsim.ros2.bridge extension
(or swap use_sim_time:=False for a physical robot).
"""

import importlib.util
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter
from launch_ros.parameter_descriptions import ParameterValue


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
            default_value="qrb_ros",
            description="ventuno_q_segmentation backend: qrb_ros | onnx | passthrough_empty",
        ),
        DeclareLaunchArgument(
            "seg_model_path",
            default_value="",
            description="Path to yolov8n-seg model (.bin QNN context binary, .tflite, or .onnx).",
        ),
        DeclareLaunchArgument(
            "seg_backend_option",
            default_value="/usr/lib/libQnnHtp.so",
            description="QNN backend shared library path for qrb_ros_nn_inference.",
        ),
        DeclareLaunchArgument(
            "launch_qrb_inference",
            default_value="False",
            description="Launch qrb_ros_nn_inference component alongside segmentation_node.",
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
        # Onboard Vulkan 3D TSDF/ESDF/Mesh mapping node
        Node(
            package="vkblox_ros",
            executable="vkblox_node",
            name="vkblox_node",
            output="screen",
            parameters=[{
                "global_frame": global_frame,
                "voxel_size": voxel_size,
                "mapping_type": mapping_type,
                "max_blocks": ParameterValue(max_blocks, value_type=int),
                "max_integration_distance_m": 5.0,
                "decay_radius_m": ParameterValue(decay_radius_m, value_type=float),
                "input_qos": "DEFAULT",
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
        ),
        # Onboard Nav2 stack using vkblox::nav2::VkbloxCostmapLayer
        # (launched directly to avoid nav2_bringup's Gazebo/libasound2-dev dependency)
        Node(
            package="nav2_controller",
            executable="controller_server",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            remappings=[("cmd_vel", "cmd_vel_nav")],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_smoother",
            executable="smoother_server",
            name="smoother_server",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_planner",
            executable="planner_server",
            name="planner_server",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_behaviors",
            executable="behavior_server",
            name="behavior_server",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            remappings=[("cmd_vel", "cmd_vel_nav")],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_bt_navigator",
            executable="bt_navigator",
            name="bt_navigator",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_waypoint_follower",
            executable="waypoint_follower",
            name="waypoint_follower",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_velocity_smoother",
            executable="velocity_smoother",
            name="velocity_smoother",
            output="screen",
            parameters=[nav_params_path, {"use_sim_time": use_sim_time}],
            remappings=[("cmd_vel", "cmd_vel_nav"), ("cmd_vel_smoothed", "cmd_vel")],
            condition=IfCondition(navigation),
        ),
        Node(
            package="nav2_lifecycle_manager",
            executable="lifecycle_manager",
            name="lifecycle_manager_navigation",
            output="screen",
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
            condition=IfCondition(navigation),
        ),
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

    # Onboard NPU 2D segmentation node (ventuno_q_segmentation)
    try:
        seg_dir = get_package_share_directory("ventuno_q_segmentation")
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(seg_dir, "launch", "ventuno_q_segmentation.launch.py")
                ),
                launch_arguments={
                    "backend": seg_backend,
                    "model_path": seg_model_path,
                    "backend_option": seg_backend_option,
                    "launch_qrb_inference": launch_qrb_inference,
                    "input_image_topic": input_image_topic,
                    "relay_image_topic": local_rgb_topic,
                    "output_mask_topic": mask_topic,
                    "qos_profile": "DEFAULT",
                    "use_sim_time": use_sim_time,
                }.items(),
                condition=IfCondition(enable_segmentation),
            )
        )
    except PackageNotFoundError:
        actions.append(
            LogInfo(
                msg=(
                    "ventuno_q_segmentation package not installed; skipping onboard "
                    "NPU segmentation node."
                )
            )
        )

    return LaunchDescription(actions)
