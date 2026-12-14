# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    """Launch qublox_node in dynamic BYOW mode subscribing to an external Hexagon NPU 2D mask topic."""
    depth_topic = LaunchConfiguration("depth_topic")
    camera_info_topic = LaunchConfiguration("camera_info_topic")
    color_topic = LaunchConfiguration("color_topic")
    mask_topic = LaunchConfiguration("mask_topic")
    global_frame = LaunchConfiguration("global_frame")

    return LaunchDescription([
        DeclareLaunchArgument("depth_topic", default_value="/camera/depth/image_rect_raw"),
        DeclareLaunchArgument("camera_info_topic", default_value="/camera/depth/camera_info"),
        DeclareLaunchArgument("color_topic", default_value="/camera/color/image_raw"),
        DeclareLaunchArgument("mask_topic", default_value="/npu_segmentation/mask"),
        DeclareLaunchArgument("global_frame", default_value="odom"),
        Node(
            package="qublox_ros",
            executable="qublox_node",
            name="qublox_node",
            output="screen",
            parameters=[{
                "global_frame": global_frame,
                "mapping_type": "dynamic",
                "esdf_mode": "2d",
                "voxel_size": 0.05,
                "max_integration_distance_m": 5.0,
                "esdf_slice_min_height": 0.1,
                "esdf_slice_max_height": 1.5,
                "update_esdf_rate_hz": 10.0,
                "update_mesh_rate_hz": 2.0,
                "decay_radius_m": 8.0,
                "max_age_frames": 300,
            }],
            remappings=[
                ("camera_0/depth/image", depth_topic),
                ("camera_0/depth/camera_info", camera_info_topic),
                ("camera_0/color/image", color_topic),
                ("camera_0/mask/image", mask_topic),
            ],
        ),
    ])
