# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Target-side (or local) qublox_node launch file for Isaac Sim 6.2.0.

Subscribes to Isaac Sim front stereo camera RGB-D streams and the semantic
person mask converted by semantic_label_conversion, then publishes 3D mesh,
2D ESDF DistanceMapSlice (for qublox_nav2), and OccupancyGrid costmap.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    global_frame = LaunchConfiguration("global_frame")
    voxel_size = LaunchConfiguration("voxel_size")
    mapping_type = LaunchConfiguration("mapping_type")
    max_blocks = LaunchConfiguration("max_blocks")
    decay_radius_m = LaunchConfiguration("decay_radius_m")
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription([
        DeclareLaunchArgument("global_frame", default_value="odom"),
        DeclareLaunchArgument("voxel_size", default_value="0.05"),
        DeclareLaunchArgument(
            "mapping_type",
            default_value="dynamic",
            description=(
                "static_tsdf or dynamic (enables person mask exclusion and dynamic occupancy)."
            ),
        ),
        DeclareLaunchArgument(
            "max_blocks",
            default_value="0",
            description=(
                "Maximum GPU voxel block pool capacity (0 = unlimited dynamic BDA chunked pool)."
            ),
        ),
        DeclareLaunchArgument(
            "decay_radius_m",
            default_value="15.0",
            description="Rolling map block decay radius in meters (0.0 disables spatial decay).",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="True"),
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
        Node(
            package="qublox_ros",
            executable="qublox_node",
            name="qublox_node",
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
                ("camera_0/color/image", "/front_stereo_camera/left/image_raw"),
                ("camera_0/mask/image", "/semantic_conversion/front_stereo_camera/semantic_mono8"),
            ],
        ),
    ])
