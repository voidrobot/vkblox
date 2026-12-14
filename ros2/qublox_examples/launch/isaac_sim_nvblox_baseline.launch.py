# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Baseline Isaac Sim + NVIDIA Isaac ROS nvblox + Nav2 + RViz2 launch file.

Uses the upstream nvblox and semantic_label_conversion packages paired with
the shared Nav2 parameters (carter_nav2.yaml + nvblox costmap layer) and
Figure-2-matched RViz2 configuration (isaac_sim_warehouse.rviz) for
smooth real-time navigation and 3D color mesh + dynamic human removal visualization.

Requires the qublox-isaac-ros:jazzy container.
"""

import importlib.util
import os

from ament_index_python.packages import get_package_share_directory
import isaac_ros_launch_utils as lu
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, SetParameter, SetParametersFromFile

from nvblox_ros_python_utils.nvblox_constants import NVBLOX_CONTAINER_NAME
from nvblox_ros_python_utils.nvblox_launch_utils import NvbloxCamera, NvbloxMode


def generate_launch_description():
    mode = LaunchConfiguration("mode")
    num_cameras = LaunchConfiguration("num_cameras")
    lidar = LaunchConfiguration("lidar")
    navigation = LaunchConfiguration("navigation")
    run_rviz = LaunchConfiguration("run_rviz")

    qublox_examples_dir = get_package_share_directory("qublox_examples")
    nav2_bringup_dir = get_package_share_directory("nav2_bringup")
    nvblox_bringup_dir = get_package_share_directory("nvblox_examples_bringup")
    slc_dir = get_package_share_directory("semantic_label_conversion")

    base_nav_params = os.path.join(qublox_examples_dir, "config", "carter_nav2.yaml")
    helper_spec = importlib.util.spec_from_file_location(
        "_nav2_params", os.path.join(qublox_examples_dir, "launch", "_nav2_params.py")
    )
    helper_mod = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper_mod)
    base_rviz_config = os.path.join(qublox_examples_dir, "rviz", "isaac_sim_warehouse.rviz")
    nav_params_file = helper_mod.build_nav2_params_file(base_nav_params, "nvblox")
    rviz_config_file = helper_mod.build_rviz_config_file(base_rviz_config, "nvblox")

    return LaunchDescription([
        DeclareLaunchArgument(
            "mode",
            default_value="people_segmentation",
            description="nvblox mode (static, dynamic, people_segmentation).",
        ),
        DeclareLaunchArgument(
            "num_cameras",
            default_value="1",
            description="Number of Isaac Sim stereo cameras (1 matches single-camera qublox).",
        ),
        DeclareLaunchArgument(
            "lidar",
            default_value="False",
            description="Enable 3D LiDAR integration in nvblox.",
        ),
        DeclareLaunchArgument(
            "navigation",
            default_value="True",
            description="Enable Nav2 stack for Nova Carter.",
        ),
        DeclareLaunchArgument(
            "run_rviz",
            default_value="True",
            description="Launch RViz2 with Figure-2 baseline visualization config.",
        ),
        SetParameter("use_sim_time", True),
        # Raise ESDF slice floor clearance above floor TSDF truncation band (0.20m)
        SetParameter("static_mapper.esdf_slice_height", 0.25),
        SetParameter("static_mapper.esdf_slice_min_height", 0.25),
        SetParameter("dynamic_mapper.esdf_slice_height", 0.25),
        SetParameter("dynamic_mapper.esdf_slice_min_height", 0.25),
        # Load Nav2 params globally BEFORE creating the component container (required by composition)
        SetParametersFromFile(nav_params_file),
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
        # Identity map -> odom TF (Isaac Sim provides drift-free odom -> base_link)
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name="map_to_odom_tf",
            arguments=[
                "--x", "0", "--y", "0", "--z", "0",
                "--roll", "0", "--pitch", "0", "--yaw", "0",
                "--frame-id", "map",
                "--child-frame-id", "odom",
            ],
            output="screen",
        ),
        # Isolated component container shared by nvblox_node and Nav2
        lu.component_container(
            NVBLOX_CONTAINER_NAME, container_type="isolated", log_level="info"
        ),
        # Nav2 stack with tuned Nova Carter baseline parameters
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_bringup_dir, "launch", "navigation_launch.py")
            ),
            launch_arguments={
                "params_file": nav_params_file,
                "container_name": NVBLOX_CONTAINER_NAME,
                "use_composition": "True",
                "use_sim_time": "True",
            }.items(),
            condition=IfCondition(navigation),
        ),
        # Semantic label conversion (Isaac Sim raw labels -> person mono8 mask)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(slc_dir, "launch", "semantic_label_conversion.launch.py")
            ),
            condition=IfCondition(lu.has_substring(mode, NvbloxMode.people_segmentation)),
        ),
        # NVIDIA Isaac ROS nvblox_node
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nvblox_bringup_dir, "launch", "perception", "nvblox.launch.py")
            ),
            launch_arguments={
                "container_name": NVBLOX_CONTAINER_NAME,
                "mode": mode,
                "camera": NvbloxCamera.isaac_sim.name,
                "num_cameras": num_cameras,
                "lidar": lidar,
            }.items(),
        ),
        # RViz2 with color 3D NvbloxMesh + People Occupancy + Overlays + ESDF Slice
        Node(
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            arguments=["-d", rviz_config_file],
            parameters=[{"use_sim_time": True}],
            output="screen",
            condition=IfCondition(run_rviz),
        ),
    ])
