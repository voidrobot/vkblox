# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Host-side Isaac Sim + Nav2 (qublox_nav2) + semantic mask + RViz2 launch file.

Direct counterpart to isaac_sim_nvblox_baseline.launch.py with nvblox swapped
out for qublox. By default expects qublox_node to run on the target board
(via isaac_sim_qublox_target.launch.py); set run_local_qublox:=True to run
qublox_node locally on the host instead.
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


def generate_launch_description():
    navigation = LaunchConfiguration("navigation")
    rviz = LaunchConfiguration("rviz")
    enable_semantic_mask = LaunchConfiguration("enable_semantic_mask")
    run_local_qublox = LaunchConfiguration("run_local_qublox")
    use_sim_time = LaunchConfiguration("use_sim_time")

    qublox_examples_dir = get_package_share_directory("qublox_examples")
    nav2_bringup_dir = get_package_share_directory("nav2_bringup")

    base_nav_params = os.path.join(qublox_examples_dir, "config", "carter_nav2.yaml")
    helper_spec = importlib.util.spec_from_file_location(
        "_nav2_params", os.path.join(qublox_examples_dir, "launch", "_nav2_params.py")
    )
    helper_mod = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helper_mod)
    base_rviz_config = os.path.join(qublox_examples_dir, "rviz", "isaac_sim_warehouse.rviz")
    nav_params_path = helper_mod.build_nav2_params_file(base_nav_params, "qublox")
    rviz_config_path = helper_mod.build_rviz_config_file(base_rviz_config, "qublox")
    target_launch_path = os.path.join(
        qublox_examples_dir, "launch", "isaac_sim_qublox_target.launch.py"
    )

    actions = [
        DeclareLaunchArgument("navigation", default_value="True"),
        DeclareLaunchArgument("rviz", default_value="True"),
        DeclareLaunchArgument("enable_semantic_mask", default_value="True"),
        DeclareLaunchArgument(
            "run_local_qublox",
            default_value="False",
            description="Set True to run qublox_node locally instead of on the target board.",
        ),
        DeclareLaunchArgument("use_sim_time", default_value="True"),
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
        # Optional local qublox_node (disabled by default when running on target board)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(target_launch_path),
            launch_arguments={"use_sim_time": use_sim_time}.items(),
            condition=IfCondition(run_local_qublox),
        ),
        # Nav2 stack using qublox::nav2::QubloxCostmapLayer
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(nav2_bringup_dir, "launch", "navigation_launch.py")
            ),
            launch_arguments={
                "params_file": nav_params_path,
                "use_sim_time": use_sim_time,
            }.items(),
            condition=IfCondition(navigation),
        ),
        # RViz2 visualization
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

    # Convert Isaac Sim semantic labels -> /semantic_conversion/front_stereo_camera/semantic_mono8
    try:
        sem_dir = get_package_share_directory("semantic_label_conversion")
        actions.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(sem_dir, "launch", "semantic_label_conversion.launch.py")
                ),
                condition=IfCondition(enable_semantic_mask),
            )
        )
    except PackageNotFoundError:
        actions.append(
            LogInfo(
                msg=(
                    "semantic_label_conversion package not installed in this container; "
                    "skipping Isaac Sim semantic mask conversion (use qublox-isaac-ros:jazzy "
                    "for people_segmentation mode)."
                )
            )
        )

    return LaunchDescription(actions)
