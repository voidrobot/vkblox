from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    global_frame = LaunchConfiguration("global_frame")
    voxel_size = LaunchConfiguration("voxel_size")

    return LaunchDescription([
        DeclareLaunchArgument("global_frame", default_value="odom"),
        DeclareLaunchArgument("voxel_size", default_value="0.05"),
        Node(
            package="qublox_ros",
            executable="qublox_node",
            name="qublox_node",
            output="screen",
            parameters=[{
                "global_frame": global_frame,
                "voxel_size": voxel_size,
                "mapping_type": "static_tsdf",
                "esdf_mode": "2d",
                "esdf_slice_min_height": 0.1,
                "esdf_slice_max_height": 1.5,
                "update_esdf_rate_hz": 10.0,
                "update_mesh_rate_hz": 2.0,
                "use_sim_time": False,
            }],
            remappings=[
                ("camera_0/depth/image", "/front_stereo_camera/depth/ground_truth"),
                ("camera_0/depth/camera_info", "/front_stereo_camera/depth/camera_info"),
                ("camera_0/color/image", "/front_stereo_camera/left/image_raw"),
            ],
        ),
    ])
