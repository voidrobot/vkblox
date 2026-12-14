# 3rd-Party / Hardware-Specific Add-on Packages

This directory hosts optional, hardware- or NPU-specific ROS 2 packages that integrate with `vkblox` through standard ROS 2 topic contracts while keeping `vkblox_core/` and `ros2/` vendor-neutral.

| Package | Target / Backend | Description |
| :--- | :--- | :--- |
| [`ventuno_q_segmentation/`](ventuno_q_segmentation/) | Arduino VENTUNO Q (Qualcomm Hexagon NPU) | C++20 `rclcpp_components` YOLOv8n-seg node for zero-copy intra-process 2D dynamic object segmentation (`mono8` mask publisher for `vkblox_ros`). |
