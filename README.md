# vkblox

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](vkblox_core/CMakeLists.txt)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.2%2B_Compute-red.svg)](vkblox_core/shaders)
[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E.svg)](ros2)

A **Vulkan 1.2+ Compute** port of NVIDIA `nvblox` for real-time 3D TSDF/ESDF volumetric mapping and ROS 2 autonomous navigation on non-CUDA hardware.

> [!NOTE]
> `vkblox` is an independent open-source reimplementation of `nvblox` in standard C++20 and Vulkan Compute. It is not an official project of NVIDIA, Qualcomm, or Arduino.

---

## Overview

NVIDIA `nvblox` is a GPU-accelerated 3D reconstruction and costmap generation library widely used in autonomous robot navigation, but its CUDA dependency restricts it to NVIDIA GPUs. `vkblox` ports the volumetric mapping core and ROS 2 / Nav2 / RViz2 integration to **Vulkan Compute**, enabling deployment on non-CUDA edge platforms such as the **Arduino VENTUNO Q** (Qualcomm Dragonwing QCS8275 / Adreno A623).

For background on the underlying 3D reconstruction, dynamic obstacle handling, and navigation concepts, refer to the official NVIDIA resources:

- [NVIDIA Isaac ROS Nvblox Documentation](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html)
- [NVIDIA nvblox Repository](https://github.com/nvidia-isaac/nvblox)
- [Build High-Performance Robotic Applications with NVIDIA Isaac ROS](https://developer.nvidia.com/blog/build-high-performance-robotic-applications-with-nvidia-isaac-ros-developer-preview-3/)

---

## Demo

<!-- Replace the placeholders below with recorded YouTube video and GIF captures in docs/media/ -->

- **YouTube Demo**: *Link TBD* — Full onboard autonomous navigation on Arduino VENTUNO Q (`vkblox` + Hexagon NPU segmentation + Nav2 + RViz2) with Isaac Sim 6.2.0.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`vkblox_core/`](vkblox_core/) | Standalone C++20 / Vulkan 1.2+ volumetric mapping core and GLSL compute shaders |
| [`ros2/vkblox_msgs/`](ros2/vkblox_msgs/) | ROS 2 message and service definitions |
| [`ros2/vkblox_ros_common/`](ros2/vkblox_ros_common/) | Conversions between `vkblox_core` types and ROS 2 messages |
| [`ros2/vkblox_ros/`](ros2/vkblox_ros/) | `vkblox_node` ROS 2 component and executable |
| [`ros2/vkblox_nav2/`](ros2/vkblox_nav2/) | Nav2 costmap plugin (`VkbloxCostmapLayer`) |
| [`ros2/vkblox_rviz_plugin/`](ros2/vkblox_rviz_plugin/) | RViz2 displays (`VkbloxMesh`, `VkbloxVoxelBlockLayer`) |
| [`ros2/vkblox_examples/`](ros2/vkblox_examples/) | Launch files, Nav2/RViz2 configs, and FastDDS UDP profile |
| [`3rd/ventuno_q_segmentation/`](3rd/ventuno_q_segmentation/) | Arduino VENTUNO Q Hexagon NPU segmentation ROS 2 package |
| [`docker/`](docker/) | Docker Compose configuration and `demo.sh` runner for Isaac Sim 6.2.0 |
| [`docs/`](docs/) | Setup and demo guides |

---

## Documentation

- **[Development Setup](docs/development_setup.md)** — Target board build, Isaac Sim pull, and LAN UDP buffer setup.
- **[Running the Demo](docs/running_demos.md)** — Hardware-in-the-Loop (HIL) demo with Isaac Sim on Host PC and the full autonomy stack on Arduino VENTUNO Q.

---

## License and Attribution

`vkblox` is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

Upstream copyright notices and third-party attributions—including NVIDIA `nvblox` / `isaac_ros_nvblox` (Apache-2.0), ETH Zurich ASL `voxblox` (BSD-3-Clause), and Marching Cubes lookup tables (MIT)—are listed in [`NOTICE`](NOTICE). Pretrained DNN weights are not bundled in this repository.
