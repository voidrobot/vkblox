# vkblox

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-blue.svg)](vkblox_core/CMakeLists.txt)
[![Vulkan](https://img.shields.io/badge/Vulkan-1.2%2B_Compute-red.svg)](vkblox_core/shaders)
[![ROS 2](https://img.shields.io/badge/ROS_2-Jazzy-22314E.svg)](ros2)

Real-time 3D TSDF/ESDF volumetric reconstruction and ROS 2 navigation stack built on **Vulkan 1.2+ Compute**, targeting non-CUDA edge hardware such as **Arduino VENTUNO Q** (Qualcomm Dragonwing QCS8275 / Adreno A623).

> [!NOTE]
> `vkblox` is an independent open-source reimplementation of the NVIDIA `nvblox` robotics 3D mapping architecture using standard C++20 and Vulkan Compute. It is not an official project of NVIDIA, Qualcomm, or Arduino.

---

## Overview

NVIDIA [nvblox](https://github.com/nvidia-isaac/nvblox) and [Isaac ROS Nvblox](https://developer.nvidia.com/blog/build-high-performance-robotic-applications-with-nvidia-isaac-ros-developer-preview-3/) provide GPU-accelerated 3D TSDF/ESDF reconstruction, dynamic obstacle separation, and 2D costmap slicing for autonomous navigation. Because upstream `nvblox` depends directly on CUDA, `stdgpu`, `Thrust`, and NVIDIA NPP, it cannot run on non-NVIDIA SoCs.

`vkblox` reimplements the core volumetric mapping data structures and GPU compute kernels in **C++20 and Vulkan Compute (SPIR-V)**, paired with ROS 2 Jazzy, Nav2, and RViz2 integration packages:

- **Pure C++20 / Vulkan Core (`vkblox_core/`)**: Sparse `8×8×8` `VoxelBlock` hash map, dynamically growing `VK_KHR_buffer_device_address` chunked slab pool, TSDF/Color/Occupancy integration, parallel 3D/2D ESDF, and incremental Marching Cubes mesh extraction. No dependency on ROS 2 or NPU inference runtimes.
- **ROS 2 / Nav2 / RViz2 Stack (`ros2/`)**: `vkblox_node`, `vkblox_msgs`, `vkblox_ros_common`, `vkblox_nav2` (`VkbloxCostmapLayer`), `vkblox_rviz_plugin` (`VkbloxMesh`, `VkbloxVoxelBlockLayer`), and Isaac Sim 6.2.0 A/B comparison launches.
- **Bring Your Own Weights (BYOW)**: Accepts external 2D segmentation masks (`mono8`) from any host or NPU inference node (for example, Qualcomm Hexagon NPU) without bundling DNN weights or inference frameworks.

---

## Demo

<!-- Replace the placeholder links below with your recorded YouTube video and GIF captures in docs/media/ -->

| Target Hardware-in-the-Loop (`vkblox` on Adreno A623) | Side-by-Side Comparison (`nvblox` RTX vs `vkblox` VENTUNO Q) |
| :---: | :---: |
| *Add demo GIF (`docs/media/vkblox_warehouse_demo.gif`)* | *Add A/B comparison GIF (`docs/media/nvblox_vs_vkblox_ab.gif`)* |

- **YouTube Demo**: *Link TBD* — Full warehouse navigation run with Isaac Sim 6.2.0 (Host PC) + `vkblox_node` (Arduino VENTUNO Q) + Nav2 + dynamic pedestrian avoidance.

---

## Architecture

```mermaid
flowchart LR
  Sensor["Sensor Streams\nDepth · Color · 3D LiDAR · TF"] --> Core["vkblox_core (C++20 · Vulkan 1.2+)\nDynamic BDA Slab Pool · GPU Hash Map\nTSDF · Color · Dynamic Occ · ESDF · Mesh"]
  NPU["External Segmentation Node\n(Hexagon NPU / QNN / ONNX)"] -->|"2D Mask (BYOW)"| Core
  Core -->|"2D ESDF Slice"| Nav2["vkblox_nav2\nNav2 Costmap Layer"]
  Core -->|"3D Mesh · Voxel Layer · Overlay"| RViz["vkblox_rviz_plugin\nRViz2 Visualization"]
```

### CUDA-to-Vulkan Mapping

| Upstream `nvblox` (CUDA) | `vkblox` (Vulkan 1.2+ Compute) |
| :--- | :--- |
| CUDA Runtime / `.cu` kernels | Vulkan Compute pipelines, SPIR-V shaders, timeline semaphores |
| `stdgpu` hash map + raw block pointers | Open-addressing GPU hash table (`atomicCompSwap`) + BDA chunked slab pool |
| `Thrust` scan / compact | Vulkan parallel prefix-sum and stream compaction shaders |
| NVIDIA NPP image ops | Lightweight Vulkan 2D compute shaders (depth preprocessing, mask morphology) |
| CUDA Unified Memory | Vulkan UMA heap (`DEVICE_LOCAL \| HOST_VISIBLE`) + optional `dma_buf` import |

---

## Measured Performance (Arduino VENTUNO Q)

Measured on **Arduino VENTUNO Q** (`Qualcomm Dragonwing QCS8275`, `Adreno A623`, 16 GB LPDDR5, Ubuntu 24.04) with `640×480` depth/color input, `5 cm` voxel size, and `1,988` active blocks:

| Pipeline Stage | Cadence | Wall Time | GPU Time |
| :--- | :---: | :---: | :---: |
| TSDF Depth integration | Every frame | `3.59 ms` | `0.98 ms` |
| Color integration | Every frame | `1.68 ms` | `0.46 ms` |
| 2D ESDF slice (static + dynamic) | Every 3 frames | `4.43 ms` | `2.27 ms` |
| Incremental Marching Cubes mesh | Every 10 frames | `14.64 ms` | `5.19 ms` |
| **Combined effective throughput** | — | **`15.38 ms` (`65.02 FPS`)** | — |
| **60 s continuous soak (`3,342` frames)** | Full mesh | `55.69 FPS`, `VmRSS 175.49 MiB` (`±0.00 MiB`), GPU `36.2 °C` | — |

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [`vkblox_core/`](vkblox_core/) | Standalone C++20 / Vulkan 1.2+ volumetric mapping core, GLSL shaders, CPU reference oracle, and tests |
| [`ros2/vkblox_msgs/`](ros2/vkblox_msgs/) | ROS 2 message and service definitions (`Mesh`, `DistanceMapSlice`, `VoxelBlockLayer`, `FilePath`) |
| [`ros2/vkblox_ros_common/`](ros2/vkblox_ros_common/) | Conversions between `vkblox_core` data structures and ROS 2 messages |
| [`ros2/vkblox_ros/`](ros2/vkblox_ros/) | `vkblox_node` ROS 2 component and standalone executable |
| [`ros2/vkblox_nav2/`](ros2/vkblox_nav2/) | `VkbloxCostmapLayer` Nav2 costmap plugin |
| [`ros2/vkblox_rviz_plugin/`](ros2/vkblox_rviz_plugin/) | `VkbloxMesh` and `VkbloxVoxelBlockLayer` RViz2 displays |
| [`ros2/vkblox_examples/`](ros2/vkblox_examples/) | Launch files, shared Nav2/RViz2 configs, and FastDDS UDP profiles |
| [`3rd/ventuno_q_segmentation/`](3rd/ventuno_q_segmentation/) | Optional Arduino VENTUNO Q NPU 2D segmentation ROS 2 package (BYOW `mono8` mask publisher) |
| [`docker/`](docker/) | Docker Compose stack and `demo.sh` runner for development and Isaac Sim 6.2.0 demos |
| [`docs/`](docs/) | Setup and demo documentation |

---

## Documentation

- **[Development Environment Overview and Setup](docs/development_setup.md)** — Host Docker setup, standalone `vkblox_core` build, Arduino VENTUNO Q target deployment, FastDDS networking, and linting.
- **[Running the Demos](docs/running_demos.md)** — Distributed Host + Target simulation architecture, 2-stage Isaac Sim 6.2.0 workflow, Nav2 goal navigation, offline `rosbag` playback, and BYOW NPU segmentation.

---

## License and Attribution

`vkblox` is licensed under the **Apache License 2.0** ([`LICENSE`](LICENSE)).

Upstream copyright notices and third-party attributions—including NVIDIA `nvblox` / `isaac_ros_nvblox` (Apache-2.0), ETH Zurich ASL `voxblox` (BSD-3-Clause), and the Marching Cubes lookup tables (MIT)—are documented in [`NOTICE`](NOTICE). Pretrained DNN weights are not included in this repository.
