# Running the Demo

This guide explains how to run the **Arduino VENTUNO Q onboard full-stack** demo using [`ventuno_q_full_stack.launch.py`](../ros2/vkblox_examples/launch/ventuno_q_full_stack.launch.py).

In this setup, the **Host PC** runs only **Isaac Sim 6.2.0** (as the virtual robot and warehouse world), while the **Arduino VENTUNO Q** runs the **entire autonomous navigation stack onboard** — 3D Vulkan TSDF/ESDF/Mesh reconstruction, Hexagon HTP NPU pedestrian segmentation, Nav2, and RViz2 on a monitor connected directly to the board.

Complete [`development_setup.md`](development_setup.md) before running the commands below.

---

## 1. Architecture Overview

- **Host PC (`x86_64` + NVIDIA RTX GPU)**: Runs only Isaac Sim 6.2.0 (`network_mode: host`). Isaac Sim's built-in `isaacsim.ros2.bridge` publishes `/clock`, `/tf`, `/chassis/odom`, and front camera streams directly over FastDDS UDP and subscribes to `/cmd_vel` — no host ROS 2 container or bridge is required.
- **Target Board (Arduino VENTUNO Q, `aarch64` + Adreno A623 GPU + Hexagon HTP NPU + HDMI Monitor)**:
  - **`vkblox_perception_container`** (`component_container_mt`, zero-copy intra-process):
    - `ventuno_q_segmentation_node`: Receives `/front_stereo_camera/left/image_raw` once over LAN (`SENSOR_DATA` `BEST_EFFORT`), relays it locally as `/ventuno_q/camera/image_raw`, and runs `YOLOv8n-seg` (`INT8`) directly on the **Hexagon HTP NPU** (`tflite_qnn`, 100% HTP offload, ~2.5 ms/frame) to publish `/npu_segmentation/mask`.
    - `vkblox_node`: Runs **Vulkan 1.2+ Compute** on the **Adreno A623 GPU** for real-time 3D TSDF/Color integration, dynamic pedestrian occupancy separation, 2D ESDF slicing, and incremental Marching Cubes meshing.
  - **`vkblox_nav2_container`** (`component_container_mt`, zero-copy intra-process): Runs the full Nav2 stack (`controller_server`, `smoother_server`, `planner_server`, `behavior_server`, `bt_navigator`, `waypoint_follower`, `velocity_smoother`, `lifecycle_manager_navigation`) using `vkblox::nav2::VkbloxCostmapLayer`.
  - **`rviz2`**: Opens directly on the HDMI monitor connected to the Arduino VENTUNO Q (`DISPLAY=:0`) so you can inspect the live 3D mesh and send navigation goals directly from the board.

```mermaid
flowchart LR
  subgraph HOST["Host PC (Isaac Sim 6.2.0 only)"]
    SIM["Isaac Sim 6.2.0\nNova Carter + Warehouse\n+ Walking Pedestrians\n(Native isaacsim.ros2.bridge)"]
  end

  subgraph TARGET["Arduino VENTUNO Q (HDMI Monitor Attached)"]
    subgraph PERC["vkblox_perception_container (Zero-Copy Intra-Process)"]
      SEG["ventuno_q_segmentation_node\n(Hexagon HTP NPU · YOLOv8n-seg)"]
      QBX["vkblox_node\n(Adreno A623 · Vulkan Compute)\nTSDF · Color · Dynamic Occ\n2D ESDF · Marching Cubes"]
      SEG -->|"/ventuno_q/camera/image_raw\n/npu_segmentation/mask"| QBX
    end

    subgraph NAVC["vkblox_nav2_container (Zero-Copy Intra-Process)"]
      NAV["Nav2 Stack\n(vkblox::nav2::VkbloxCostmapLayer)"]
    end

    RVIZ["RViz2 (HDMI Monitor)\nVkbloxMesh · ESDF · RGB · Depth Overlay"]

    QBX -->|"/vkblox_node/combined_map_slice"| NAV
    QBX -->|"/vkblox_node/mesh, ESDF, People, Overlay"| RVIZ
    SEG -->|"/ventuno_q/camera/image_raw"| RVIZ
    RVIZ -->|"/goal_pose (2D Goal Pose)"| NAV
  end

  SIM -->|"Depth, RGB, CameraInfo, /tf, /clock\n(FastDDS UDP)"| PERC
  NAV -->|"/cmd_vel\n(FastDDS UDP)"| SIM
```

---

## 2. Target Board Prerequisites (Arduino VENTUNO Q)

Run these one-time setup steps on the Arduino VENTUNO Q before launching the demo:

1. **Connect an HDMI monitor** (and keyboard/mouse) to the Arduino VENTUNO Q and sign in to the Ubuntu desktop session (`DISPLAY=:0`).
2. **Install Nav2 core packages** (avoid `ros-jazzy-nav2-bringup` to prevent Gazebo/`libasound2t64` conflicts with the Arduino BSP):
   ```bash
   sudo apt-get update && sudo apt-get install -y ros-jazzy-navigation2 ros-jazzy-nav2-common
   ```
3. **Place the YOLOv8n-seg INT8 TFLite model** on the board:
   - Default path: `/home/arduino/models/yolov8n-seg-int8.tflite`
4. **Configure persistent UDP receive/send buffers** (`/etc/sysctl.d/99-vkblox-dds.conf`) on both the Host PC and the Arduino VENTUNO Q to prevent FastDDS packet drops over LAN:
   ```ini
   net.core.rmem_max=26214400
   net.core.rmem_default=4194304
   net.core.wmem_max=26214400
   net.core.wmem_default=4194304
   ```
   Apply immediately:
   ```bash
   sudo sysctl --system
   ```
5. **Build the `vkblox` ROS 2 workspace** on the Arduino VENTUNO Q:
   ```bash
   source /opt/ros/jazzy/setup.bash
   cd ~/workspace/vkblox
   colcon build --build-base build_ros2 --install-base install_ros2 \
     --packages-select vkblox_core vkblox_msgs vkblox_ros vkblox_nav2 vkblox_rviz_plugin vkblox_examples ventuno_q_segmentation \
     --cmake-args -DCMAKE_BUILD_TYPE=Release
   ```

---

## 3. Running the Demo

### Step 1: Start Isaac Sim 6.2.0 on the Host PC (Once)

From the root of the `vkblox` repository on the Host PC:

```bash
export DISPLAY=:0   # Check active X11 display with: ls /tmp/.X11-unix/
./docker/demo.sh up
```

Wait until the warehouse scene finishes loading (about 1–2 minutes on first run):

```bash
docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim
```

Look for:

```text
[vkblox-sim] Timeline playing. Press Ctrl+C or close window to exit.
```

> [!TIP]
> Keep the `isaac-sim` container running between runs. You can reset the robot, pedestrians, and `/clock` back to `t=0` at any time with `./docker/demo.sh reset-sim` without restarting Isaac Sim.

### Step 2: Launch `ventuno_q_full_stack.launch.py` on the Arduino VENTUNO Q

#### Option A: Launch directly from a terminal on the Arduino VENTUNO Q

```bash
source /opt/ros/jazzy/setup.bash
source ~/workspace/vkblox/install_ros2/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=~/workspace/vkblox/ros2/vkblox_examples/config/fastdds_udp.xml
export DISPLAY=:0
export XAUTHORITY=$(find /run/user/$(id -u) -maxdepth 1 -name ".mutter-Xwaylandauth.*" | head -n 1)

ros2 launch vkblox_examples ventuno_q_full_stack.launch.py
```

#### Option B: Launch remotely from the Host PC via `docker/demo.sh`

```bash
# Start onboard full-stack on ventuno-q (renders RViz2 on the board's HDMI monitor)
./docker/demo.sh full-stack --target ventuno-q --reset
```

Optional flags:
- `--remote-root /path/to/vkblox`: Use if `vkblox` is installed in a non-default path on the board.
- `--x11-forward`: Forward RViz2 to the Host PC via `ssh -Y` if no HDMI monitor is attached to the board.

### Common Launch Arguments (`ventuno_q_full_stack.launch.py`)

| Argument | Default | Description |
| :--- | :--- | :--- |
| `use_sim_time` | `true` | Synchronize with Isaac Sim `/clock` |
| `navigation` | `true` | Launch the onboard Nav2 component container |
| `rviz` | `true` | Launch RViz2 on the board's display |
| `enable_segmentation` | `true` | Enable `ventuno_q_segmentation` for pedestrian masking |
| `seg_backend` | `tflite_qnn` | `tflite_qnn` (direct Hexagon HTP NPU, recommended), `qrb_ros`, or `passthrough_empty` |
| `seg_model_path` | `/home/arduino/models/yolov8n-seg-int8.tflite` | Path to the YOLOv8n-seg TFLite model on the board |
| `voxel_size` | `0.05` | TSDF/ESDF voxel size in meters |
| `mapping_type` | `dynamic` | `dynamic` (static TSDF + dynamic pedestrian occupancy) or `static` |

---

## 4. Driving the Robot from RViz2 on the Arduino VENTUNO Q

Once RViz2 opens on the monitor connected to the Arduino VENTUNO Q:

1. Confirm that the live 3D colored mesh (`VkbloxMesh`), 2D ESDF distance slice (`Combined Esdf Slice`), front camera RGB (`Front Camera RGB`), and pedestrian mask overlay (`Depth Overlay`) are visible.
2. Click **2D Goal Pose** in the RViz2 top toolbar.
3. Click and drag a destination pose inside a warehouse aisle on the 3D view.
4. The onboard Nav2 stack plans a collision-free Hybrid-A* path (`SmacPlannerHybrid`) using `vkblox::nav2::VkbloxCostmapLayer` and sends `/cmd_vel` to Nova Carter in Isaac Sim while avoiding static shelves and walking pedestrians in real time.

Key RViz2 displays configured in [`ros2/vkblox_examples/rviz/isaac_sim_warehouse.rviz`](../ros2/vkblox_examples/rviz/isaac_sim_warehouse.rviz):

| Display | Topic | Description |
| :--- | :--- | :--- |
| `VkbloxMesh` | `/vkblox_node/mesh` | Real-time 3D colored TSDF mesh (`vkblox_rviz_plugin/VkbloxMesh`) |
| `Combined Esdf Slice` | `/vkblox_node/combined_esdf_pointcloud` | 2D static + dynamic ESDF distance field |
| `People Occupancy` | `/vkblox_node/dynamic_occupancy_layer` | Dynamic pedestrian voxels (`vkblox_rviz_plugin/VkbloxVoxelBlockLayer`) |
| `Front Camera RGB` | `/ventuno_q/camera/image_raw` | Locally relayed RGB camera feed |
| `Depth Overlay` | `/vkblox_node/dynamic_depth_frame_overlay` | Depth frame with Hexagon NPU pedestrian mask overlay |
| `Navigation` | `/local_costmap/costmap`, `/global_costmap/costmap`, `/plan` | Onboard Nav2 costmaps and planned path |

---

## 5. Stopping and Resetting

- **Stop only the ROS 2 stack on the board (keep Isaac Sim running)**:
  ```bash
  ./docker/demo.sh stop-ros --target ventuno-q
  ./docker/demo.sh reset-sim
  ```
- **Shut down everything (including Isaac Sim on the Host PC)**:
  ```bash
  ./docker/demo.sh down --target ventuno-q
  ```

---

## 6. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| RViz2 fails to open on the board's monitor | Missing `DISPLAY` or Xwayland auth cookie | Ensure an HDMI monitor is logged into Ubuntu Desktop (`DISPLAY=:0`) and export `XAUTHORITY=$(find /run/user/$(id -u) -maxdepth 1 -name ".mutter-Xwaylandauth.*" \| head -n 1)`. |
| `reset-sim` reports `/tmp/vkblox_sim.pid not ready` | Isaac Sim is still loading USD/shaders | Wait for `Timeline playing` in `docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim`. |
| No mesh or camera feed appears on the board | FastDDS UDP discovery mismatch or firewall | Verify identical `ROS_DOMAIN_ID`, `fastdds_udp.xml` on both machines, and open UDP ports `7400–7500`. |
| Stuttering mesh or `~95–100 MB/s` LAN saturation | Linux UDP receive buffer overflow (`net.core.rmem_max=212992`) | Apply `/etc/sysctl.d/99-vkblox-dds.conf` with `26214400` byte buffers on both Host PC and Arduino VENTUNO Q (see Section 2). |
| Pedestrian mask is not shown in `Depth Overlay` | Missing TFLite model file | Verify `/home/arduino/models/yolov8n-seg-int8.tflite` exists on the Arduino VENTUNO Q. |
