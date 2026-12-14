# Running the Demos

This guide explains how to run the `qublox` 3D reconstruction and Nav2 navigation demos using Isaac Sim 6.2.0, an optional Arduino VENTUNO Q target board, or offline `rosbag` playback.

Complete [`development_setup.md`](development_setup.md) before running the commands below.

---

## 1. Distributed Simulation Concept

Unlike single-machine robotics demos, the primary `qublox` demo splits the workload across two machines over a local network:

- **Host PC (`x86_64` + NVIDIA RTX GPU)**: Runs Isaac Sim 6.2.0 (warehouse physics, Nova Carter robot, walking pedestrians, RTX camera), `semantic_label_conversion`, the Nav2 navigation stack, and RViz2 inside Docker containers (`network_mode: host`).
- **Target Board (Arduino VENTUNO Q, `aarch64` + Adreno A623 GPU)**: Runs `qublox_node` natively using Vulkan 1.2+ Compute to perform real-time 3D TSDF/Color integration, dynamic human occupancy separation, 2D ESDF slicing, and incremental Marching Cubes mesh extraction.

Both machines communicate over 1 GbE LAN using FastDDS UDP (`fastdds_udp.xml`).

```mermaid
flowchart LR
  subgraph HOST["Host PC (Docker, network_mode: host)"]
    SIM["Isaac Sim 6.2.0\nNova Carter + Warehouse\n+ Walking Pedestrians"]
    SLC["semantic_label_conversion\n(Person 2D Mask)"]
    NAV["Nav2 Stack\n(qublox::nav2::QubloxCostmapLayer)"]
    RVIZ["RViz2\n(QubloxMesh, QubloxVoxelBlockLayer)"]

    SIM -->|"Semantics + Labels"| SLC
    NAV -->|"/cmd_vel"| SIM
  end

  subgraph TARGET["Target Board (Arduino VENTUNO Q)"]
    QBX["qublox_node\n(Adreno A623 · Vulkan Compute)\nTSDF · Color · Dynamic Occ\n2D ESDF · Marching Cubes"]
  end

  SIM -->|"Depth, Color, CameraInfo, /tf, /clock\n(FastDDS UDP)"| QBX
  SLC -->|"semantic_mono8 Mask\n(FastDDS UDP)"| QBX
  QBX -->|"/qublox_node/combined_map_slice\n(FastDDS UDP)"| NAV
  QBX -->|"/qublox_node/mesh, ESDF, Dynamic Occ, Overlay\n(FastDDS UDP)"| RVIZ
```

### Supported Execution Modes

`docker/demo.sh` supports three modes that share the same Nav2 parameters (`carter_nav2.yaml`) and RViz2 layout (`isaac_sim_warehouse.rviz`):

| Mode | Command | Where 3D Mapping Runs | Use Case |
| :--- | :--- | :--- | :--- |
| **Target HIL (Primary)** | `./docker/demo.sh qublox --target ventuno-q` | Arduino VENTUNO Q (Adreno A623) | Hardware-in-the-loop edge evaluation |
| **Host Local** | `./docker/demo.sh qublox --local` | Host PC GPU (Vulkan) | Single-machine testing without a target board |
| **NVIDIA Baseline** | `./docker/demo.sh baseline` | Host PC RTX GPU (CUDA `nvblox`) | Side-by-side A/B comparison against upstream `isaac_ros_nvblox` |

---

## 2. Two-Stage Persistent Simulation Workflow

Starting Isaac Sim 6.2.0 from scratch loads USD assets and compiles shaders, which takes several minutes. To avoid repeating that startup cost between runs, `docker/demo.sh` separates simulation lifecycle into two stages:

- **Stage 1 (Once)**: Start persistent `isaac-sim` and `isaac-ros` containers with `./docker/demo.sh up`.
- **Stage 2 (Repeat)**: Keep both containers running. Between tests, stop only ROS 2 processes (`stop-ros`), reset the robot, pedestrians, and `/clock` to `t=0` via `SIGUSR1` (`reset-sim`), and launch the next ROS 2 stack (`baseline` or `qublox`).

```mermaid
sequenceDiagram
  actor User
  participant Demo as docker/demo.sh
  participant Sim as isaac-sim Container
  participant Ros as isaac-ros Container
  participant Board as Target Board (ventuno-q)

  Note over User,Board: Stage 1 — Start persistent containers once
  User->>Demo: ./docker/demo.sh up
  Demo->>Sim: Start persistent container (loads warehouse USD)
  Demo->>Ros: Start persistent container (idle)

  Note over User,Board: Stage 2 — Fast reset & switch loop (no Sim restart)
  User->>Demo: ./docker/demo.sh qublox --target ventuno-q --reset
  Demo->>Ros: stop-ros (terminate ROS 2 nodes only)
  Demo->>Board: SSH stop remote qublox_node
  Demo->>Sim: kill -USR1 (stop -> play, /clock = 0)
  Demo->>Board: SSH launch isaac_sim_qublox_target.launch.py
  Demo->>Ros: Launch isaac_sim_qublox_host.launch.py (Nav2 + RViz2)

  User->>Demo: ./docker/demo.sh baseline --reset
  Demo->>Ros: stop-ros + SIGUSR1 reset-sim
  Demo->>Ros: Launch isaac_sim_nvblox_baseline.launch.py
```

### Stage 1: Start Persistent Containers (Once)

Run from the root of the `qublox` repository on the Host PC:

```bash
export DISPLAY=:0   # Check active X11 display with: ls /tmp/.X11-unix/
./docker/demo.sh up
```

Optional flags for `up`:
- `--headless`: Run Isaac Sim without a GUI window.
- `--no-people`: Disable walking pedestrians (static warehouse only).

Wait until the warehouse scene finishes loading (about 1–2 minutes on first run):

```bash
docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim
```

Look for the line:

```text
[qublox-sim] Timeline playing. Press Ctrl+C or close window to exit.
```

### Stage 2: Launch and Switch Demos

#### Option A: `qublox` on Arduino VENTUNO Q (Target HIL)

```bash
./docker/demo.sh qublox --target ventuno-q --reset
```

If `qublox` is installed in a non-default path on the target board, pass `--remote-root`:

```bash
./docker/demo.sh qublox --target ventuno-q --remote-root /path/to/qublox --reset
```

#### Option B: `qublox` Locally on the Host PC

```bash
./docker/demo.sh qublox --local --reset
```

#### Option C: Upstream NVIDIA `nvblox` Baseline

```bash
./docker/demo.sh baseline --reset
```

#### Useful Stage 2 Flags and Commands

```bash
# Force colcon rebuild after editing C++ or launch files
./docker/demo.sh qublox --target ventuno-q --reset --rebuild

# Disable semantic person mask conversion (static TSDF mode without isaac-ros image)
./docker/demo.sh qublox --target ventuno-q --no-mask --reset

# Manual step-by-step control without stopping containers
./docker/demo.sh stop-ros --target ventuno-q
./docker/demo.sh reset-sim

# Open an interactive shell inside a running container (isaac-ros | dev | isaac-sim)
./docker/demo.sh shell
```

### Shut Down All Containers

When finished with all experiments:

```bash
./docker/demo.sh down
```

---

## 3. Driving the Robot in RViz2

1. Wait for RViz2 to display the warehouse 3D mesh (`QubloxMesh`), the 2D ESDF distance slice (`Combined ESDF Slice`), and the Nav2 costmap.
2. Select **2D Goal Pose** in the RViz2 toolbar.
3. Click and drag a target pose inside a warehouse aisle.
4. Nova Carter plans a forward-only Hybrid-A* path (`SmacPlannerHybrid`) using `qublox::nav2::QubloxCostmapLayer` and avoids both static shelves and walking pedestrians.

Key RViz2 displays enabled in [`ros2/qublox_examples/rviz/isaac_sim_warehouse.rviz`](../ros2/qublox_examples/rviz/isaac_sim_warehouse.rviz):

| Display | Topic (`qublox` mode) | Description |
| :--- | :--- | :--- |
| `QubloxMesh` | `/qublox_node/mesh` | Incremental 3D colored TSDF mesh (`qublox_rviz_plugin/QubloxMesh`) |
| `Combined ESDF Slice` | `/qublox_node/combined_esdf_pointcloud` | 2D static + dynamic ESDF distance field |
| `People Occupancy` | `/qublox_node/dynamic_occupancy_layer` | Dynamic pedestrian voxels (`qublox_rviz_plugin/QubloxVoxelBlockLayer`) |
| `Depth Overlay` | `/qublox_node/dynamic_depth_frame_overlay` | Depth frame with segmented dynamic mask overlay |
| `Local / Global Costmap` | `/local_costmap/costmap`, `/global_costmap/costmap` | Nav2 binary costmap populated from `/qublox_node/combined_map_slice` |

---

## 4. Offline `rosbag` Playback (Without Isaac Sim)

You can test `qublox` without an NVIDIA RTX GPU or Isaac Sim by replaying an RGB-D ROS 2 bag from the `dev` container.

1. Start `qublox_node` on the target board (or in a `dev` container shell):

```bash
source /opt/ros/jazzy/setup.bash
source install_ros2/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=install_ros2/qublox_examples/share/qublox_examples/config/fastdds_udp.xml
ros2 launch qublox_examples isaac_sim_qublox_target.launch.py
```

2. On the Host PC, open RViz2 and replay your bag file:

```bash
export DISPLAY=:0
xhost +local:docker

# Terminal 1: RViz2
docker compose -f docker/compose.yaml run --rm dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  rviz2 -d /workspace/qublox/ros2/qublox_examples/rviz/isaac_sim_warehouse.rviz
"

# Terminal 2: rosbag replay
docker compose -f docker/compose.yaml run --rm \
  -v /path/to/bags:/bags:ro dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  ros2 bag play /bags/<your_bag_dir> --clock --rate 1.0
"
```

---

## 5. External NPU Segmentation (BYOW)

`qublox` does not bundle DNN weights or NPU inference runtimes (QNN/ONNX). To connect an external 2D semantic segmentation node (for example, running on the Qualcomm Hexagon NPU), use [`byow_npu_segmentation.launch.py`](../ros2/qublox_examples/launch/byow_npu_segmentation.launch.py):

```bash
ros2 launch qublox_examples byow_npu_segmentation.launch.py \
  depth_topic:=/camera/depth/image_rect_raw \
  camera_info_topic:=/camera/depth/camera_info \
  color_topic:=/camera/color/image_raw \
  mask_topic:=/npu_segmentation/mask \
  global_frame:=odom
```

The mask topic expects `sensor_msgs/msg/Image` (`mono8`) where non-zero pixels mark dynamic objects (such as humans) to exclude from static TSDF integration and route into the dynamic occupancy layer.

---

## 6. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| RViz2 or Isaac Sim fails to open GUI | X11 access denied or wrong `DISPLAY` | Run `ls /tmp/.X11-unix/` to confirm `DISPLAY` (e.g. `:0` or `:1`), then run `export DISPLAY=:0 && xhost +local:docker`. |
| `reset-sim` reports `/tmp/qublox_sim.pid not ready` | Isaac Sim is still loading USD/shaders | Wait for `Timeline playing` in `docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim`. |
| No mesh or ESDF appears in RViz2 in `--target` mode | FastDDS UDP discovery mismatch or firewall | Verify identical `ROS_DOMAIN_ID`, `fastdds_udp.xml` on both hosts, and open UDP ports `7400–7500`. |
| Stuttering mesh or dropped depth frames over LAN | Linux UDP receive buffer overflow (`IpReasmFails`) | Increase `net.core.rmem_max=26214400` on both Host PC and target board (see [`development_setup.md`](development_setup.md#7-hosttarget-networking-and-fastdds)). |
| `demo.sh qublox --target` fails on SSH | SSH key auth or alias missing | Confirm `ssh -o BatchMode=yes ventuno-q true` succeeds without a password prompt. |
