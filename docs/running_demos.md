# Running the Demos

This guide explains how to run the `vkblox` 3D reconstruction and Nav2 navigation demos using Isaac Sim 6.2.0, an optional Arduino VENTUNO Q target board, or offline `rosbag` playback.

Complete [`development_setup.md`](development_setup.md) before running the commands below.

---

## 1. Distributed Simulation Concept

Unlike single-machine robotics demos, the primary `vkblox` demo splits the workload across two machines over a local network:

- **Host PC (`x86_64` + NVIDIA RTX GPU)**: Runs Isaac Sim 6.2.0 (warehouse physics, Nova Carter robot, walking pedestrians, RTX camera), `semantic_label_conversion`, the Nav2 navigation stack, and RViz2 inside Docker containers (`network_mode: host`).
- **Target Board (Arduino VENTUNO Q, `aarch64` + Adreno A623 GPU)**: Runs `vkblox_node` natively using Vulkan 1.2+ Compute to perform real-time 3D TSDF/Color integration, dynamic human occupancy separation, 2D ESDF slicing, and incremental Marching Cubes mesh extraction.

Both machines communicate over 1 GbE LAN using FastDDS UDP (`fastdds_udp.xml`).

```mermaid
flowchart LR
  subgraph HOST["Host PC (Docker, network_mode: host)"]
    SIM["Isaac Sim 6.2.0\nNova Carter + Warehouse\n+ Walking Pedestrians"]
    SLC["semantic_label_conversion\n(Person 2D Mask)"]
    NAV["Nav2 Stack\n(vkblox::nav2::VkbloxCostmapLayer)"]
    RVIZ["RViz2\n(VkbloxMesh, VkbloxVoxelBlockLayer)"]

    SIM -->|"Semantics + Labels"| SLC
    NAV -->|"/cmd_vel"| SIM
  end

  subgraph TARGET["Target Board (Arduino VENTUNO Q)"]
    QBX["vkblox_node\n(Adreno A623 · Vulkan Compute)\nTSDF · Color · Dynamic Occ\n2D ESDF · Marching Cubes"]
  end

  SIM -->|"Depth, Color, CameraInfo, /tf, /clock\n(FastDDS UDP)"| QBX
  SLC -->|"semantic_mono8 Mask\n(FastDDS UDP)"| QBX
  QBX -->|"/vkblox_node/combined_map_slice\n(FastDDS UDP)"| NAV
  QBX -->|"/vkblox_node/mesh, ESDF, Dynamic Occ, Overlay\n(FastDDS UDP)"| RVIZ
```

### Supported Execution Modes

`docker/demo.sh` supports three modes that share the same Nav2 parameters (`carter_nav2.yaml`) and RViz2 layout (`isaac_sim_warehouse.rviz`):

| Mode | Command | Where 3D Mapping Runs | Use Case |
| :--- | :--- | :--- | :--- |
| **Target HIL (Primary)** | `./docker/demo.sh vkblox --target ventuno-q` | Arduino VENTUNO Q (Adreno A623) | Hardware-in-the-loop edge evaluation |
| **Host Local** | `./docker/demo.sh vkblox --local` | Host PC GPU (Vulkan) | Single-machine testing without a target board |
| **NVIDIA Baseline** | `./docker/demo.sh baseline` | Host PC RTX GPU (CUDA `nvblox`) | Side-by-side A/B comparison against upstream `isaac_ros_nvblox` |

---

## 2. Two-Stage Persistent Simulation Workflow

Starting Isaac Sim 6.2.0 from scratch loads USD assets and compiles shaders, which takes several minutes. To avoid repeating that startup cost between runs, `docker/demo.sh` separates simulation lifecycle into two stages:

- **Stage 1 (Once)**: Start persistent `isaac-sim` and `isaac-ros` containers with `./docker/demo.sh up`.
- **Stage 2 (Repeat)**: Keep both containers running. Between tests, stop only ROS 2 processes (`stop-ros`), reset the robot, pedestrians, and `/clock` to `t=0` via `SIGUSR1` (`reset-sim`), and launch the next ROS 2 stack (`baseline` or `vkblox`).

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
  User->>Demo: ./docker/demo.sh vkblox --target ventuno-q --reset
  Demo->>Ros: stop-ros (terminate ROS 2 nodes only)
  Demo->>Board: SSH stop remote vkblox_node
  Demo->>Sim: kill -USR1 (stop -> play, /clock = 0)
  Demo->>Board: SSH launch isaac_sim_vkblox_target.launch.py
  Demo->>Ros: Launch isaac_sim_vkblox_host.launch.py (Nav2 + RViz2)

  User->>Demo: ./docker/demo.sh baseline --reset
  Demo->>Ros: stop-ros + SIGUSR1 reset-sim
  Demo->>Ros: Launch isaac_sim_nvblox_baseline.launch.py
```

### Stage 1: Start Persistent Containers (Once)

Run from the root of the `vkblox` repository on the Host PC:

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
[vkblox-sim] Timeline playing. Press Ctrl+C or close window to exit.
```

### Stage 2: Launch and Switch Demos

#### Option A: `vkblox` on Arduino VENTUNO Q (Target HIL)

```bash
./docker/demo.sh vkblox --target ventuno-q --reset
```

If `vkblox` is installed in a non-default path on the target board, pass `--remote-root`:

```bash
./docker/demo.sh vkblox --target ventuno-q --remote-root /path/to/vkblox --reset
```

#### Option B: `vkblox` Locally on the Host PC

```bash
./docker/demo.sh vkblox --local --reset
```

#### Option C: Upstream NVIDIA `nvblox` Baseline

```bash
./docker/demo.sh baseline --reset
```

#### Useful Stage 2 Flags and Commands

```bash
# Force colcon rebuild after editing C++ or launch files
./docker/demo.sh vkblox --target ventuno-q --reset --rebuild

# Disable semantic person mask conversion (static TSDF mode without isaac-ros image)
./docker/demo.sh vkblox --target ventuno-q --no-mask --reset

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

1. Wait for RViz2 to display the warehouse 3D mesh (`VkbloxMesh`), the 2D ESDF distance slice (`Combined ESDF Slice`), and the Nav2 costmap.
2. Select **2D Goal Pose** in the RViz2 toolbar.
3. Click and drag a target pose inside a warehouse aisle.
4. Nova Carter plans a forward-only Hybrid-A* path (`SmacPlannerHybrid`) using `vkblox::nav2::VkbloxCostmapLayer` and avoids both static shelves and walking pedestrians.

Key RViz2 displays enabled in [`ros2/vkblox_examples/rviz/isaac_sim_warehouse.rviz`](../ros2/vkblox_examples/rviz/isaac_sim_warehouse.rviz):

| Display | Topic (`vkblox` mode) | Description |
| :--- | :--- | :--- |
| `VkbloxMesh` | `/vkblox_node/mesh` | Incremental 3D colored TSDF mesh (`vkblox_rviz_plugin/VkbloxMesh`) |
| `Combined ESDF Slice` | `/vkblox_node/combined_esdf_pointcloud` | 2D static + dynamic ESDF distance field |
| `People Occupancy` | `/vkblox_node/dynamic_occupancy_layer` | Dynamic pedestrian voxels (`vkblox_rviz_plugin/VkbloxVoxelBlockLayer`) |
| `Depth Overlay` | `/vkblox_node/dynamic_depth_frame_overlay` | Depth frame with segmented dynamic mask overlay |
| `Local / Global Costmap` | `/local_costmap/costmap`, `/global_costmap/costmap` | Nav2 binary costmap populated from `/vkblox_node/combined_map_slice` |

---

## 4. Offline `rosbag` Playback (Without Isaac Sim)

You can test `vkblox` without an NVIDIA RTX GPU or Isaac Sim by replaying an RGB-D ROS 2 bag from the `dev` container.

1. Start `vkblox_node` on the target board (or in a `dev` container shell):

```bash
source /opt/ros/jazzy/setup.bash
source install_ros2/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=install_ros2/vkblox_examples/share/vkblox_examples/config/fastdds_udp.xml
ros2 launch vkblox_examples isaac_sim_vkblox_target.launch.py
```

2. On the Host PC, open RViz2 and replay your bag file:

```bash
export DISPLAY=:0
xhost +local:docker

# Terminal 1: RViz2
docker compose -f docker/compose.yaml run --rm dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  rviz2 -d /workspace/vkblox/ros2/vkblox_examples/rviz/isaac_sim_warehouse.rviz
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

`vkblox` does not bundle DNN weights or NPU inference runtimes (QNN/ONNX). To run an external 2D dynamic object segmentation node on the Arduino VENTUNO Q Hexagon NPU (for example, `yolov8n-seg` via `qrb_ros_nn_inference`), use [`ventuno_q_segmentation.launch.py`](../3rd/ventuno_q_segmentation/launch/ventuno_q_segmentation.launch.py):

```bash
ros2 launch ventuno_q_segmentation ventuno_q_segmentation.launch.py \
  backend:=qrb_ros \
  launch_qrb_inference:=True \
  model_path:=/home/arduino/models/yolov8n-seg.bin
```

The mask topic expects `sensor_msgs/msg/Image` (`mono8`) where non-zero pixels mark dynamic objects (such as humans) to exclude from static TSDF integration and route into the dynamic occupancy layer.

---

## 6. Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| RViz2 or Isaac Sim fails to open GUI | X11 access denied or wrong `DISPLAY` | Run `ls /tmp/.X11-unix/` to confirm `DISPLAY` (e.g. `:0` or `:1`), then run `export DISPLAY=:0 && xhost +local:docker`. |
| `reset-sim` reports `/tmp/vkblox_sim.pid not ready` | Isaac Sim is still loading USD/shaders | Wait for `Timeline playing` in `docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim`. |
| No mesh or ESDF appears in RViz2 in `--target` mode | FastDDS UDP discovery mismatch or firewall | Verify identical `ROS_DOMAIN_ID`, `fastdds_udp.xml` on both hosts, and open UDP ports `7400–7500`. |
| Stuttering mesh, `0 Hz` RGB, or `~95–100 MB/s` LAN saturation | Linux UDP receive buffer overflow (`net.core.rmem_max=212992` → `receive buffer errors` → FastDDS `RELIABLE` retransmission storm) | Persistently set `net.core.rmem_max=26214400`, `rmem_default=4194304`, `wmem_max=26214400`, `wmem_default=4194304` in `/etc/sysctl.d/99-vkblox-dds.conf` on both Host PC and target board (see [`development_setup.md`](development_setup.md#7-hosttarget-networking-and-fastdds)). |
| `demo.sh vkblox --target` fails on SSH | SSH key auth or alias missing | Confirm `ssh -o BatchMode=yes ventuno-q true` succeeds without a password prompt. |
