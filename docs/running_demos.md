# Running the Demo

This demo runs in a **Hardware-in-the-Loop (HIL)** configuration over a **wired Gigabit Ethernet (1 GbE) LAN**:

- **Host PC** — Simulates the virtual robot (Nova Carter), warehouse environment, walking pedestrians, and RGB-D sensors in **NVIDIA Isaac Sim 6.2.0**.
- **Arduino VENTUNO Q** — Executes the entire onboard autonomy stack natively via [`ventuno_q_full_stack.launch.py`](../ros2/vkblox_examples/launch/ventuno_q_full_stack.launch.py), including Vulkan 3D TSDF/ESDF mapping (`vkblox`), Hexagon NPU pedestrian segmentation, the **Nav2** navigation stack, and **RViz2** on the board's monitor.

> [!IMPORTANT]
> Connect the Host PC and Arduino VENTUNO Q over **wired Gigabit Ethernet (1 GbE)** on the same local network. Wi-Fi is not recommended due to high-rate RGB-D streaming bandwidth and latency.

![Hardware-in-the-Loop Demo Architecture](images/hil_demo_setup.svg)

Complete [`development_setup.md`](development_setup.md) before running the commands below.

---

## 1. Start Isaac Sim (Host PC)

In a terminal on the Host PC, from the `vkblox` repository root:

```bash
./docker/demo.sh up
```

Check the startup log until the warehouse scene is ready (1–2 minutes on first run):

```bash
docker compose -f docker/compose.yaml --profile sim logs -f isaac-sim
```

Wait for:

```text
[vkblox-sim] Timeline playing. Press Ctrl+C or close window to exit.
```

---

## 2. Launch the Full Stack (Arduino VENTUNO Q)

In a terminal on the Arduino VENTUNO Q:

```bash
source /opt/ros/jazzy/setup.bash
source ~/workspace/vkblox/install_ros2/setup.bash
export FASTRTPS_DEFAULT_PROFILES_FILE=~/workspace/vkblox/ros2/vkblox_examples/config/fastdds_udp.xml

ros2 launch vkblox_examples ventuno_q_full_stack.launch.py
```

RViz2 opens automatically on the board's monitor.

### Optional Launch Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `enable_segmentation` | `true` | Enable NPU pedestrian segmentation (`YOLOv8n-seg`) |
| `seg_model_path` | `/home/arduino/models/yolov8n-seg-int8.tflite` | Path to the TFLite model file |
| `voxel_size` | `0.05` | TSDF/ESDF voxel size (meters) |
| `mapping_type` | `dynamic` | `dynamic` (static + pedestrians) or `static` |

---

## 3. Drive the Robot (RViz2)

1. Confirm that the live 3D mesh and camera view appear in RViz2 on the Arduino VENTUNO Q monitor.
2. Click **2D Goal Pose** in the top toolbar.
3. Click and drag a destination in the warehouse aisle — the robot navigates autonomously while mapping shelves and avoiding walking pedestrians.

---

## 4. Reset and Stop

- **Stop the board stack**: Press `Ctrl+C` in the Arduino VENTUNO Q terminal.
- **Reset the simulation** (keeps Isaac Sim open for the next run):
  ```bash
  ./docker/demo.sh reset-sim
  ```
- **Shut down Isaac Sim** (on the Host PC):
  ```bash
  ./docker/demo.sh down
  ```

---

## 5. Troubleshooting

| Symptom | Resolution |
| :--- | :--- |
| No mesh or camera feed on the board | Check that both machines are on the same LAN, use the same `ROS_DOMAIN_ID` (default `0`), and allow UDP ports `7400–7500`. |
| Stuttering mesh or dropped frames | Apply the UDP buffer settings in [`development_setup.md`](development_setup.md#3-network-udp-buffer-both-machines) on both machines. |
| Pedestrians are not masked | Verify `/home/arduino/models/yolov8n-seg-int8.tflite` exists on the Arduino VENTUNO Q. |
| `reset-sim` says simulation is not ready | Wait until `Timeline playing` appears in the `isaac-sim` log. |
