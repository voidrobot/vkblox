# Development Setup

Set up the **Arduino VENTUNO Q** (target board) and **Host PC** (Isaac Sim 6.2.0) to build and run `vkblox`.

---

## 1. Target Board Setup (Arduino VENTUNO Q)

**Requirements**: Ubuntu 24.04 (`aarch64`), Qualcomm BSP with Vulkan 1.2+, ROS 2 Jazzy, monitor and keyboard attached, wired LAN to Host PC.

### 1.1. Clone the Repository

```bash
mkdir -p ~/workspace && cd ~/workspace
git clone https://github.com/voidrobot/vkblox.git
cd vkblox
```

### 1.2. Install Dependencies

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake libvulkan-dev vulkan-tools glslang-tools \
  python3-colcon-common-extensions \
  ros-jazzy-rclcpp ros-jazzy-rclcpp-components \
  ros-jazzy-sensor-msgs ros-jazzy-geometry-msgs \
  ros-jazzy-nav-msgs ros-jazzy-visualization-msgs \
  ros-jazzy-tf2 ros-jazzy-tf2-ros ros-jazzy-cv-bridge \
  ros-jazzy-rosidl-default-generators ros-jazzy-rosidl-default-runtime \
  ros-jazzy-navigation2 ros-jazzy-nav2-common ros-jazzy-rviz2
```

> [!NOTE]
> Install `ros-jazzy-navigation2` and `ros-jazzy-nav2-common` (not `ros-jazzy-nav2-bringup`) to avoid Gazebo / `libasound2t64` package conflicts on the Arduino BSP.

### 1.3. Place the Segmentation Model

Place the `YOLOv8n-seg` INT8 TFLite model on the board:

```text
/home/arduino/models/yolov8n-seg-int8.tflite
```

### 1.4. Build and Verify

```bash
source /opt/ros/jazzy/setup.bash
cd ~/workspace/vkblox
colcon --log-base log_ros2 build \
  --base-paths . \
  --build-base build_ros2 \
  --install-base install_ros2 \
  --cmake-args -DCMAKE_BUILD_TYPE=Release
```

Run the on-device Vulkan Compute tests:

```bash
ctest --test-dir ~/workspace/vkblox/build_ros2/vkblox_core --output-on-failure
```

---

## 2. Host PC Setup (Isaac Sim 6.2.0)

**Requirements**: Ubuntu 22.04 / 24.04 (`x86_64`), NVIDIA RTX GPU + driver `595.58.03+`, Docker + Compose v2, `nvidia-container-toolkit`.

```bash
git clone https://github.com/voidrobot/vkblox.git
cd vkblox
docker compose -f docker/compose.yaml --profile sim pull isaac-sim
```

If `nvcr.io` requires login, run `docker login nvcr.io` first.

---

## 3. Network UDP Buffer (Both Machines)

Increase the Linux UDP socket buffer size on **both the Host PC and the Arduino VENTUNO Q** to prevent packet drops during RGB-D streaming over LAN:

```bash
sudo tee /etc/sysctl.d/99-vkblox-dds.conf >/dev/null <<'EOF'
net.core.rmem_max=26214400
net.core.rmem_default=4194304
net.core.wmem_max=26214400
net.core.wmem_default=4194304
EOF
sudo sysctl --system
```

---

## 4. Optional: Standalone `vkblox_core` Build (No ROS 2)

`vkblox_core/` has no ROS 2 dependency and builds on any Linux machine with Vulkan 1.2+:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake libvulkan-dev vulkan-tools glslang-tools

cmake -S vkblox_core -B build/vkblox_core -DCMAKE_BUILD_TYPE=Release
cmake --build build/vkblox_core -j"$(nproc)"
ctest --test-dir build/vkblox_core --output-on-failure
```

---

## 5. Optional: Host Docker Dev Container

To build and test all ROS 2 packages in Docker on the Host PC without installing native ROS 2:

```bash
docker compose -f docker/compose.yaml build dev
docker compose -f docker/compose.yaml run --rm dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  colcon --log-base /tmp/log_colcon build \
    --base-paths /workspace/vkblox \
    --build-base /tmp/build_colcon \
    --install-base /tmp/install_colcon \
    --cmake-args -DCMAKE_BUILD_TYPE=Release &&
  VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    ctest --test-dir /tmp/build_colcon/vkblox_core --output-on-failure
"
```

To remove Docker containers and images on the Host PC:

```bash
docker compose -f docker/compose.yaml --profile sim down -v --remove-orphans
docker rmi vkblox-dev:jazzy nvcr.io/nvidia/isaac-sim:6.2.0 2>/dev/null || true
```
