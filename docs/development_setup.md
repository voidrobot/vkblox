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
  libtensorflow-lite-qcom-dev qairt-headers qairt-libs \
  python3-colcon-common-extensions \
  ros-jazzy-ament-cmake-gtest \
  ros-jazzy-rclcpp ros-jazzy-rclcpp-components \
  ros-jazzy-sensor-msgs ros-jazzy-geometry-msgs \
  ros-jazzy-nav-msgs ros-jazzy-visualization-msgs \
  ros-jazzy-tf2 ros-jazzy-tf2-ros ros-jazzy-cv-bridge \
  ros-jazzy-rosidl-default-generators ros-jazzy-rosidl-default-runtime \
  ros-jazzy-navigation2 ros-jazzy-nav2-common ros-jazzy-rviz2
```

> [!NOTE]
> Install `ros-jazzy-navigation2` and `ros-jazzy-nav2-common` (not `ros-jazzy-nav2-bringup`) to avoid Gazebo / `libasound2t64` package conflicts on the Arduino BSP.

### 1.3. Download the Segmentation Model

Download the pre-quantized `YOLOv8n-seg` INT8 TFLite model from [EdgeFirst/yolov8-seg](https://huggingface.co/EdgeFirst/yolov8-seg) (Hugging Face):

```bash
mkdir -p ~/models
curl -fL -o ~/models/yolov8n-seg-int8.tflite \
  https://huggingface.co/EdgeFirst/yolov8-seg/resolve/main/tflite/yolov8n-seg-int8.tflite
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

