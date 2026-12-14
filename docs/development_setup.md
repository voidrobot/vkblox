# Development Environment Overview and Setup

This guide explains how to set up a build and test environment for `vkblox`.

## 1. Environment Topology

`vkblox` supports three workflows:

1. **Standalone C++20 core (`vkblox_core`)**: Builds with CMake on any Linux machine with Vulkan 1.2+ and `glslangValidator`. No ROS 2 installation is required.
2. **Host Docker workspace (`docker/compose.yaml`)**: Builds and tests all 7 ROS 2 Jazzy packages, runs RViz2/Nav2, and optionally runs NVIDIA Isaac Sim 6.2.0 and upstream `isaac_ros_nvblox` without installing native ROS 2 on the host OS.
3. **Target edge board (Arduino VENTUNO Q)**: Builds the 5 edge packages natively on `aarch64` Ubuntu 24.04 with Vulkan Compute on the Qualcomm Adreno A623 GPU.

```mermaid
flowchart LR
  subgraph HOST["Host PC (x86_64 Linux + Docker)"]
    DEV["vkblox-dev:jazzy\n(Build, CTest, RViz2, Nav2)"]
    IROS["vkblox-isaac-ros:jazzy\n(Optional: nvblox baseline,\nsemantic_label_conversion)"]
    ISIM["isaac-sim:6.2.0\n(Optional: 3D Simulation)"]
  end

  subgraph TARGET["Target Board (Arduino VENTUNO Q, aarch64)"]
    CORE["vkblox_core + vkblox_ros\n(Adreno A623 · Vulkan 1.2+ Compute)"]
  end

  HOST <-->|"SSH / rsync (Deployment)\nFastDDS UDP over 1 GbE LAN"| TARGET
```

---

## 2. Prerequisites

### Host PC

| Component | Required for `dev` | Required for `isaac-ros` / `isaac-sim` |
| :--- | :---: | :---: |
| OS | Ubuntu 22.04 / 24.04 (`x86_64`) | Ubuntu 22.04 / 24.04 (`x86_64`) |
| Docker + Compose v2 | Yes | Yes |
| NVIDIA RTX GPU + Driver `595.58.03+` | No | Yes |
| `nvidia-container-toolkit` | No | Yes |
| X11 Display (for RViz2 / Isaac Sim GUI) | Optional | Optional (`--headless` supported) |

### Target Board (Arduino VENTUNO Q)

- **Hardware**: Arduino VENTUNO Q (`Qualcomm Dragonwing QCS8275`, `Adreno A623`, 16 GB LPDDR5)
- **OS**: Ubuntu 24.04 (`aarch64`) with Qualcomm BSP and Vulkan 1.2+ ICD (`/dev/kgsl-3d0` or `/dev/dri`)
- **ROS 2**: ROS 2 Jazzy (`ros-jazzy-ros-base` plus `cv-bridge`, `tf2-ros`, `rclcpp-components`)
- **Network**: Wired 1 GbE LAN shared with the Host PC

---

## 3. Clone the Repository

```bash
git clone https://github.com/voidrobot/vkblox.git
cd vkblox
```

---

## 4. Host PC Setup (Docker)

All Docker services are defined in [`docker/compose.yaml`](../docker/compose.yaml):

| Service | Image | Compose Profile | Purpose |
| :--- | :--- | :--- | :--- |
| `dev` | `vkblox-dev:jazzy` | Default | Build/test all 7 packages, Vulkan Validation Layer, Nav2, RViz2, `rosbag` playback |
| `isaac-ros` | `vkblox-isaac-ros:jazzy` | `isaac-ros` | Upstream `isaac_ros_nvblox` baseline and `semantic_label_conversion` |
| `isaac-sim` | `nvcr.io/nvidia/isaac-sim:6.2.0` | `sim` | Nova Carter warehouse 3D simulation with walking pedestrians |

### 4.1. Build the Default `dev` Image

```bash
docker compose -f docker/compose.yaml build dev
```

### 4.2. Build and Test All Packages in `dev`

```bash
docker compose -f docker/compose.yaml run --rm dev bash -c "
  source /opt/ros/jazzy/setup.bash &&
  colcon --log-base /tmp/log_colcon build \
    --base-paths /workspace/vkblox \
    --build-base /tmp/build_colcon \
    --install-base /tmp/install_colcon \
    --cmake-args -DCMAKE_BUILD_TYPE=Release &&
  VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
    ctest --test-dir /tmp/build_colcon/vkblox_core --output-on-failure &&
  ctest --test-dir /tmp/build_colcon/vkblox_ros_common --output-on-failure &&
  ctest --test-dir /tmp/build_colcon/vkblox_nav2 --output-on-failure &&
  ctest --test-dir /tmp/build_colcon/vkblox_ros --output-on-failure &&
  pytest -q -o cache_dir=/tmp/pytest_cache /workspace/vkblox/ros2/vkblox_examples/test/test_nav2_params.py
"
```

### 4.3. Optional: Build `isaac-ros` and Pull `isaac-sim`

Required only if you plan to run the Isaac Sim 6.2.0 demos or compare against upstream NVIDIA `isaac_ros_nvblox`.

```bash
docker compose -f docker/compose.yaml --profile isaac-ros build isaac-ros
docker compose -f docker/compose.yaml --profile sim pull isaac-sim
```

If `nvcr.io` requires authentication, run `docker login nvcr.io` before pulling `isaac-sim`.

---

## 5. Standalone `vkblox_core` Build (No ROS 2)

`vkblox_core/` has no dependency on ROS 2 or NPU runtimes. Install CMake, a C++20 compiler, Vulkan headers/loader, and `glslangValidator`:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake libvulkan-dev vulkan-tools glslang-tools
```

Configure, build, and test:

```bash
cmake -S vkblox_core -B build/vkblox_core -DCMAKE_BUILD_TYPE=Release
cmake --build build/vkblox_core -j"$(nproc)"
ctest --test-dir build/vkblox_core --output-on-failure
```

Optional Vulkan benchmarks:

```bash
./build/vkblox_core/vkblox_phase0_bench
./build/vkblox_core/vkblox_e2e_bench --soak-sec 60
```

---

## 6. Target Board Setup (Arduino VENTUNO Q)

### 6.1. Configure Non-Interactive SSH on the Host PC

Add an SSH alias to `~/.ssh/config` on the Host PC and install your public key on the target board:

```sshconfig
Host ventuno-q
  HostName <TARGET_BOARD_IP>
  User arduino
  IdentityFile ~/.ssh/id_ed25519
  BatchMode yes
  ConnectTimeout 5
```

Verify passwordless access:

```bash
ssh ventuno-q "uname -a && vulkaninfo --summary | grep -E 'deviceName|apiVersion'"
```

### 6.2. Install Build Dependencies on the Target Board

On the target board:

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake libvulkan-dev vulkan-tools glslang-tools \
  python3-colcon-common-extensions \
  ros-jazzy-rclcpp ros-jazzy-rclcpp-components \
  ros-jazzy-sensor-msgs ros-jazzy-geometry-msgs \
  ros-jazzy-nav-msgs ros-jazzy-visualization-msgs \
  ros-jazzy-tf2 ros-jazzy-tf2-ros ros-jazzy-cv-bridge \
  ros-jazzy-rosidl-default-generators ros-jazzy-rosidl-default-runtime
```

### 6.3. Deploy Source and Build Edge Packages on the Target Board

Sync the repository from the Host PC to `/home/arduino/workspace/vkblox` (the default `--remote-root` used by `docker/demo.sh`):

```bash
rsync -avz --delete \
  --exclude '.git/' --exclude 'build*/' --exclude 'install*/' --exclude 'log*/' \
  ./ ventuno-q:/home/arduino/workspace/vkblox/
```

Build the 5 edge packages on the target board (`vkblox_nav2` and `vkblox_rviz_plugin` run on the Host PC and are skipped on the target):

```bash
ssh ventuno-q '
  set -e
  source /opt/ros/jazzy/setup.bash
  cd /home/arduino/workspace/vkblox
  colcon --log-base log_ros2 build \
    --base-paths . \
    --build-base build_ros2 \
    --install-base install_ros2 \
    --packages-skip vkblox_nav2 vkblox_rviz_plugin \
    --cmake-args -DCMAKE_BUILD_TYPE=Release
'
```

Run the on-device Vulkan Compute test suite to verify GPU execution:

```bash
ssh ventuno-q 'ctest --test-dir /home/arduino/workspace/vkblox/build_ros2/vkblox_core --output-on-failure'
```

---

## 7. Host–Target Networking and FastDDS

Both the host containers and the target launch script use FastDDS over UDP with the shared profile [`ros2/vkblox_examples/config/fastdds_udp.xml`](../ros2/vkblox_examples/config/fastdds_udp.xml) (`RMW_IMPLEMENTATION=rmw_fastrtps_cpp`).

For high-rate RGB-D (`640×400` RGB = `768 KB`, Depth = `1,024 KB` per frame) and 3D mesh streaming over LAN, **persistently** increase the Linux UDP socket buffer limits on both the Host PC and the target board. With the Linux default (`net.core.rmem_max = 212992`, 208 KB), even a single RGB-D frame overflows the receive buffer (`netstat -su` → `receive buffer errors`), triggering a FastDDS `RELIABLE` retransmission storm (`~95–100 MB/s` LAN saturation and `0 Hz` RGB stalls):

```bash
sudo tee /etc/sysctl.d/99-vkblox-dds.conf >/dev/null <<'EOF'
net.core.rmem_max=26214400
net.core.rmem_default=4194304
net.core.wmem_max=26214400
net.core.wmem_default=4194304
EOF
sudo sysctl --system
```

Verify that both machines report `net.core.rmem_max = 26214400`, share the same `ROS_DOMAIN_ID` (default `0`), and that UDP ports `7400–7500` are not blocked by a local firewall.

---

## 8. Code Formatting and Linting

Repository style rules are defined at the root:

- [`.editorconfig`](../.editorconfig): 2-space indent globally, 4-space indent for Python.
- [`.clang-format`](../.clang-format): Google C++20 style, 2-space indent, 100-column limit.
- [`.clang-tidy`](../.clang-tidy): `bugprone-*`, `clang-analyzer-*`, `modernize-*`, `performance-*`, `readability-*`.
- [`.flake8`](../.flake8): PEP 8, 4-space indent, 100-column limit.
- [`.yamllint.yml`](../.yamllint.yml): 2-space YAML indentation.

Run the checks inside the development container:

```bash
# C++ formatting check
find vkblox_core ros2 -type f \( -name "*.hpp" -o -name "*.cpp" \) -print0 \
  | xargs -0 clang-format --dry-run --Werror --style=file

# C++ static analysis
cppcheck --enable=warning,performance,portability --std=c++20 --error-exitcode=1 --quiet \
  vkblox_core/src ros2/vkblox_ros_common/src ros2/vkblox_ros/src \
  ros2/vkblox_nav2/src ros2/vkblox_rviz_plugin/src

# Python, Shell, XML, YAML
python3 -m flake8 --config=.flake8 docker/scripts ros2/vkblox_examples
shellcheck docker/demo.sh
find . -name "*.xml" -not -path "./.git/*" -exec xmllint --noout {} +
yamllint -c .yamllint.yml docker/compose.yaml ros2/vkblox_examples/config/carter_nav2.yaml
```

---

## 9. Cleanup and Purge

To remove all Docker containers, images, and build caches from the Host PC:

```bash
docker compose -f docker/compose.yaml --profile isaac-ros --profile sim down -v --remove-orphans
docker rmi vkblox-dev:jazzy vkblox-isaac-ros:jazzy nvcr.io/nvidia/isaac-sim:6.2.0 2>/dev/null || true
docker image prune -f
docker builder prune -af
```
