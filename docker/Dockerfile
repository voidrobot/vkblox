# Multi-stage development, testing, and reference-comparison Docker environment for vkblox.
#
# Targets:
#   - dev       : Pure ROS 2 Jazzy + Nav2 + RViz2 + Vulkan Compute (no NVIDIA/Isaac ROS dependency).
#   - isaac-ros : Extends dev with NVIDIA Isaac ROS release-5.1 (isaac_ros_nvblox) for A/B comparison.
#
# Build examples:
#   docker compose -f docker/compose.yaml build dev
#   docker compose -f docker/compose.yaml --profile isaac-ros build isaac-ros

FROM osrf/ros:jazzy-desktop AS dev

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=jazzy
ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    curl \
    git \
    glslc \
    gnupg \
    libpng-dev \
    libvulkan-dev \
    lsb-release \
    mesa-vulkan-drivers \
    ninja-build \
    pkg-config \
    python3-colcon-common-extensions \
    python3-opencv \
    ros-jazzy-nav2-bringup \
    ros-jazzy-navigation2 \
    ros-jazzy-rmw-fastrtps-cpp \
    ros-jazzy-rosbag2-storage-sqlite3 \
    vulkan-tools \
    vulkan-validationlayers \
    zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

RUN echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc

WORKDIR /workspace/vkblox

CMD ["/bin/bash"]

# -----------------------------------------------------------------------------
# Optional A/B comparison target with official NVIDIA Isaac ROS release-4.6
# (Latest ROS 2 Jazzy release; pairs with Isaac Sim 6.x and Linux driver 595+.)
# -----------------------------------------------------------------------------
FROM dev AS isaac-ros

ARG ISAAC_ROS_RELEASE=release-4.6
ARG CUDA_KEYRING_URL=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb

ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=all
ENV PATH="/usr/local/nvidia/bin:/usr/local/cuda/bin:${PATH}"

RUN curl -fsSL "${CUDA_KEYRING_URL}" -o /tmp/cuda-keyring.deb \
    && dpkg -i /tmp/cuda-keyring.deb \
    && rm -f /tmp/cuda-keyring.deb \
    && curl -fsSL "https://repo.download.nvidia.com/jetson/jetson-ota-public.asc" \
        | gpg --dearmor -o /usr/share/keyrings/nvidia-jetson-ota.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/nvidia-jetson-ota.gpg] https://repo.download.nvidia.com/jetson/x86_64/noble r39.2 main" \
        > /etc/apt/sources.list.d/nvidia-jetson-apt-source.list \
    && curl -fsSL "https://isaac.download.nvidia.com/isaac-ros/repos.key" \
        | gpg --dearmor -o /usr/share/keyrings/nvidia-isaac-ros.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/nvidia-isaac-ros.gpg] https://isaac.download.nvidia.com/isaac-ros/${ISAAC_ROS_RELEASE} noble main" \
        > /etc/apt/sources.list.d/nvidia-isaac-ros.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        ros-jazzy-isaac-ros-nvblox \
        ros-jazzy-nvblox-examples-bringup \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/vkblox

CMD ["/bin/bash"]
