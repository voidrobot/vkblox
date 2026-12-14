# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Shared Nav2 and RViz2 config builders for nvblox baseline vs vkblox A/B launches.

Loads the single-source carter_nav2.yaml and isaac_sim_warehouse.rviz files and
derives backend-specific ("nvblox" or "vkblox") copies deterministically at launch
time, preventing configuration drift between A/B runs.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import yaml


def build_nav2_params_file(base_yaml_path: str, backend: str) -> str:
    """Generate a backend-specific Nav2 YAML from the common carter_nav2.yaml."""
    if backend not in ("nvblox", "vkblox"):
        raise ValueError(f"Unsupported Nav2 costmap backend: {backend!r}")

    with open(base_yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    for costmap_key, global_frame in (("local_costmap", "odom"), ("global_costmap", "map")):
        ros_params = data[costmap_key][costmap_key]["ros__parameters"]
        if backend == "nvblox":
            ros_params["plugins"] = ["nvblox_layer", "inflation_layer"]
            ros_params["nvblox_layer"] = {
                "plugin": "nvblox::nav2::NvbloxCostmapLayer",
                "enabled": True,
                "nav2_costmap_global_frame": global_frame,
                "nvblox_map_slice_topic": "/nvblox_node/combined_map_slice",
                "convert_to_binary_costmap": True,
            }
        else:
            ros_params["plugins"] = ["vkblox_layer", "inflation_layer"]
            ros_params["vkblox_layer"] = {
                "plugin": "vkblox::nav2::VkbloxCostmapLayer",
                "enabled": True,
                "vkblox_map_slice_topic": "/vkblox_node/combined_map_slice",
                "convert_to_binary_costmap": True,
                "max_obstacle_distance": 1.0,
                "inflation_distance": 0.5,
                "cost_scaling_factor": 5.0,
            }

    out_path = os.path.join(tempfile.gettempdir(), f"vkblox_carter_nav2_{backend}.yaml")
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return out_path


_RVIZ_VKBLOX_REPLACEMENTS = (
    ("nvblox_rviz_plugin/NvbloxMesh", "vkblox_rviz_plugin/VkbloxMesh"),
    ("nvblox_rviz_plugin/NvbloxVoxelBlockLayer", "vkblox_rviz_plugin/VkbloxVoxelBlockLayer"),
    ("/nvblox_node/", "/vkblox_node/"),
    ("/Nvblox1", "/Vkblox1"),
    ("NvbloxMesh", "VkbloxMesh"),
    ("Nvblox Voxels", "Vkblox Voxels"),
)


def _rewrite_rviz_node(node: Any, extra_replacements: tuple[tuple[str, str], ...] = ()) -> Any:
    if isinstance(node, dict):
        return {k: _rewrite_rviz_node(v, extra_replacements) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_rviz_node(item, extra_replacements) for item in node]
    if isinstance(node, str):
        if node == "Nvblox":
            return "Vkblox"
        out = node
        for src, dst in _RVIZ_VKBLOX_REPLACEMENTS:
            out = out.replace(src, dst)
        for src, dst in extra_replacements:
            out = out.replace(src, dst)
        return out
    return node


def build_rviz_config_file(
    base_rviz_path: str,
    backend: str,
    rgb_image_topic: str | None = None,
) -> str:
    """Generate a backend-specific RViz2 YAML from the single isaac_sim_warehouse.rviz."""
    if backend not in ("nvblox", "vkblox"):
        raise ValueError(f"Unsupported RViz backend: {backend!r}")

    if backend == "nvblox":
        return base_rviz_path

    with open(base_rviz_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    extra = (
        (("/front_stereo_camera/left/image_raw", rgb_image_topic),)
        if rgb_image_topic
        else ()
    )
    rewritten = _rewrite_rviz_node(data, extra)
    suffix = f"{backend}_onboard" if rgb_image_topic else backend
    out_path = os.path.join(tempfile.gettempdir(), f"vkblox_isaac_sim_{suffix}.rviz")
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(rewritten, f, sort_keys=False)
    return out_path
