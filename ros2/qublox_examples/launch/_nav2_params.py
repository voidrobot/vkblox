# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Shared Nav2 and RViz2 config builders for nvblox baseline vs qublox A/B launches.

Loads the single-source carter_nav2.yaml and isaac_sim_warehouse.rviz files and
derives backend-specific ("nvblox" or "qublox") copies deterministically at launch
time, preventing configuration drift between A/B runs.
"""

from __future__ import annotations

import os
import tempfile
from typing import Any

import yaml


def build_nav2_params_file(base_yaml_path: str, backend: str) -> str:
    """Generate a backend-specific Nav2 YAML from the common carter_nav2.yaml."""
    if backend not in ("nvblox", "qublox"):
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
            ros_params["plugins"] = ["qublox_layer", "inflation_layer"]
            ros_params["qublox_layer"] = {
                "plugin": "qublox::nav2::QubloxCostmapLayer",
                "enabled": True,
                "qublox_map_slice_topic": "/qublox_node/combined_map_slice",
                "convert_to_binary_costmap": True,
                "max_obstacle_distance": 1.0,
                "inflation_distance": 0.5,
                "cost_scaling_factor": 5.0,
            }

    out_path = os.path.join(tempfile.gettempdir(), f"qublox_carter_nav2_{backend}.yaml")
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    return out_path


_RVIZ_QUBLOX_REPLACEMENTS = (
    ("nvblox_rviz_plugin/NvbloxMesh", "qublox_rviz_plugin/QubloxMesh"),
    ("nvblox_rviz_plugin/NvbloxVoxelBlockLayer", "qublox_rviz_plugin/QubloxVoxelBlockLayer"),
    ("/nvblox_node/", "/qublox_node/"),
    ("/Nvblox1", "/Qublox1"),
    ("NvbloxMesh", "QubloxMesh"),
    ("Nvblox Voxels", "Qublox Voxels"),
)


def _rewrite_rviz_node(node: Any) -> Any:
    if isinstance(node, dict):
        return {k: _rewrite_rviz_node(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_rviz_node(item) for item in node]
    if isinstance(node, str):
        if node == "Nvblox":
            return "Qublox"
        out = node
        for src, dst in _RVIZ_QUBLOX_REPLACEMENTS:
            out = out.replace(src, dst)
        return out
    return node


def build_rviz_config_file(base_rviz_path: str, backend: str) -> str:
    """Generate a backend-specific RViz2 YAML from the single isaac_sim_warehouse.rviz."""
    if backend not in ("nvblox", "qublox"):
        raise ValueError(f"Unsupported RViz backend: {backend!r}")

    if backend == "nvblox":
        return base_rviz_path

    with open(base_rviz_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    rewritten = _rewrite_rviz_node(data)
    out_path = os.path.join(tempfile.gettempdir(), f"qublox_isaac_sim_{backend}.rviz")
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(rewritten, f, sort_keys=False)
    return out_path
