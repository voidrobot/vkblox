# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 void (voidrobot)

"""Deterministic unit tests for shared Nav2 and RViz2 A/B config builders."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

EXAMPLES_ROOT = Path(__file__).resolve().parent.parent
NAV2_PARAMS_MOD_PATH = EXAMPLES_ROOT / "launch" / "_nav2_params.py"
BASE_NAV2_YAML = EXAMPLES_ROOT / "config" / "carter_nav2.yaml"
BASE_RVIZ_CFG = EXAMPLES_ROOT / "rviz" / "isaac_sim_warehouse.rviz"


def _load_nav2_params_module():
    spec = importlib.util.spec_from_file_location("_nav2_params", NAV2_PARAMS_MOD_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_mod = _load_nav2_params_module()


def test_build_nav2_params_nvblox_and_vkblox_invariants():
    nv_path = Path(_mod.build_nav2_params_file(str(BASE_NAV2_YAML), "nvblox"))
    qb_path = Path(_mod.build_nav2_params_file(str(BASE_NAV2_YAML), "vkblox"))
    assert nv_path.exists() and qb_path.exists()

    nv = yaml.safe_load(nv_path.read_text(encoding="utf-8"))
    qb = yaml.safe_load(qb_path.read_text(encoding="utf-8"))

    for costmap_key, expected_frame in (("local_costmap", "odom"), ("global_costmap", "map")):
        nv_p = nv[costmap_key][costmap_key]["ros__parameters"]
        qb_p = qb[costmap_key][costmap_key]["ros__parameters"]

        assert nv_p["plugins"] == ["nvblox_layer", "inflation_layer"]
        assert nv_p["nvblox_layer"]["plugin"] == "nvblox::nav2::NvbloxCostmapLayer"
        assert nv_p["nvblox_layer"]["nav2_costmap_global_frame"] == expected_frame
        assert nv_p["nvblox_layer"]["nvblox_map_slice_topic"] == "/nvblox_node/combined_map_slice"
        assert nv_p["nvblox_layer"]["convert_to_binary_costmap"] is True

        assert qb_p["plugins"] == ["vkblox_layer", "inflation_layer"]
        assert qb_p["vkblox_layer"]["plugin"] == "vkblox::nav2::VkbloxCostmapLayer"
        assert qb_p["vkblox_layer"]["vkblox_map_slice_topic"] == "/vkblox_node/combined_map_slice"
        assert qb_p["vkblox_layer"]["convert_to_binary_costmap"] is True
        assert qb_p["vkblox_layer"]["max_obstacle_distance"] == pytest.approx(1.0)
        assert qb_p["vkblox_layer"]["inflation_distance"] == pytest.approx(0.5)

        # Shared Nav2 stack parameters outside the costmap layer plugin must remain identical.
        nv_shared = {k: v for k, v in nv_p.items() if k not in ("plugins", "nvblox_layer")}
        qb_shared = {k: v for k, v in qb_p.items() if k not in ("plugins", "vkblox_layer")}
        assert nv_shared == qb_shared


def test_build_nav2_params_rejects_invalid_backend():
    with pytest.raises(ValueError, match="Unsupported Nav2 costmap backend"):
        _mod.build_nav2_params_file(str(BASE_NAV2_YAML), "unknown_backend")


def test_build_rviz_config_nvblox_returns_original_and_vkblox_rewrites_cleanly():
    nv_path = _mod.build_rviz_config_file(str(BASE_RVIZ_CFG), "nvblox")
    assert nv_path == str(BASE_RVIZ_CFG)

    qb_path = Path(_mod.build_rviz_config_file(str(BASE_RVIZ_CFG), "vkblox"))
    assert qb_path.exists()
    raw = qb_path.read_text(encoding="utf-8")

    # No stale nvblox node topics or plugin classes may survive in the vkblox RViz config.
    assert "nvblox_rviz_plugin/" not in raw
    assert "/nvblox_node/" not in raw
    assert "vkblox_rviz_plugin/VkbloxMesh" in raw
    assert "vkblox_rviz_plugin/VkbloxVoxelBlockLayer" in raw
    assert "/vkblox_node/" in raw

    parsed = yaml.safe_load(raw)
    assert isinstance(parsed, dict)
    assert "Visualization Manager" in parsed


def test_build_rviz_config_rejects_invalid_backend():
    with pytest.raises(ValueError, match="Unsupported RViz backend"):
        _mod.build_rviz_config_file(str(BASE_RVIZ_CFG), "invalid")


def test_ventuno_q_full_stack_launch_syntax_and_required_nodes():
    launch_path = EXAMPLES_ROOT / "launch" / "ventuno_q_full_stack.launch.py"
    assert launch_path.exists()
    source = launch_path.read_text(encoding="utf-8")
    compile(source, str(launch_path), "exec")
    for token in (
        "component_container_mt",
        "use_intra_process_comms",
        "vkblox::ros::VkbloxNode",
        "nav2_lifecycle_manager::LifecycleManager",
        "controller_server",
        "planner_server",
        "bt_navigator",
        "rviz2",
        "ventuno_q_segmentation",
        "seg_backend",
        "launch_qrb_inference",
        "/npu_segmentation/mask",
    ):
        assert token in source, f"Expected '{token}' in ventuno_q_full_stack.launch.py"
