#!/usr/bin/env python3
"""Load the NVIDIA Isaac Sim NvBlox warehouse scene with Nova Carter and walking humans.

Intended to run inside nvcr.io/nvidia/isaac-sim:6.2.0 via:
  /isaac-sim/python.sh /workspace/scripts/isaac_sim_nvblox_scene.py [--no-people] [--headless]
"""

from __future__ import annotations

import argparse
import sys

from isaacsim import SimulationApp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch Isaac Sim Nova Carter warehouse scene for nvblox / qublox A/B testing."
    )
    parser.add_argument(
        "--scene",
        default="/Isaac/Samples/NvBlox/nvblox_sample_scene.usd",
        help="Asset-root-relative USD path (default: /Isaac/Samples/NvBlox/nvblox_sample_scene.usd).",
    )
    parser.add_argument(
        "--no-people",
        action="store_true",
        help="Disable /World/Humans prims (static warehouse only).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without GUI window.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=640,
        help="Front camera render width (default: 640).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=400,
        help="Front camera render height (default: 400).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=2,
        help="ROS2CameraHelper frameSkipCount (default: 2 => ~20 Hz at 60 Hz physics).",
    )
    parser.add_argument(
        "--no-autoplay",
        action="store_true",
        help="Load the stage without starting timeline playback automatically.",
    )
    args, _ = parser.parse_known_args()
    return args


def main() -> int:
    args = parse_args()
    sim_app = SimulationApp(
        {
            "renderer": "RaytracedLighting",
            "headless": args.headless,
            "width": 960,
            "height": 540,
            "window_width": 1280,
            "window_height": 720,
        }
    )

    import carb
    import carb.settings
    import omni
    from isaacsim.core.experimental.utils.app import enable_extension
    from isaacsim.core.experimental.utils.stage import is_stage_loading
    from isaacsim.storage.native import get_assets_root_path

    # Tune RTX settings for high real-time factor (~1.0 RTF) on single workstation GPU
    settings = carb.settings.get_settings()
    settings.set("/rtx/reflections/enabled", False)
    settings.set("/rtx/translucency/enabled", False)
    settings.set("/rtx/indirectDiffuse/enabled", False)
    settings.set("/rtx/ambientOcclusion/enabled", False)
    settings.set("/rtx/post/dlss/execMode", 0)  # 0 = Performance
    settings.set("/rtx/pathtracing/spp", 1)
    settings.set("/rtx/pathtracing/totalSpp", 1)

    enable_extension("isaacsim.ros2.bridge")
    if not args.no_people:
        for ext in ("omni.anim.graph.bundle", "omni.anim.behavior.bundle"):
            try:
                enable_extension(ext)
            except Exception:
                pass
    sim_app.update()

    assets_root = get_assets_root_path()
    if not assets_root:
        carb.log_error("Failed to resolve Isaac Sim assets root path.")
        sim_app.close()
        return 1

    usd_path = assets_root + args.scene
    print(f"[qublox-sim] Opening stage: {usd_path}", flush=True)
    omni.usd.get_context().open_stage(usd_path, None)
    sim_app.update()
    sim_app.update()

    while is_stage_loading():
        sim_app.update()

    stage = omni.usd.get_context().get_stage()
    humans_prim = stage.GetPrimAtPath("/World/Humans")
    if humans_prim and humans_prim.IsValid():
        enable_humans = not args.no_people
        humans_prim.SetActive(enable_humans)
        children = [c.GetName() for c in humans_prim.GetChildren()]
        print(f"[qublox-sim] /World/Humans active={enable_humans} children={children[:6]}", flush=True)
    else:
        print("[qublox-sim] Note: /World/Humans prim not found in stage.", flush=True)

    # Ensure every human/character prim carries the 'person' semantic label expected by
    # semantic_label_conversion (Isaac Sim 6.2 nvblox_sample_scene.usd omits it on some prims).
    if not args.no_people:
        try:
            from isaacsim.core.experimental.utils.semantics import add_labels
            from pxr import Usd, UsdGeom
            tagged = 0
            human_positions = []
            for root_path in ("/World/Humans", "/World/Characters"):
                root_prim = stage.GetPrimAtPath(root_path)
                if root_prim and root_prim.IsValid():
                    for child in root_prim.GetChildren():
                        if child.GetName() == "Biped_Setup":
                            continue
                        UsdGeom.Imageable(child).MakeVisible()
                        xform = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        t = xform.ExtractTranslation()
                        human_positions.append(f"{child.GetName()}@({t[0]:.1f},{t[1]:.1f})")
                        for prim in Usd.PrimRange(child):
                            if prim.GetTypeName() in ("Mesh", "SkelRoot", "Xform"):
                                add_labels(prim, labels=["person"], taxonomy="class")
                                tagged += 1
            print(f"[qublox-sim] Applied 'person' labels to {tagged} prims; humans={human_positions[:6]}", flush=True)
        except Exception as exc:
            print(f"[qublox-sim] Warning: failed to apply 'person' semantics: {exc}", flush=True)

    # Isaac Sim 6.2 nvblox_sample_scene.usd renders both stereo eyes by default.
    # For single-camera mode, deactivate right-eye and stereo CameraInfo graphs to
    # eliminate redundant RTX render products, and publish RGB + Depth + Semantics +
    # CameraInfo exclusively from front_hawk/left/ROS_Camera_Left with frameSkipCount.
    import omni.graph.core as og

    for unused_graph in (
        "/World/carter_nvblox_ros/chassis_link/sensors/front_hawk/right/ROS_Camera_Right",
        "/World/carter_nvblox_ros/chassis_link/sensors/front_hawk/ROS_Camera_Info",
    ):
        prim = stage.GetPrimAtPath(unused_graph)
        if prim and prim.IsValid():
            prim.SetActive(False)
            print(f"[qublox-sim] Deactivated unused graph: {unused_graph}", flush=True)

    # Switch front_hawk/left camera from deprecated fisheyePolynomial to pinhole so
    # depth back-projection in nvblox/qublox matches the pinhole CameraInfo model
    # without warping the floor edges upward into false ESDF obstacles.
    left_cam_prim = stage.GetPrimAtPath(
        "/World/carter_nvblox_ros/chassis_link/sensors/front_hawk/left/camera_left"
    )
    if left_cam_prim and left_cam_prim.IsValid():
        proj_attr = left_cam_prim.GetAttribute("cameraProjectionType")
        if proj_attr and proj_attr.IsValid():
            proj_attr.Set("pinhole")
            print("[qublox-sim] Set front_hawk/left/camera_left projection to pinhole.", flush=True)

    cam_graph_path = "/World/carter_nvblox_ros/chassis_link/sensors/front_hawk/left/ROS_Camera_Left"
    if stage.GetPrimAtPath(cam_graph_path).IsValid():
        rp_prim = stage.GetPrimAtPath(f"{cam_graph_path}/left_camera_render_product")
        if rp_prim and rp_prim.IsValid():
            w_attr = rp_prim.GetAttribute("inputs:width")
            h_attr = rp_prim.GetAttribute("inputs:height")
            if w_attr.IsValid():
                w_attr.Set(args.width)
            if h_attr.IsValid():
                h_attr.Set(args.height)

        keys = og.Controller.Keys
        og.Controller.edit(
            cam_graph_path,
            {
                keys.CREATE_NODES: [
                    ("left_camera_publish_info", "isaacsim.ros2.bridge.ROS2CameraInfoHelper"),
                    ("left_camera_publish_depth", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                    ("left_camera_publish_semantics", "isaacsim.ros2.bridge.ROS2CameraHelper"),
                ],
                keys.SET_VALUES: [
                    ("left_camera_publish_info.inputs:nodeNamespace", "front_stereo_camera"),
                    ("left_camera_publish_info.inputs:topicName", "left/camera_info"),
                    ("left_camera_publish_info.inputs:resetSimulationTimeOnStop", True),
                    ("left_camera_publish_depth.inputs:type", "depth"),
                    ("left_camera_publish_depth.inputs:nodeNamespace", "front_stereo_camera"),
                    ("left_camera_publish_depth.inputs:topicName", "depth/ground_truth"),
                    ("left_camera_publish_depth.inputs:resetSimulationTimeOnStop", True),
                    ("left_camera_publish_semantics.inputs:type", "semantic_segmentation"),
                    ("left_camera_publish_semantics.inputs:nodeNamespace", "front_stereo_camera"),
                    ("left_camera_publish_semantics.inputs:topicName", "semantics/ground_truth"),
                    ("left_camera_publish_semantics.inputs:enableSemanticLabels", True),
                    ("left_camera_publish_semantics.inputs:semanticLabelsTopicName", "semantics/semantic_labels"),
                    ("left_camera_publish_semantics.inputs:resetSimulationTimeOnStop", True),
                ],
            },
        )
        rgb_node = og.Controller.node(f"{cam_graph_path}/left_camera_publish_image")
        info_node = og.Controller.node(f"{cam_graph_path}/left_camera_publish_info")
        depth_node = og.Controller.node(f"{cam_graph_path}/left_camera_publish_depth")
        sem_node = og.Controller.node(f"{cam_graph_path}/left_camera_publish_semantics")
        for attr_name in (
            "inputs:execIn",
            "inputs:renderProductPath",
            "inputs:frameId",
            "inputs:context",
            "inputs:qosProfile",
        ):
            src_attr = rgb_node.get_attribute(attr_name)
            if src_attr.is_valid():
                for upstream in src_attr.get_upstream_connections():
                    for target_node in (info_node, depth_node, sem_node):
                        dst_attr = target_node.get_attribute(attr_name)
                        if dst_attr.is_valid():
                            og.Controller.connect(upstream, dst_attr)
        print(
            f"[qublox-sim] Configured front_hawk/left ({args.width}x{args.height}, frameSkip={args.frame_skip}) "
            "with RGB + CameraInfo + Depth + Semantics.",
            flush=True,
        )
    else:
        print(f"[qublox-sim] Warning: OmniGraph not found at {cam_graph_path}", flush=True)

    timeline = omni.timeline.get_timeline_interface()
    if not args.no_autoplay:
        timeline.play()
        print("[qublox-sim] Timeline playing. Press Ctrl+C or close window to exit.", flush=True)

    try:
        while sim_app.is_running():
            sim_app.update()
    except KeyboardInterrupt:
        pass
    finally:
        timeline.stop()
        sim_app.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
