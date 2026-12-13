#!/usr/bin/env python3
"""Load the NVIDIA Isaac Sim NvBlox warehouse scene with Nova Carter and walking humans.

Applies NVIDIA official Isaac Sim 6.2.0 performance settings documented in:
  - /isaac-sim/standalone_examples/benchmarks/benchmark_robots_nova_carter_ros2.py
    (async rendering handshake, OmniSensorAPI omni:sensor:tickRate, explicit
     disabling of unused RenderProduct nodes while keeping 3D RTX LiDAR active)
  - /isaac-sim/standalone_examples/api/isaacsim.ros2.bridge/carter_multiple_robot_navigation.py

Intended to run inside nvcr.io/nvidia/isaac-sim:6.2.0 via:
  /isaac-sim/python.sh /workspace/scripts/isaac_sim_nvblox_scene.py [--no-people] [--headless]
"""

from __future__ import annotations

import argparse
import sys
import time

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
        "--camera-hz",
        type=float,
        default=20.0,
        help="Front camera OmniSensorAPI omni:sensor:tickRate in Hz (default: 20.0; preserves full RTX quality).",
    )
    parser.add_argument(
        "--render-hz",
        type=float,
        default=30.0,
        help="Target rendering frequency in Hz decoupled from 60 Hz physics (default: 30.0 => 2 physics substeps/render for RTF 1.0).",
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
    # Official NVIDIA async rendering flags from benchmark_robots_nova_carter_ros2.py
    # to eliminate CPU<->GPU synchronous stall without degrading camera RTX realism.
    extra_args = [
        "--/app/asyncRendering=true",
        "--/app/omni.usd/asyncHandshake=true",
        "--/omni/replicator/asyncRendering=true",
        "--/app/runLoops/main/rateLimitEnabled=true",
        f"--/app/runLoops/main/rateLimitFrequency={int(args.render_hz)}",
    ]
    sim_app = SimulationApp(
        {
            "renderer": "RaytracedLighting",
            "headless": args.headless,
            "disable_viewport_updates": args.headless,
            "extra_args": extra_args,
        }
    )

    import carb
    import omni
    import omni.graph.core as og
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.experimental.utils.app import enable_extension
    from isaacsim.core.experimental.utils.stage import is_stage_loading
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Usd, UsdGeom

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
    # Prevent step-skipping errors on long runs (benchmark_robots_nova_carter_ros2.py)
    with Usd.EditContext(stage, stage.GetRootLayer()):
        stage.SetEndTimeCode(1000000.0)

    humans_prim = stage.GetPrimAtPath("/World/Humans")
    if humans_prim and humans_prim.IsValid():
        enable_humans = not args.no_people
        humans_prim.SetActive(enable_humans)
        children = [c.GetName() for c in humans_prim.GetChildren()]
        print(f"[qublox-sim] /World/Humans active={enable_humans} children={children[:6]}", flush=True)
    else:
        print("[qublox-sim] Note: /World/Humans prim not found in stage.", flush=True)

    # Ensure every human/character prim is visible and carries the 'person' semantic label
    # using Isaac Sim 6.2.0's official add_labels API.
    if not args.no_people:
        try:
            from isaacsim.core.experimental.utils.semantics import add_labels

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

    # Explicitly disable unused RenderProduct nodes (2D LiDARs, non-front Hawk cameras,
    # Owl cameras, stereo CameraInfo) per NVIDIA benchmark_robots_nova_carter_ros2.py,
    # while keeping front_hawk/left and the 3D RTX LiDAR (XT_32) active.
    robot_root = "/World/carter_nvblox_ros"
    keep_render_products = {
        f"{robot_root}/chassis_link/sensors/front_hawk/left/ROS_Camera_Left/left_camera_render_product",
        f"{robot_root}/chassis_link/sensors/XT_32/ROS_LidarRTX/RenderProduct",
    }
    active_rps = []
    disabled_rps = []
    robot_prim = stage.GetPrimAtPath(robot_root)
    if robot_prim and robot_prim.IsValid():
        for prim in Usd.PrimRange(robot_prim):
            en_attr = prim.GetAttribute("inputs:enabled")
            if en_attr and en_attr.IsValid() and (
                "render_product" in prim.GetName().lower() or "renderproduct" in prim.GetName().lower()
            ):
                p_str = str(prim.GetPath())
                if p_str in keep_render_products or "lidar" in p_str.lower() and "xt_32" in p_str.lower():
                    active_rps.append(p_str)
                else:
                    en_attr.Set(False)
                    disabled_rps.append(p_str)
    print(f"[qublox-sim] Active RenderProducts ({len(active_rps)}): {active_rps}", flush=True)
    print(f"[qublox-sim] Disabled unused RenderProducts: {len(disabled_rps)}", flush=True)

    for unused_graph in (
        f"{robot_root}/chassis_link/sensors/front_hawk/right/ROS_Camera_Right",
        f"{robot_root}/chassis_link/sensors/front_hawk/ROS_Camera_Info",
    ):
        prim = stage.GetPrimAtPath(unused_graph)
        if prim and prim.IsValid():
            prim.SetActive(False)

    # Switch front_hawk/left camera from deprecated fisheyePolynomial to pinhole so
    # depth back-projection matches pinhole CameraInfo without warping floor edges,
    # and set official OmniSensorAPI omni:sensor:tickRate (e.g. 20 Hz) to decouple
    # sensor render cadence from 60 Hz physics while preserving full RTX visual realism.
    left_cam_prim = stage.GetPrimAtPath(
        f"{robot_root}/chassis_link/sensors/front_hawk/left/camera_left"
    )
    if left_cam_prim and left_cam_prim.IsValid():
        proj_attr = left_cam_prim.GetAttribute("cameraProjectionType")
        if proj_attr and proj_attr.IsValid():
            proj_attr.Set("pinhole")
        if args.camera_hz > 0:
            left_cam_prim.ApplyAPI("OmniSensorAPI")
            tick_attr = left_cam_prim.GetAttribute("omni:sensor:tickRate")
            if tick_attr and tick_attr.IsValid():
                tick_attr.Set(args.camera_hz)
        print(
            f"[qublox-sim] front_hawk/left/camera_left: projection=pinhole, tickRate={args.camera_hz} Hz (full RTX quality).",
            flush=True,
        )

    cam_graph_path = f"{robot_root}/chassis_link/sensors/front_hawk/left/ROS_Camera_Left"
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
            f"[qublox-sim] Configured front_hawk/left ({args.width}x{args.height}) with RGB + CameraInfo + Depth + Semantics.",
            flush=True,
        )
    else:
        print(f"[qublox-sim] Warning: OmniGraph not found at {cam_graph_path}", flush=True)

    # Decouple 60 Hz physics from rendering_dt (default 30 Hz => 2 physics substeps per render)
    # per NVIDIA Isaac Sim Performance Optimization Handbook to achieve RTF = 1.0
    # without degrading camera RTX visual realism or disabling 3D RTX LiDAR.
    physics_dt = 1.0 / 60.0
    rendering_dt = 1.0 / args.render_hz
    sim_context = SimulationContext(physics_dt=physics_dt, rendering_dt=rendering_dt)
    sim_context.initialize_physics()
    print(
        f"[qublox-sim] SimulationContext configured: physics_dt=1/60s, rendering_dt=1/{args.render_hz:.0f}s (target RTF=1.0).",
        flush=True,
    )

    if not args.no_autoplay:
        sim_context.play()
        print("[qublox-sim] Timeline playing. Press Ctrl+C or close window to exit.", flush=True)

    try:
        next_wall = time.perf_counter()
        while sim_app.is_running():
            if sim_context.is_playing():
                sim_context.step(render=True)
                next_wall += rendering_dt
                sleep_s = next_wall - time.perf_counter()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
                else:
                    # Resync anchor if a frame overran rendering_dt
                    next_wall = time.perf_counter()
            else:
                sim_app.update()
                next_wall = time.perf_counter()
    except KeyboardInterrupt:
        pass
    finally:
        sim_context.stop()
        sim_app.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
