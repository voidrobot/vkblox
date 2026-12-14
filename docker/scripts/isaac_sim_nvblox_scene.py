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
import os
import signal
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
        help=(
            "Asset-root-relative USD path "
            "(default: /Isaac/Samples/NvBlox/nvblox_sample_scene.usd)."
        ),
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
        help=(
            "Front camera OmniSensorAPI omni:sensor:tickRate in Hz "
            "(default: 20.0; preserves full RTX quality)."
        ),
    )
    parser.add_argument(
        "--render-hz",
        type=float,
        default=30.0,
        help=(
            "Target rendering frequency in Hz decoupled from 60 Hz physics "
            "(default: 30.0 => 2 physics substeps/render for RTF 1.0)."
        ),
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
    import omni.client
    import omni.graph.core as og
    import omni.kit.commands
    from isaacsim.core.api import SimulationContext
    from isaacsim.core.experimental.utils.app import enable_extension
    from isaacsim.core.experimental.utils.stage import is_stage_loading
    from isaacsim.storage.native import get_assets_root_path
    from pxr import Gf, Usd, UsdGeom

    enable_extension("isaacsim.ros2.bridge")
    if not args.no_people:
        enable_extension("isaacsim.replicator.agent.core")
    sim_app.update()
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

    # Always disable legacy /World/Humans (101-joint skeleton incompatible with 81-joint
    # Biped_Setup clips in Isaac Sim 6.2.0, which caused T-pose sliding) and replace all
    # warehouse pedestrians with official Isaac Sim 6.2.0 Actor SDG characters +
    # HumanMotionLibrary.usd so every person walks naturally with full skeletal animation.
    humans_prim = stage.GetPrimAtPath("/World/Humans")
    if humans_prim and humans_prim.IsValid():
        humans_prim.SetActive(False)
        print(
            "[qublox-sim] Disabled legacy /World/Humans "
            "(replacing with Isaac Sim 6.2.0 Actor SDG characters).",
            flush=True,
        )

    if not args.no_people:
        try:
            import omni.anim.navigation.core as nav  # noqa: PLC0415
            from isaacsim.core.experimental.utils.semantics import add_labels  # noqa: PLC0415
            from isaacsim.replicator.agent.schema import (  # noqa: PLC0415
                IRA_CHARACTER_API,
                PATROL_PATH_POINTS,
                PATROL_PRIM_TYPE,
                PATROL_SPEED_RANGE,
            )
            from omni.metropolis.schema import METRO_AGENT_ROUTINES  # noqa: PLC0415
            from omni.metropolis.utils.isaac_sim_util import resolve_asset_path  # noqa: PLC0415

            chars_dir = assets_root + "/Isaac/People/Characters"
            preferred_dirs = [
                "male_adult_construction_01_new",
                "female_adult_police_01_new",
                "M_Medical_01",
                "F_Business_02",
                "F_Medical_01",
            ]
            char_usds = []
            for d in preferred_dirs:
                _, entries = omni.client.list(f"{chars_dir}/{d}")
                for entry in entries:
                    if entry.relative_path.endswith(".usd"):
                        char_usds.append(f"{chars_dir}/{d}/{entry.relative_path}")
                        break

            stage.DefinePrim("/World/Characters", "Xform")
            ml_url = resolve_asset_path("Isaac/People/MotionLibrary/HumanMotionLibrary.usd")
            omni.kit.commands.execute(
                "CreatePayloadCommand",
                usd_context=omni.usd.get_context(),
                path_to="/World/HumanMotionLibrary",
                asset_path=ml_url,
                prim_path=None,
                instanceable=False,
                select_prim=False,
            )
            sim_app.update()

            # Replace all 5 warehouse humans at their original corridor regions with patrol routes
            pedestrian_specs = [
                (
                    "worker_main_east",
                    (0.45, 4.4, 0.0),
                    [(0.45, 13.0, 0.0), (0.45, 3.0, 0.0)],
                    (0.8, 1.0),
                ),
                (
                    "worker_main_west",
                    (-0.55, 6.2, 0.0),
                    [(-0.55, 3.5, 0.0), (-0.55, 12.5, 0.0)],
                    (0.75, 0.95),
                ),
                (
                    "worker_mid_aisle",
                    (-4.40, 4.1, 0.0),
                    [(-4.40, 12.5, 0.0), (-4.40, 3.0, 0.0)],
                    (0.75, 0.95),
                ),
                (
                    "worker_north_west",
                    (-8.68, 25.2, 0.0),
                    [(-8.68, 25.2, 0.0), (-2.0, 25.2, 0.0)],
                    (0.75, 0.95),
                ),
                (
                    "worker_north_mid",
                    (-6.81, 26.2, 0.0),
                    [(-6.81, 26.2, 0.0), (-6.81, 18.0, 0.0)],
                    (0.75, 0.95),
                ),
            ]

            skel_paths = []
            tagged = 0
            for idx, (name, spawn_xyz, waypoints, speed_range) in enumerate(pedestrian_specs):
                if not char_usds:
                    break
                asset_url = char_usds[idx % len(char_usds)]
                c_path = f"/World/Characters/{name}"
                omni.kit.commands.execute(
                    "CreatePayloadCommand",
                    usd_context=omni.usd.get_context(),
                    path_to=c_path,
                    asset_path=asset_url,
                    prim_path=None,
                    instanceable=False,
                    select_prim=False,
                )
                sim_app.update()
                c_prim = stage.GetPrimAtPath(c_path)
                if not c_prim or not c_prim.IsValid():
                    continue
                UsdGeom.XformCommonAPI(c_prim).SetTranslate(Gf.Vec3d(*spawn_xyz))
                skel_roots = [p for p in Usd.PrimRange(c_prim) if p.GetTypeName() == "SkelRoot"]
                if skel_roots:
                    sr = skel_roots[0]
                    omni.kit.commands.execute(
                        "ApplyBehaviorAgentAPICommand",
                        skelroot_prim_paths=[sr.GetPath()],
                        motion_library_prim_path="/World/HumanMotionLibrary",
                        motion_library_skeleton_rig="Human",
                    )
                    sim_app.update()
                    sr.ApplyAPI(IRA_CHARACTER_API)
                    patrol_prim = stage.DefinePrim(f"{sr.GetPath()}/patrol", PATROL_PRIM_TYPE)
                    patrol_prim.GetAttribute(PATROL_SPEED_RANGE).Set(Gf.Vec2f(*speed_range))
                    patrol_prim.GetAttribute(PATROL_PATH_POINTS).Set(
                        [Gf.Vec3f(*pt) for pt in waypoints]
                    )
                    sr.GetRelationship(METRO_AGENT_ROUTINES).SetTargets([patrol_prim.GetPath()])
                    skel_paths.append(name)
                for prim in Usd.PrimRange(c_prim):
                    if prim.GetTypeName() in ("Mesh", "SkelRoot", "Xform"):
                        add_labels(prim, labels=["person"], taxonomy="class")
                        tagged += 1

            sim_app.update()
            inav = nav.acquire_interface()
            inav.start_navmesh_baking_and_wait()
            print(
                f"[qublox-sim] Spawned {len(skel_paths)} official 6.2.0 walking pedestrians "
                f"({skel_paths}), NavMesh={inav.get_navmesh() is not None}, "
                f"'person' labels={tagged}.",
                flush=True,
            )
        except Exception as exc:
            print(f"[qublox-sim] Warning: failed to spawn 6.2.0 pedestrians: {exc}", flush=True)

    # Explicitly disable unused RenderProduct nodes (2D LiDARs, non-front Hawk cameras,
    # Owl cameras, stereo CameraInfo) per NVIDIA benchmark_robots_nova_carter_ros2.py,
    # while keeping front_hawk/left and the 3D RTX LiDAR (XT_32) active.
    robot_root = "/World/carter_nvblox_ros"
    keep_render_products = {
        (
            f"{robot_root}/chassis_link/sensors/front_hawk/left/"
            "ROS_Camera_Left/left_camera_render_product"
        ),
        f"{robot_root}/chassis_link/sensors/XT_32/ROS_LidarRTX/RenderProduct",
    }
    active_rps = []
    disabled_rps = []
    robot_prim = stage.GetPrimAtPath(robot_root)
    if robot_prim and robot_prim.IsValid():
        for prim in Usd.PrimRange(robot_prim):
            en_attr = prim.GetAttribute("inputs:enabled")
            if en_attr and en_attr.IsValid() and (
                "render_product" in prim.GetName().lower()
                or "renderproduct" in prim.GetName().lower()
            ):
                p_str = str(prim.GetPath())
                if (
                    p_str in keep_render_products
                    or ("lidar" in p_str.lower() and "xt_32" in p_str.lower())
                ):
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
            "[qublox-sim] front_hawk/left/camera_left: projection=pinhole, "
            f"tickRate={args.camera_hz} Hz (full RTX quality).",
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
                    (
                        "left_camera_publish_semantics.inputs:semanticLabelsTopicName",
                        "semantics/semantic_labels",
                    ),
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
            f"[qublox-sim] Configured front_hawk/left ({args.width}x{args.height}) "
            "with RGB + CameraInfo + Depth + Semantics.",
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
        "[qublox-sim] SimulationContext configured: physics_dt=1/60s, "
        f"rendering_dt=1/{args.render_hz:.0f}s (target RTF=1.0).",
        flush=True,
    )

    pid_file = "/tmp/qublox_sim.pid"
    seq_file = "/tmp/qublox_sim_reset.seq"
    reset_seq = 0
    reset_requested = False

    def _on_sigusr1(_signum: int, _frame: object) -> None:
        nonlocal reset_requested
        reset_requested = True

    with open(pid_file, "w", encoding="utf-8") as f:
        f.write(f"{os.getpid()}\n")
    with open(seq_file, "w", encoding="utf-8") as f:
        f.write(f"{reset_seq}\n")
    signal.signal(signal.SIGUSR1, _on_sigusr1)

    if not args.no_autoplay:
        sim_context.play()
        print("[qublox-sim] Timeline playing. Press Ctrl+C or close window to exit.", flush=True)

    try:
        next_wall = time.perf_counter()
        while sim_app.is_running():
            if reset_requested:
                reset_requested = False
                print(
                    "[qublox-sim] SIGUSR1 received: resetting simulation (stop -> play)...",
                    flush=True,
                )
                sim_context.stop()
                for _ in range(5):
                    sim_app.update()
                sim_context.play()
                sim_app.update()
                reset_seq += 1
                with open(seq_file, "w", encoding="utf-8") as f:
                    f.write(f"{reset_seq}\n")
                next_wall = time.perf_counter()
                print(
                    f"[qublox-sim] Simulation reset #{reset_seq} complete "
                    "(timeline playing from t=0).",
                    flush=True,
                )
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
        for path in (pid_file, seq_file):
            try:
                os.remove(path)
            except OSError:
                pass
        sim_context.stop()
        sim_app.close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
