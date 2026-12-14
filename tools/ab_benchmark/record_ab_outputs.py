#!/usr/bin/env python3
"""Record synchronized A/B output snapshots from nvblox or qublox during deterministic rosbag replay.

Writes:
  <out_dir>/manifest.json
  <out_dir>/slices/slice_NNNN.npz
  <out_dir>/meshes/mesh_NNNN.npz
  <out_dir>/overlays/ovl_NNNN.npz
  <out_dir>/dyn_series.json
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image


def _import_msgs(backend: str):
    if backend == "nvblox":
        from nvblox_msgs.msg import DistanceMapSlice, Mesh, VoxelBlockLayer
    else:
        from qublox_msgs.msg import DistanceMapSlice, Mesh, VoxelBlockLayer
    return DistanceMapSlice, Mesh, VoxelBlockLayer


class ABOutputRecorder(Node):
    def __init__(self, backend: str, prefix: str, out_dir: str, interval_s: float) -> None:
        super().__init__("ab_output_recorder")
        self.backend = backend
        self.prefix = prefix.rstrip("/")
        self.out_dir = out_dir
        self.interval_s = interval_s
        for sub in ("slices", "meshes", "overlays"):
            os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

        SliceMsg, MeshMsg, LayerMsg = _import_msgs(backend)
        self.sim_time: float = 0.0
        self.last_slice_save: float = -1e9
        self.last_mesh_save: float = -1e9
        self.last_ovl_save: float = -1e9
        self.last_dyn_save: float = -1e9

        self.slice_idx = 0
        self.mesh_idx = 0
        self.ovl_idx = 0
        self.dyn_series: list[dict[str, Any]] = []

        # Accumulated full mesh block map so incremental updates reconstruct complete mesh at each checkpoint
        self.mesh_blocks: dict[tuple[int, int, int], np.ndarray] = {}
        self.rx_times: dict[str, list[float]] = {"slice": [], "mesh": [], "dyn": [], "overlay": []}

        rel_qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.RELIABLE, durability=QoSDurabilityPolicy.VOLATILE)
        be_qos = QoSProfile(depth=10, reliability=QoSReliabilityPolicy.BEST_EFFORT, durability=QoSDurabilityPolicy.VOLATILE)

        self.create_subscription(Clock, "/clock", self._on_clock, be_qos)
        self.create_subscription(SliceMsg, f"{self.prefix}/combined_map_slice", self._on_slice, rel_qos)
        self.create_subscription(MeshMsg, f"{self.prefix}/mesh", self._on_mesh, rel_qos)
        self.create_subscription(LayerMsg, f"{self.prefix}/dynamic_occupancy_layer", self._on_dyn, rel_qos)
        self.create_subscription(Image, f"{self.prefix}/dynamic_depth_frame_overlay", self._on_overlay, rel_qos)

    def _on_clock(self, msg: Clock) -> None:
        self.sim_time = float(msg.clock.sec) + float(msg.clock.nanosec) * 1e-9

    def _stamp_sec(self, hdr: Any) -> float:
        t = float(hdr.stamp.sec) + float(hdr.stamp.nanosec) * 1e-9
        return t if t > 0.0 else self.sim_time

    def _on_slice(self, msg: Any) -> None:
        self.rx_times["slice"].append(time.monotonic())
        t_sim = self._stamp_sec(msg.header)
        if t_sim - self.last_slice_save < self.interval_s:
            return
        self.last_slice_save = t_sim
        if msg.width == 0 or msg.height == 0:
            return
        arr = np.asarray(msg.data, dtype=np.float32).reshape((int(msg.height), int(msg.width)))
        path = os.path.join(self.out_dir, "slices", f"slice_{self.slice_idx:04d}.npz")
        np.savez_compressed(
            path,
            t_sim=np.float64(t_sim),
            origin_x=np.float64(msg.origin.x),
            origin_y=np.float64(msg.origin.y),
            resolution=np.float64(msg.resolution),
            unknown_value=np.float32(msg.unknown_value),
            data=arr,
        )
        self.slice_idx += 1

    def _on_mesh(self, msg: Any) -> None:
        self.rx_times["mesh"].append(time.monotonic())
        if msg.clear:
            self.mesh_blocks.clear()
        for bidx, blk in zip(msg.block_indices, msg.blocks):
            key = (int(bidx.x), int(bidx.y), int(bidx.z))
            if len(blk.vertices) == 0:
                self.mesh_blocks.pop(key, None)
            else:
                pts = np.array([[v.x, v.y, v.z] for v in blk.vertices], dtype=np.float32)
                self.mesh_blocks[key] = pts

        t_sim = self._stamp_sec(msg.header)
        if t_sim - self.last_mesh_save < self.interval_s or not self.mesh_blocks:
            return
        self.last_mesh_save = t_sim
        all_verts = np.concatenate(list(self.mesh_blocks.values()), axis=0)
        path = os.path.join(self.out_dir, "meshes", f"mesh_{self.mesh_idx:04d}.npz")
        np.savez_compressed(path, t_sim=np.float64(t_sim), vertices=all_verts)
        self.mesh_idx += 1

    def _on_dyn(self, msg: Any) -> None:
        self.rx_times["dyn"].append(time.monotonic())
        t_sim = self._stamp_sec(msg.header)
        if t_sim - self.last_dyn_save < 0.5:
            return
        self.last_dyn_save = t_sim
        xs, ys, zs = [], [], []
        for blk in msg.blocks:
            for c in blk.centers:
                xs.append(c.x)
                ys.append(c.y)
                zs.append(c.z)
        centroid = [round(sum(xs) / len(xs), 4), round(sum(ys) / len(ys), 4), round(sum(zs) / len(zs), 4)] if xs else None
        self.dyn_series.append({"t_sim": round(t_sim, 3), "voxels": len(xs), "centroid": centroid})

    def _on_overlay(self, msg: Image) -> None:
        self.rx_times["overlay"].append(time.monotonic())
        t_sim = self._stamp_sec(msg.header)
        if t_sim - self.last_ovl_save < self.interval_s:
            return
        if msg.encoding != "rgb8":
            return
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if arr.size != int(msg.width) * int(msg.height) * 3:
            return
        self.last_ovl_save = t_sim
        rgb = arr.reshape((int(msg.height), int(msg.width), 3))
        path = os.path.join(self.out_dir, "overlays", f"ovl_{self.ovl_idx:04d}.npz")
        np.savez_compressed(path, t_sim=np.float64(t_sim), rgb=rgb)
        self.ovl_idx += 1

    def flush(self, rate: float, target_stats: dict[str, Any]) -> None:
        hz = {}
        for k, ts in self.rx_times.items():
            if len(ts) >= 2 and (ts[-1] - ts[0]) > 1e-3:
                hz[k] = round((len(ts) - 1) / (ts[-1] - ts[0]), 2)
            else:
                hz[k] = 0.0
        with open(os.path.join(self.out_dir, "dyn_series.json"), "w", encoding="utf-8") as f:
            json.dump(self.dyn_series, f, indent=2)
        manifest = {
            "backend": self.backend,
            "prefix": self.prefix,
            "rate": rate,
            "saved_counts": {
                "slices": self.slice_idx,
                "meshes": self.mesh_idx,
                "overlays": self.ovl_idx,
                "dyn_samples": len(self.dyn_series),
            },
            "hz": hz,
            "target_stats": target_stats,
        }
        with open(os.path.join(self.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
        print(json.dumps(manifest, indent=2), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=("nvblox", "qublox"), required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    stop_flag = {"stop": False}

    def _on_sig(_s, _f):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    rclpy.init()
    node = ABOutputRecorder(args.backend, args.prefix, args.out, args.interval)
    try:
        while rclpy.ok() and not stop_flag["stop"]:
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.flush(args.rate, {})
        node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
