#!/usr/bin/env python3
"""Unit tests for evaluate_ab_metrics.py."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import numpy as np

from evaluate_ab_metrics import evaluate


def _make_run(root: str, esdf_bias: float = 0.0, mesh_shift: float = 0.0, ovl_bias: int = 0) -> None:
    for sub in ("slices", "meshes", "overlays"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"backend": "test", "rate": 1.0, "hz": {"slice": 5.0}, "target_stats": {}}, f)

    grid = np.full((20, 20), -1000.0, dtype=np.float32)
    grid[2:18, 2:18] = 0.5 + esdf_bias
    grid[8:12, 8:12] = -0.1
    np.savez(
        os.path.join(root, "slices", "slice_0000.npz"),
        t_sim=np.float64(2.0),
        origin_x=np.float64(0.0),
        origin_y=np.float64(0.0),
        resolution=np.float64(0.05),
        unknown_value=np.float32(-1000.0),
        data=grid,
    )

    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    verts = verts + np.array([mesh_shift, 0.0, 0.0], dtype=np.float32)
    np.savez(os.path.join(root, "meshes", "mesh_0000.npz"), t_sim=np.float64(2.0), vertices=verts)

    rgb = np.full((16, 16, 3), 100 + ovl_bias, dtype=np.uint8)
    np.savez(os.path.join(root, "overlays", "ovl_0000.npz"), t_sim=np.float64(2.0), rgb=rgb)

    with open(os.path.join(root, "dyn_series.json"), "w", encoding="utf-8") as f:
        json.dump([{"t_sim": 2.0, "voxels": 10, "centroid": [1.0 + mesh_shift, 0.0, 0.5]}], f)


class TestEvaluateABMetrics(unittest.TestCase):
    def test_identical_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r, c = os.path.join(td, "ref"), os.path.join(td, "cand")
            _make_run(r)
            _make_run(c)
            rep = evaluate(r, c)
            self.assertEqual(rep["overall"], "PASS")
            self.assertEqual(rep["esdf"]["mean_free_iou"], 1.0)
            self.assertEqual(rep["esdf"]["mean_occ_iou"], 1.0)
            self.assertEqual(rep["esdf"]["mean_mae_m"], 0.0)
            self.assertEqual(rep["esdf"]["mean_rmse_m"], 0.0)
            self.assertEqual(rep["mesh"]["mean_chamfer_m"], 0.0)
            self.assertEqual(rep["overlay"]["rgb_mae"], 0.0)

    def test_known_bias_and_heatmap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            r, c = os.path.join(td, "ref"), os.path.join(td, "cand")
            hm = os.path.join(td, "diff.png")
            _make_run(r, esdf_bias=0.0, mesh_shift=0.0, ovl_bias=0)
            _make_run(c, esdf_bias=0.05, mesh_shift=0.05, ovl_bias=3)
            rep = evaluate(r, c, heatmap_path=hm)
            self.assertTrue(os.path.exists(hm))
            with open(hm, "rb") as f:
                self.assertEqual(f.read(8), b"\x89PNG\r\n\x1a\n")
            self.assertAlmostEqual(rep["mesh"]["mean_chamfer_m"], 0.05, places=3)
            self.assertAlmostEqual(rep["dynamic"]["centroid_err_m"], 0.05, places=3)
            self.assertAlmostEqual(rep["overlay"]["rgb_mae"], 3.0, places=2)
            self.assertGreater(rep["esdf"]["mean_rmse_m"], 0.04)
            self.assertLessEqual(rep["esdf"]["mean_rmse_m"], 0.051)


if __name__ == "__main__":
    unittest.main()
