#!/usr/bin/env python3
"""Quantitative cell-by-cell A/B metrics evaluator for nvblox (ref) vs qublox (cand).

Computes:
  - 2D ESDF grid alignment on union world bounds: Free IoU, Occ IoU, Dilated-1 Occ IoU,
    MAE / RMSE / P95 distance error (m), and optional error heatmap PNG.
  - 3D Mesh geometry: Symmetric Chamfer Distance (m) and max AABB axis error (m).
  - Dynamic occupancy: pedestrian centroid error (m) and clear-delay difference (s).
  - Depth mask overlay: RGB MAE and white saturation ratio difference.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import zlib
from typing import Any

import numpy as np

try:
    from scipy.spatial import cKDTree  # type: ignore
except ImportError:
    cKDTree = None


def _write_png_rgb(path: str, rgb: np.ndarray) -> None:
    """Minimal dependency-free RGB PNG writer (rgb: uint8 [H, W, 3])."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


def _dilate_1(mask: np.ndarray) -> np.ndarray:
    """3x3 binary dilation using pure numpy."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    out = np.zeros_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            out |= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return out


def _pair_by_time(ref_items: list[tuple[float, Any]], cand_items: list[tuple[float, Any]], max_dt: float = 0.5):
    pairs = []
    if not ref_items or not cand_items:
        return pairs
    cand_ts = np.array([t for t, _ in cand_items], dtype=np.float64)
    for tr, vr in ref_items:
        idx = int(np.argmin(np.abs(cand_ts - tr)))
        dt = abs(float(cand_ts[idx]) - tr)
        if dt <= max_dt:
            pairs.append((tr, vr, float(cand_ts[idx]), cand_items[idx][1]))
    return pairs


def _load_npz_series(dir_path: str, subdir: str, pattern: str) -> list[tuple[float, str]]:
    files = sorted(glob.glob(os.path.join(dir_path, subdir, pattern)))
    items = []
    for p in files:
        with np.load(p) as z:
            items.append((float(z["t_sim"]), p))
    return items


def _eval_slice_pair(ref_path: str, cand_path: str) -> tuple[dict[str, Any], np.ndarray | None]:
    with np.load(ref_path) as zr, np.load(cand_path) as zc:
        res = float(zr["resolution"])
        rx0, ry0 = float(zr["origin_x"]), float(zr["origin_y"])
        cx0, cy0 = float(zc["origin_x"]), float(zc["origin_y"])
        r_unk, c_unk = float(zr["unknown_value"]), float(zc["unknown_value"])
        rdata = zr["data"].astype(np.float32)
        cdata = zc["data"].astype(np.float32)

    rh, rw = rdata.shape
    ch, cw = cdata.shape
    ux0 = min(rx0, cx0)
    uy0 = min(ry0, cy0)
    ux1 = max(rx0 + rw * res, cx0 + cw * res)
    uy1 = max(ry0 + rh * res, cy0 + ch * res)
    uw = max(1, int(round((ux1 - ux0) / res)))
    uh = max(1, int(round((uy1 - uy0) / res)))

    r_grid = np.full((uh, uw), np.nan, dtype=np.float32)
    c_grid = np.full((uh, uw), np.nan, dtype=np.float32)

    rox, roy = int(round((rx0 - ux0) / res)), int(round((ry0 - uy0) / res))
    cox, coy = int(round((cx0 - ux0) / res)), int(round((cy0 - uy0) / res))

    r_valid_src = np.isfinite(rdata) & (np.abs(rdata - r_unk) > 1e-3)
    c_valid_src = np.isfinite(cdata) & (np.abs(cdata - c_unk) > 1e-3)

    r_sub = np.where(r_valid_src, rdata, np.nan)
    c_sub = np.where(c_valid_src, cdata, np.nan)

    r_grid[roy : roy + rh, rox : rox + rw] = r_sub[: min(rh, uh - roy), : min(rw, uw - rox)]
    c_grid[coy : coy + ch, cox : cox + cw] = c_sub[: min(ch, uh - coy), : min(cw, uw - cox)]

    r_valid = np.isfinite(r_grid)
    c_valid = np.isfinite(c_grid)
    both_valid = r_valid & c_valid

    free_r, free_c = r_valid & (r_grid > 0.0), c_valid & (c_grid > 0.0)
    occ_r, occ_c = r_valid & (r_grid <= 0.0), c_valid & (c_grid <= 0.0)

    free_union = int(np.sum(free_r | free_c))
    free_iou = float(np.sum(free_r & free_c)) / free_union if free_union > 0 else 1.0

    occ_union = int(np.sum(occ_r | occ_c))
    occ_cnt_r = int(np.sum(occ_r))
    occ_cnt_c = int(np.sum(occ_c))
    occ_iou = float(np.sum(occ_r & occ_c)) / occ_union if occ_union > 0 else None

    if occ_cnt_r + occ_cnt_c > 0:
        dil_r, dil_c = _dilate_1(occ_r), _dilate_1(occ_c)
        occ_dil1 = float(np.sum(occ_r & dil_c) + np.sum(occ_c & dil_r)) / float(occ_cnt_r + occ_cnt_c)
    else:
        occ_dil1 = None

    diff_grid = np.full((uh, uw), np.nan, dtype=np.float32)
    if np.any(both_valid):
        diffs = np.abs(c_grid[both_valid] - r_grid[both_valid])
        diff_grid[both_valid] = diffs
        mae = float(np.mean(diffs))
        rmse = float(np.sqrt(np.mean(diffs * diffs)))
        p95 = float(np.percentile(diffs, 95))
    else:
        mae = rmse = p95 = float("nan")

    return (
        {
            "common_valid_cells": int(np.sum(both_valid)),
            "occ_ref_cells": occ_cnt_r,
            "occ_cand_cells": occ_cnt_c,
            "free_iou": round(free_iou, 4),
            "occ_iou": round(occ_iou, 4) if occ_iou is not None else None,
            "occ_dilated1_iou": round(occ_dil1, 4) if occ_dil1 is not None else None,
            "mae_m": round(mae, 4) if math.isfinite(mae) else None,
            "rmse_m": round(rmse, 4) if math.isfinite(rmse) else None,
            "p95_m": round(p95, 4) if math.isfinite(p95) else None,
        },
        diff_grid,
    )


def _render_heatmap(diff_grid: np.ndarray, path: str, vmax: float = 0.5) -> None:
    h, w = diff_grid.shape
    rgb = np.full((h, w, 3), 210, dtype=np.uint8)  # light gray for unknown
    valid = np.isfinite(diff_grid)
    if np.any(valid):
        t = np.clip(diff_grid[valid] / vmax, 0.0, 1.0)
        # 4-stop palette: 0=dark blue (20,40,140), 0.33=cyan (0,200,220), 0.66=yellow (250,220,30), 1.0=red (220,30,30)
        r = np.interp(t, [0.0, 0.33, 0.66, 1.0], [20, 0, 250, 220]).astype(np.uint8)
        g = np.interp(t, [0.0, 0.33, 0.66, 1.0], [40, 200, 220, 30]).astype(np.uint8)
        b = np.interp(t, [0.0, 0.33, 0.66, 1.0], [140, 220, 30, 30]).astype(np.uint8)
        rgb[valid, 0] = r
        rgb[valid, 1] = g
        rgb[valid, 2] = b
    # Flip Y so north (+Y) is up
    _write_png_rgb(path, np.flipud(rgb))


def _nn_mean_dist(a: np.ndarray, b: np.ndarray) -> float:
    if cKDTree is not None:
        tree = cKDTree(b)
        dists, _ = tree.query(a, k=1)
        return float(np.mean(dists))
    # Chunked numpy fallback
    mins = []
    chunk = 512
    for i in range(0, len(a), chunk):
        sub = a[i : i + chunk]
        d2 = np.sum((sub[:, None, :] - b[None, :, :]) ** 2, axis=2)
        mins.append(np.sqrt(np.min(d2, axis=1)))
    return float(np.mean(np.concatenate(mins)))


def _eval_mesh_pair(ref_path: str, cand_path: str, max_pts: int = 8000) -> dict[str, Any]:
    with np.load(ref_path) as zr, np.load(cand_path) as zc:
        vr = zr["vertices"].astype(np.float32)
        vc = zc["vertices"].astype(np.float32)
    if len(vr) == 0 or len(vc) == 0:
        return {"chamfer_m": None, "aabb_max_err_m": None, "ref_verts": len(vr), "cand_verts": len(vc)}
    aabb_r_min, aabb_r_max = vr.min(axis=0), vr.max(axis=0)
    aabb_c_min, aabb_c_max = vc.min(axis=0), vc.max(axis=0)
    aabb_err = float(max(np.max(np.abs(aabb_r_min - aabb_c_min)), np.max(np.abs(aabb_r_max - aabb_c_max))))

    sr = vr[:: max(1, len(vr) // max_pts)][:max_pts]
    sc = vc[:: max(1, len(vc) // max_pts)][:max_pts]
    chamfer = 0.5 * (_nn_mean_dist(sr, sc) + _nn_mean_dist(sc, sr))
    return {
        "chamfer_m": round(chamfer, 4),
        "aabb_max_err_m": round(aabb_err, 4),
        "ref_verts": int(len(vr)),
        "cand_verts": int(len(vc)),
    }


def _eval_dyn_series(ref_dir: str, cand_dir: str) -> dict[str, Any]:
    rp = os.path.join(ref_dir, "dyn_series.json")
    cp = os.path.join(cand_dir, "dyn_series.json")
    if not (os.path.exists(rp) and os.path.exists(cp)):
        return {"paired_samples": 0, "centroid_err_m": None, "clear_delay_diff_s": None}
    with open(rp, "r", encoding="utf-8") as f:
        ref_s = json.load(f)
    with open(cp, "r", encoding="utf-8") as f:
        cand_s = json.load(f)

    errs = []
    cand_pos = [c for c in cand_s if c.get("voxels", 0) > 0 and c.get("centroid") is not None]
    for r in ref_s:
        if r.get("voxels", 0) <= 0 or r.get("centroid") is None or not cand_pos:
            continue
        best = min(cand_pos, key=lambda c: abs(c["t_sim"] - r["t_sim"]))
        if abs(best["t_sim"] - r["t_sim"]) <= 0.5:
            d = math.dist(r["centroid"], best["centroid"])
            errs.append(d)

    def _clear_time(series: list[dict[str, Any]]) -> float | None:
        seen_pos = False
        for entry in series:
            if entry.get("voxels", 0) > 0:
                seen_pos = True
            elif seen_pos and entry.get("voxels", 0) == 0:
                return float(entry["t_sim"])
        return None

    tr_clr, tc_clr = _clear_time(ref_s), _clear_time(cand_s)
    clr_diff = round(abs(tc_clr - tr_clr), 3) if (tr_clr is not None and tc_clr is not None) else None
    return {
        "paired_samples": len(errs),
        "centroid_err_m": round(float(np.mean(errs)), 4) if errs else None,
        "clear_delay_diff_s": clr_diff,
    }


def _eval_overlays(ref_dir: str, cand_dir: str) -> dict[str, Any]:
    ref_o = _load_npz_series(ref_dir, "overlays", "ovl_*.npz")
    cand_o = _load_npz_series(cand_dir, "overlays", "ovl_*.npz")
    pairs = _pair_by_time(ref_o, cand_o, max_dt=0.5)
    maes, sat_diffs = [], []
    for _, rp, _, cp in pairs:
        with np.load(rp) as zr, np.load(cp) as zc:
            rr, rc = zr["rgb"].astype(np.float32), zc["rgb"].astype(np.float32)
        if rr.shape != rc.shape:
            continue
        maes.append(float(np.mean(np.abs(rr - rc))))
        sat_r = float(np.mean(np.all(rr >= 254.0, axis=2)))
        sat_c = float(np.mean(np.all(rc >= 254.0, axis=2)))
        sat_diffs.append(abs(sat_r - sat_c))
    return {
        "paired_frames": len(maes),
        "rgb_mae": round(float(np.mean(maes)), 3) if maes else None,
        "white_sat_diff": round(float(np.mean(sat_diffs)), 4) if sat_diffs else None,
    }


def evaluate(ref_dir: str, cand_dir: str, heatmap_path: str | None = None) -> dict[str, Any]:
    ref_mp = os.path.join(ref_dir, "manifest.json")
    cand_mp = os.path.join(cand_dir, "manifest.json")
    ref_m = {}
    if os.path.exists(ref_mp):
        with open(ref_mp, "r", encoding="utf-8") as f:
            ref_m = json.load(f)
    cand_m = {}
    if os.path.exists(cand_mp):
        with open(cand_mp, "r", encoding="utf-8") as f:
            cand_m = json.load(f)

    # 1. Slices
    s_pairs = _pair_by_time(_load_npz_series(ref_dir, "slices", "slice_*.npz"), _load_npz_series(cand_dir, "slices", "slice_*.npz"))
    s_metrics = []
    last_diff = None
    for _, rp, _, cp in s_pairs:
        m, dg = _eval_slice_pair(rp, cp)
        s_metrics.append(m)
        last_diff = dg
    if heatmap_path and last_diff is not None:
        _render_heatmap(last_diff, heatmap_path)

    def _avg(lst: list[dict], key: str) -> float | None:
        vals = [x[key] for x in lst if x.get(key) is not None]
        return round(float(np.mean(vals)), 4) if vals else None

    slice_summary = {
        "paired_checkpoints": len(s_metrics),
        "mean_free_iou": _avg(s_metrics, "free_iou"),
        "mean_occ_iou": _avg(s_metrics, "occ_iou"),
        "mean_occ_dilated1_iou": _avg(s_metrics, "occ_dilated1_iou"),
        "mean_mae_m": _avg(s_metrics, "mae_m"),
        "mean_rmse_m": _avg(s_metrics, "rmse_m"),
        "mean_p95_m": _avg(s_metrics, "p95_m"),
        "final_checkpoint": s_metrics[-1] if s_metrics else None,
    }

    # 2. Meshes
    m_pairs = _pair_by_time(_load_npz_series(ref_dir, "meshes", "mesh_*.npz"), _load_npz_series(cand_dir, "meshes", "mesh_*.npz"))
    m_metrics = [_eval_mesh_pair(rp, cp) for _, rp, _, cp in m_pairs]
    mesh_summary = {
        "paired_checkpoints": len(m_metrics),
        "mean_chamfer_m": _avg(m_metrics, "chamfer_m"),
        "mean_aabb_max_err_m": _avg(m_metrics, "aabb_max_err_m"),
        "final_checkpoint": m_metrics[-1] if m_metrics else None,
    }

    # 3. Dynamic & Overlays
    dyn_summary = _eval_dyn_series(ref_dir, cand_dir)
    ovl_summary = _eval_overlays(ref_dir, cand_dir)

    # 4. Threshold evaluation
    checks = []
    def chk(name: str, val: float | None, op: str, thr: float) -> None:
        if val is None:
            checks.append({"metric": name, "value": None, "threshold": f"{op} {thr}", "status": "SKIP"})
            return
        ok = (val >= thr) if op == ">=" else (val <= thr)
        checks.append({"metric": name, "value": val, "threshold": f"{op} {thr}", "status": "PASS" if ok else "FAIL"})

    chk("ESDF Free IoU", slice_summary["mean_free_iou"], ">=", 0.90)
    chk("ESDF Occ Dilated-1 IoU", slice_summary["mean_occ_dilated1_iou"], ">=", 0.88)
    chk("ESDF MAE (m)", slice_summary["mean_mae_m"], "<=", 0.05)
    chk("ESDF RMSE (m)", slice_summary["mean_rmse_m"], "<=", 0.10)
    chk("Mesh Chamfer (m)", mesh_summary["mean_chamfer_m"], "<=", 0.05)
    chk("Depth Overlay RGB MAE", ovl_summary["rgb_mae"], "<=", 5.0)
    chk("Dynamic Centroid Err (m)", dyn_summary["centroid_err_m"], "<=", 0.25)

    statuses = [c["status"] for c in checks if c["status"] != "SKIP"]
    overall = "PASS" if (statuses and all(s == "PASS" for s in statuses)) else ("FAIL" if "FAIL" in statuses else "SKIP")

    return {
        "overall": overall,
        "ref_manifest": ref_m,
        "cand_manifest": cand_m,
        "esdf": slice_summary,
        "mesh": mesh_summary,
        "dynamic": dyn_summary,
        "overlay": ovl_summary,
        "checks": checks,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heatmap", default=None)
    args = ap.parse_args()

    rep = evaluate(args.ref, args.cand, args.heatmap)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)

    print("| Metric | Value | Threshold | Status |")
    print("| :--- | :---: | :---: | :---: |")
    for c in rep["checks"]:
        print(f"| {c['metric']} | {c['value']} | `{c['threshold']}` | **{c['status']}** |")
    print(f"\nOverall: **{rep['overall']}**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
