#!/usr/bin/env python3
"""Plot BEV segmentation from inference outputs.

This script converts detection inference boxes from result.pkl into semantic
segmentation-like BEV rasters (pixel projection) with one color per class.
It can export:
1) segmentation-only images in local BEV coordinates
2) segmentation overlaid on a global static map using robot pose

Expected inference format (OpenPCDet result.pkl):
    list[dict] with keys:
      - frame_id
      - name (class names)
      - score
      - boxes_lidar (..., >=7) where first 7 = x y z l w h yaw

Example:
    python tools/plot_inference_segmentation.py \
      --result_pkl output/cfgs/custom_models/bev_record_unitr/default/eval/epoch_100/val/default/result.pkl \
      --dataset_root data/bev_dataset/record_2025-10-15_09-54-30 \
      --mode both
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_CLASSES = ["carga", "estrutura", "humano", "maquina", "navegavel", "obstrucao"]
DEFAULT_COLORS_BGR = {
    "carga": (0, 140, 255),        # orange
    "estrutura": (255, 0, 255),    # magenta
    "humano": (60, 220, 20),       # green
    "maquina": (255, 70, 70),      # red-ish
    "navegavel": (255, 200, 0),    # cyan-yellow
    "obstrucao": (140, 70, 20),    # brown
}


def parse_range(text: str) -> Tuple[float, float]:
    parts = [x.strip() for x in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Invalid range '{text}', expected 'min,max'")
    return float(parts[0]), float(parts[1])


def load_results(result_pkl: Path) -> List[dict]:
    with open(result_pkl, "rb") as f:
        results = pickle.load(f)
    if not isinstance(results, list):
        raise TypeError(f"Expected list in {result_pkl}, got {type(results)}")
    return results


def box_corners_xy(x: float, y: float, l: float, w: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    local = np.array(
        [[l / 2.0, w / 2.0], [l / 2.0, -w / 2.0], [-l / 2.0, -w / 2.0], [-l / 2.0, w / 2.0]],
        dtype=np.float32,
    )
    return local @ rot.T + np.array([x, y], dtype=np.float32)


def local_xy_to_px(corners_xy: np.ndarray, xlim: Tuple[float, float], ylim: Tuple[float, float], m_per_px: float):
    xmin, xmax = xlim
    ymin, ymax = ylim
    px = (corners_xy[:, 0] - xmin) / m_per_px
    py = (ymax - corners_xy[:, 1]) / m_per_px
    return np.stack([px, py], axis=1)


def map_xy_to_px(corners_xy: np.ndarray, origin_xy: Tuple[float, float], resolution: float, map_h: int):
    ox, oy = origin_xy
    px = (corners_xy[:, 0] - ox) / resolution
    py = map_h - 1.0 - (corners_xy[:, 1] - oy) / resolution
    return np.stack([px, py], axis=1)


def draw_legend(image: np.ndarray, class_order: Sequence[str], class_colors: Dict[str, Tuple[int, int, int]]):
    pad = 260
    h, w = image.shape[:2]
    canvas = np.full((h, w + pad, 3), 255, dtype=np.uint8)
    canvas[:, :w] = image

    x0, y0 = w + 15, 25
    cv2.putText(canvas, "Classes", (x0, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 30), 2, cv2.LINE_AA)
    y = y0 + 28
    for cls in class_order:
        color = class_colors[cls]
        cv2.rectangle(canvas, (x0, y - 13), (x0 + 24, y + 7), color, thickness=-1)
        cv2.rectangle(canvas, (x0, y - 13), (x0 + 24, y + 7), (20, 20, 20), thickness=1)
        cv2.putText(canvas, cls, (x0 + 34, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (20, 20, 20), 1, cv2.LINE_AA)
        y += 28
    return canvas


def load_map(map_dir: Path):
    yaml_path = map_dir / "static_map.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Map yaml not found: {yaml_path}")

    data = {}
    for line in yaml_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        data[k.strip()] = v.strip()

    image_name = data.get("image", "static_map.pgm")
    image_path = (map_dir / image_name).resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Map image not found: {image_path}")

    map_gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if map_gray is None:
        raise RuntimeError(f"Failed to read map image: {image_path}")
    map_bgr = cv2.cvtColor(map_gray, cv2.COLOR_GRAY2BGR)

    origin_text = data.get("origin", "[-75.0, -75.0, 0.0]").strip()
    origin_text = origin_text.replace("[", "").replace("]", "")
    origin_parts = [x.strip() for x in origin_text.split(",")]
    if len(origin_parts) < 2:
        raise ValueError(f"Invalid map origin in yaml: {data.get('origin')}")
    origin_xy = (float(origin_parts[0]), float(origin_parts[1]))
    resolution = float(data.get("resolution", "0.05"))
    return map_bgr, origin_xy, resolution


def load_ego_poses(matrix_json: Path):
    raw = json.loads(matrix_json.read_text())
    if not isinstance(raw, list):
        raise TypeError(f"Expected list in {matrix_json}, got {type(raw)}")

    ts = []
    poses = []
    for row in raw:
        if not isinstance(row, dict):
            continue
        if "timestamp" not in row or "ego_pose" not in row:
            continue
        t = float(row["timestamp"])
        pose = np.asarray(row["ego_pose"], dtype=np.float64)
        if pose.shape != (4, 4):
            continue
        ts.append(t)
        poses.append(pose)

    if not ts:
        raise RuntimeError(f"No valid ego poses found in {matrix_json}")
    ts_arr = np.asarray(ts, dtype=np.float64)
    order = np.argsort(ts_arr)
    ts_arr = ts_arr[order]
    poses = [poses[i] for i in order]
    return ts_arr, poses


def nearest_pose(frame_ts: float, pose_ts: np.ndarray, poses: List[np.ndarray], max_dt: float):
    idx = int(np.searchsorted(pose_ts, frame_ts))
    cands = []
    if idx < pose_ts.size:
        cands.append(idx)
    if idx > 0:
        cands.append(idx - 1)
    if not cands:
        return None

    best = min(cands, key=lambda i: abs(float(pose_ts[i] - frame_ts)))
    dt = abs(float(pose_ts[best] - frame_ts))
    if dt > max_dt:
        return None
    return poses[best]


def transform_points_xy(T: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    pts_h = np.concatenate([pts_xy, np.zeros((pts_xy.shape[0], 1), dtype=np.float64), np.ones((pts_xy.shape[0], 1), dtype=np.float64)], axis=1)
    out = (T @ pts_h.T).T
    return out[:, :2].astype(np.float32)


def choose_pose_direction(T: np.ndarray, corners_xy_local: np.ndarray, map_bounds: Tuple[float, float, float, float]):
    xmin, xmax, ymin, ymax = map_bounds
    c1 = transform_points_xy(T, corners_xy_local)
    c2 = transform_points_xy(np.linalg.inv(T), corners_xy_local)

    def ratio_in_bounds(arr):
        mask = (arr[:, 0] >= xmin) & (arr[:, 0] <= xmax) & (arr[:, 1] >= ymin) & (arr[:, 1] <= ymax)
        return float(mask.mean())

    r1 = ratio_in_bounds(c1)
    r2 = ratio_in_bounds(c2)
    return (T if r1 >= r2 else np.linalg.inv(T)), (r1 >= r2)


def build_parser():
    parser = argparse.ArgumentParser(description="Plot segmentation from inference boxes")
    parser.add_argument("--result_pkl", type=str, required=True, help="Path to inference result.pkl")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="data/bev_dataset/record_2025-10-15_09-54-30",
        help="Dataset root for outputs and optional defaults",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Output dir. Default: <dataset_root>/debug_vis/inference_seg",
    )
    parser.add_argument("--mode", type=str, default="both", choices=["seg_only", "seg_map", "both"])
    parser.add_argument("--score_thresh", type=float, default=0.1)
    parser.add_argument("--max_frames", type=int, default=0, help="0 means all")

    parser.add_argument("--xlim", type=str, default="-75.2,75.2")
    parser.add_argument("--ylim", type=str, default="-75.2,75.2")
    parser.add_argument("--local_m_per_px", type=float, default=0.1)
    parser.add_argument("--background_color", type=str, default="0,0,0", help="B,G,R for seg-only background")

    parser.add_argument(
        "--map_dir",
        type=str,
        default="",
        help="Path to map directory with static_map.yaml/pgm. Default uses dataset_root/data/mapa_plastipak",
    )
    parser.add_argument(
        "--matrix_json",
        type=str,
        default="",
        help="Path to matrizes_finais_bev.json. Default uses dataset_root/matrizes_finais_bev.json",
    )
    parser.add_argument("--pose_max_dt", type=float, default=0.25)
    parser.add_argument("--map_alpha", type=float, default=0.55, help="Overlay alpha in [0,1]")
    parser.add_argument("--no_legend", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    dataset_root = Path(args.dataset_root).resolve()
    result_pkl = Path(args.result_pkl).resolve()
    if not result_pkl.exists():
        raise FileNotFoundError(f"result_pkl not found: {result_pkl}")

    output_dir = Path(args.output_dir).resolve() if args.output_dir else (dataset_root / "debug_vis" / "inference_seg")
    output_dir.mkdir(parents=True, exist_ok=True)

    xlim = parse_range(args.xlim)
    ylim = parse_range(args.ylim)
    m_per_px = float(args.local_m_per_px)
    xmin, xmax = xlim
    ymin, ymax = ylim
    local_w = int(np.ceil((xmax - xmin) / m_per_px))
    local_h = int(np.ceil((ymax - ymin) / m_per_px))
    if local_w <= 0 or local_h <= 0:
        raise ValueError(f"Invalid local image shape from xlim={xlim}, ylim={ylim}, m_per_px={m_per_px}")

    bg = tuple(int(x) for x in args.background_color.split(","))
    if len(bg) != 3:
        raise ValueError("background_color must be B,G,R")

    class_colors = dict(DEFAULT_COLORS_BGR)
    class_order = list(DEFAULT_CLASSES)

    map_bgr = None
    map_origin = None
    map_res = None
    pose_ts = None
    poses = None
    map_bounds = None
    if args.mode in ("seg_map", "both"):
        map_dir = Path(args.map_dir).resolve() if args.map_dir else (dataset_root / "data" / "mapa_plastipak").resolve()
        matrix_json = Path(args.matrix_json).resolve() if args.matrix_json else (dataset_root / "matrizes_finais_bev.json").resolve()
        map_bgr, map_origin, map_res = load_map(map_dir)
        pose_ts, poses = load_ego_poses(matrix_json)
        mh, mw = map_bgr.shape[:2]
        ox, oy = map_origin
        map_bounds = (ox, ox + mw * map_res, oy, oy + mh * map_res)

    results = load_results(result_pkl)
    if args.max_frames > 0:
        results = results[: args.max_frames]

    seg_only_dir = output_dir / "seg_only"
    seg_map_dir = output_dir / "seg_plus_map"
    if args.mode in ("seg_only", "both"):
        seg_only_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("seg_map", "both"):
        seg_map_dir.mkdir(parents=True, exist_ok=True)

    pose_dir_mode_true = 0
    pose_dir_mode_false = 0
    processed = 0
    skipped_pose = 0

    for idx, pred in enumerate(results, start=1):
        frame_id = str(pred.get("frame_id", f"{idx:06d}"))
        names = np.asarray(pred.get("name", []))
        scores = np.asarray(pred.get("score", []), dtype=np.float32)
        boxes = np.asarray(pred.get("boxes_lidar", []), dtype=np.float32)
        if boxes.size == 0 or names.size == 0:
            continue

        if boxes.ndim != 2 or boxes.shape[1] < 7:
            continue

        seg_canvas = np.full((local_h, local_w, 3), bg, dtype=np.uint8)
        keep = np.where(scores >= args.score_thresh)[0]
        if keep.size > 0:
            keep = keep[np.argsort(scores[keep])]  # low first, high last

        map_canvas = None
        T_map_base = None
        if args.mode in ("seg_map", "both"):
            frame_ts = None
            try:
                frame_ts = float(frame_id)
            except Exception:
                frame_ts = None
            if frame_ts is not None:
                T_map_base = nearest_pose(frame_ts, pose_ts, poses, args.pose_max_dt)
            if T_map_base is None:
                skipped_pose += 1
                map_canvas = map_bgr.copy()
            else:
                map_canvas = map_bgr.copy()

        for i in keep:
            cls_name = str(names[i])
            if cls_name not in class_colors:
                class_colors[cls_name] = (200, 200, 200)
                if cls_name not in class_order:
                    class_order.append(cls_name)
            color = class_colors[cls_name]

            x, y, _z, l, w, _h, yaw = boxes[i, :7]
            corners_local = box_corners_xy(float(x), float(y), float(l), float(w), float(yaw))

            # Local BEV segmentation
            poly_local = local_xy_to_px(corners_local, xlim, ylim, m_per_px).round().astype(np.int32)
            cv2.fillPoly(seg_canvas, [poly_local], color=color)

            # Global map overlay
            if map_canvas is not None and T_map_base is not None:
                T_use, used_direct = choose_pose_direction(T_map_base, corners_local, map_bounds)
                if used_direct:
                    pose_dir_mode_true += 1
                else:
                    pose_dir_mode_false += 1
                corners_map_xy = transform_points_xy(T_use, corners_local)
                poly_map = map_xy_to_px(corners_map_xy, map_origin, map_res, map_canvas.shape[0]).round().astype(np.int32)
                overlay = map_canvas.copy()
                cv2.fillPoly(overlay, [poly_map], color=color)
                cv2.polylines(overlay, [poly_map], isClosed=True, color=(20, 20, 20), thickness=1)
                map_canvas = cv2.addWeighted(overlay, float(args.map_alpha), map_canvas, 1.0 - float(args.map_alpha), 0.0)

        if not args.no_legend:
            seg_canvas = draw_legend(seg_canvas, class_order, class_colors)
            if map_canvas is not None:
                map_canvas = draw_legend(map_canvas, class_order, class_colors)

        if args.mode in ("seg_only", "both"):
            cv2.imwrite(str(seg_only_dir / f"{frame_id}.png"), seg_canvas)
        if args.mode in ("seg_map", "both"):
            cv2.imwrite(str(seg_map_dir / f"{frame_id}.png"), map_canvas)

        processed += 1
        if processed % 10 == 0:
            print(f"[{processed}/{len(results)}] frame={frame_id}")

    print("\nDone.")
    print(f"- Processed frames: {processed}")
    if args.mode in ("seg_only", "both"):
        print(f"- Seg-only output: {seg_only_dir}")
    if args.mode in ("seg_map", "both"):
        print(f"- Seg+map output: {seg_map_dir}")
        print(f"- Frames without valid pose match: {skipped_pose}")
        print(f"- Pose direction usage (T vs inv(T)): {pose_dir_mode_true} vs {pose_dir_mode_false}")


if __name__ == "__main__":
    main()
