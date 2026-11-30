#!/usr/bin/env python3
"""Visualize the full data pipeline for a single frame in 6 panels.

Panels:
  1. Raw point cloud — top-down, coloured by Z height
  2. Points filtered to POINT_CLOUD_RANGE (removed points in red)
  3. Voxel BEV occupancy grid (XY plane, log-count heatmap)
  4. Z distribution — histogram of all points vs. box Z centroids
  5. GT boxes on filtered points — BEV with oriented boxes and class labels
  6. Per-class box dimension scatter (l vs w) for the whole split

Usage:
  python tools/plot_pipeline_stages.py \\
    --data_root data/bev_dataset/record_2025-10-15_09-54-30 \\
    --frame_index 0 \\
    --pc_range -75.2,-75.2,-2,75.2,75.2,4 \\
    --voxel_size 0.1,0.1,0.15 \\
    --out debug_vis/pipeline_frame0.png
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon
import numpy as np

CLASS_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a",
    "#984ea3", "#ff7f00", "#a65628",
    "#f781bf", "#999999",
]


def _frame_sort_key(sample_id: str):
    try:
        return (0, float(sample_id))
    except Exception:
        return (1, str(sample_id))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pipeline stage visualisation")
    p.add_argument(
        "--data_root",
        type=str,
        default="data/bev_dataset/record_2025-10-15_09-54-30",
    )
    p.add_argument("--frame_index", type=int, default=0)
    p.add_argument("--split", type=str, default="all", choices=["train", "val", "all"])
    p.add_argument(
        "--pc_range",
        type=str,
        default="-75.2,-75.2,-2,75.2,75.2,4",
        help="Point cloud range: xmin,ymin,zmin,xmax,ymax,zmax",
    )
    p.add_argument(
        "--voxel_size",
        type=str,
        default="0.1,0.1,0.15",
        help="Voxel size: dx,dy,dz",
    )
    p.add_argument(
        "--bev_view_range",
        type=str,
        default="-40,40",
        help="XY display range for panels 1,2,5: min,max",
    )
    p.add_argument("--dpi", type=int, default=120)
    p.add_argument("--point_size", type=float, default=0.3)
    p.add_argument("--out", type=str, default="")
    return p.parse_args()


def _parse_range_6(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split(",")])


def _parse_range_2(text: str) -> Tuple[float, float]:
    a, b = text.split(",")
    return float(a), float(b)


def _read_split_ids(data_root: Path, split: str) -> List[str]:
    imagesets = data_root / "ImageSets"
    if split == "all":
        ids: List[str] = []
        for s in ("train", "val"):
            sf = imagesets / f"{s}.txt"
            if sf.exists():
                ids.extend(x.strip() for x in sf.read_text().splitlines() if x.strip())
        return list(dict.fromkeys(ids))
    sf = imagesets / f"{split}.txt"
    if not sf.exists():
        return sorted((p.stem for p in (data_root / "labels").glob("*.txt")), key=_frame_sort_key)
    return [x.strip() for x in sf.read_text().splitlines() if x.strip()]


def _load_labels(label_path: Path):
    boxes, classes = [], []
    if not label_path.exists():
        return np.zeros((0, 7), dtype=np.float32), []
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            boxes.append([float(v) for v in parts[:7]])
            classes.append(parts[7])
    if not boxes:
        return np.zeros((0, 7), dtype=np.float32), []
    return np.array(boxes, dtype=np.float32), classes


def _load_all_labels(labels_dir: Path) -> Tuple[np.ndarray, List[str]]:
    all_boxes, all_classes = [], []
    for lf in sorted(labels_dir.glob("*.txt")):
        boxes, classes = _load_labels(lf)
        if len(boxes):
            all_boxes.append(boxes)
            all_classes.extend(classes)
    if all_boxes:
        return np.vstack(all_boxes), all_classes
    return np.zeros((0, 7), dtype=np.float32), []


def _box_corners_xy(x, y, l, w, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    local = np.array(
        [[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]],
        dtype=np.float32,
    )
    return local @ rot.T + np.array([x, y], dtype=np.float32)


def _filter_range(points: np.ndarray, pc_range: np.ndarray):
    mask = (
        (points[:, 0] >= pc_range[0]) & (points[:, 0] <= pc_range[3]) &
        (points[:, 1] >= pc_range[1]) & (points[:, 1] <= pc_range[4]) &
        (points[:, 2] >= pc_range[2]) & (points[:, 2] <= pc_range[5])
    )
    return points[mask], points[~mask]


def _voxel_bev_grid(points: np.ndarray, pc_range: np.ndarray, voxel_size: np.ndarray) -> np.ndarray:
    grid_x = int(round((pc_range[3] - pc_range[0]) / voxel_size[0]))
    grid_y = int(round((pc_range[4] - pc_range[1]) / voxel_size[1]))
    ix = np.floor((points[:, 0] - pc_range[0]) / voxel_size[0]).astype(np.int32)
    iy = np.floor((points[:, 1] - pc_range[1]) / voxel_size[1]).astype(np.int32)
    valid = (ix >= 0) & (ix < grid_x) & (iy >= 0) & (iy < grid_y)
    ix, iy = ix[valid], iy[valid]
    grid = np.zeros((grid_y, grid_x), dtype=np.float32)
    np.add.at(grid, (iy, ix), 1)
    return grid


def panel_raw_pointcloud(ax: plt.Axes, points: np.ndarray, view_lim: Tuple[float, float], point_size: float) -> None:
    mask = (
        (points[:, 0] >= view_lim[0]) & (points[:, 0] <= view_lim[1]) &
        (points[:, 1] >= view_lim[0]) & (points[:, 1] <= view_lim[1])
    )
    sub = points[mask]
    if sub.size:
        z = sub[:, 2]
        z_n = np.clip((z - z.min()) / (z.ptp() + 1e-6), 0, 1)
        sc = ax.scatter(sub[:, 0], sub[:, 1], s=point_size, c=z_n, cmap="plasma", alpha=0.6, rasterized=True)
        plt.colorbar(sc, ax=ax, label="Z norm", pad=0.01)
    ax.set_xlim(view_lim)
    ax.set_ylim(view_lim)
    ax.set_aspect("equal", "box")
    ax.set_title(f"Stage 1 — Raw point cloud\n({points.shape[0]} pts)", fontsize=9)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.grid(alpha=0.15)


def panel_filtered_points(
    ax: plt.Axes,
    pts_in: np.ndarray,
    pts_out: np.ndarray,
    view_lim: Tuple[float, float],
    point_size: float,
    pc_range: np.ndarray,
) -> None:
    mask_in = (
        (pts_in[:, 0] >= view_lim[0]) & (pts_in[:, 0] <= view_lim[1]) &
        (pts_in[:, 1] >= view_lim[0]) & (pts_in[:, 1] <= view_lim[1])
    ) if pts_in.size else np.zeros(0, dtype=bool)
    mask_out = (
        (pts_out[:, 0] >= view_lim[0]) & (pts_out[:, 0] <= view_lim[1]) &
        (pts_out[:, 1] >= view_lim[0]) & (pts_out[:, 1] <= view_lim[1])
    ) if pts_out.size else np.zeros(0, dtype=bool)

    if pts_in.size and mask_in.any():
        ax.scatter(pts_in[mask_in, 0], pts_in[mask_in, 1], s=point_size, c="steelblue", alpha=0.5, label="in range", rasterized=True)
    if pts_out.size and mask_out.any():
        ax.scatter(pts_out[mask_out, 0], pts_out[mask_out, 1], s=point_size * 1.5, c="red", alpha=0.4, label="removed", rasterized=True)

    # Draw range box
    rx0, ry0, rx1, ry1 = pc_range[0], pc_range[1], pc_range[3], pc_range[4]
    rect_x = [rx0, rx1, rx1, rx0, rx0]
    rect_y = [ry0, ry0, ry1, ry1, ry0]
    ax.plot(rect_x, rect_y, "g--", linewidth=1.5, label="pc_range")

    ax.set_xlim(view_lim)
    ax.set_ylim(view_lim)
    ax.set_aspect("equal", "box")
    kept_pct = 100 * len(pts_in) / max(1, len(pts_in) + len(pts_out))
    ax.set_title(f"Stage 2 — Range filter\n(kept {len(pts_in)} / {len(pts_in)+len(pts_out)}, {kept_pct:.1f}%)", fontsize=9)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.legend(fontsize=7, markerscale=4, loc="upper right")
    ax.grid(alpha=0.15)


def panel_voxel_bev(ax: plt.Axes, grid: np.ndarray, pc_range: np.ndarray) -> None:
    log_grid = np.log1p(grid)
    extent = [pc_range[0], pc_range[3], pc_range[1], pc_range[4]]
    im = ax.imshow(
        log_grid,
        origin="lower",
        extent=extent,
        cmap="hot",
        aspect="equal",
        interpolation="nearest",
    )
    plt.colorbar(im, ax=ax, label="log(1+count)", pad=0.01)
    n_occ = int((grid > 0).sum())
    n_total = grid.size
    ax.set_title(
        f"Stage 3 — Voxel BEV occupancy\n(grid {grid.shape[1]}×{grid.shape[0]}, occ {n_occ}/{n_total})",
        fontsize=9,
    )
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")


def panel_z_distribution(
    ax: plt.Axes,
    points: np.ndarray,
    boxes: np.ndarray,
    pc_range: np.ndarray,
) -> None:
    ax.hist(points[:, 2], bins=80, color="steelblue", alpha=0.6, label=f"pts Z (n={len(points)})", density=True)
    if len(boxes):
        ax.hist(boxes[:, 2], bins=30, color="darkorange", alpha=0.8, label=f"box center Z (n={len(boxes)})", density=True)
    ax.axvline(pc_range[2], color="red", linestyle="--", linewidth=1, label=f"z_min={pc_range[2]}")
    ax.axvline(pc_range[5], color="green", linestyle="--", linewidth=1, label=f"z_max={pc_range[5]}")
    ax.set_xlabel("Z (m)")
    ax.set_ylabel("Density")
    ax.set_title("Stage 4 — Z distribution\n(points vs. box centroids)", fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.2)


def panel_gt_bev(
    ax: plt.Axes,
    points: np.ndarray,
    boxes: np.ndarray,
    classes: List[str],
    view_lim: Tuple[float, float],
    point_size: float,
    class_color_map: Dict[str, str],
) -> None:
    mask = (
        (points[:, 0] >= view_lim[0]) & (points[:, 0] <= view_lim[1]) &
        (points[:, 1] >= view_lim[0]) & (points[:, 1] <= view_lim[1])
    )
    if mask.any():
        z = points[mask, 2]
        z_n = np.clip((z - z.min()) / (z.ptp() + 1e-6), 0, 1)
        ax.scatter(points[mask, 0], points[mask, 1], s=point_size, c=z_n, cmap="viridis", alpha=0.5, rasterized=True)

    for box, cls in zip(boxes, classes):
        x, y, l, w, yaw = box[0], box[1], box[3], box[4], box[6]
        color = class_color_map.get(cls, "#ff0000")
        corners = _box_corners_xy(x, y, l, w, yaw)
        poly = Polygon(corners, closed=True, fill=False, linewidth=1.5, edgecolor=color)
        ax.add_patch(poly)
        dx = math.cos(yaw) * l / 2
        dy = math.sin(yaw) * l / 2
        ax.annotate("", xy=(x + dx, y + dy), xytext=(x, y),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2))
        ax.text(x, y, cls[:3], fontsize=5, color=color, ha="center", va="center")

    ax.set_xlim(view_lim)
    ax.set_ylim(view_lim)
    ax.set_aspect("equal", "box")
    ax.set_title(f"Stage 5 — GT boxes on filtered pts\n({len(boxes)} boxes)", fontsize=9)
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.grid(alpha=0.15)


def panel_dim_scatter(
    ax: plt.Axes,
    all_boxes: np.ndarray,
    all_classes: List[str],
    class_color_map: Dict[str, str],
) -> None:
    unique_cls = sorted(set(all_classes))
    for cls in unique_cls:
        idx = [i for i, c in enumerate(all_classes) if c == cls]
        if not idx:
            continue
        sub = all_boxes[idx]
        color = class_color_map.get(cls, "#888888")
        ax.scatter(sub[:, 3], sub[:, 4], s=8, color=color, alpha=0.5, label=cls)
        # centroid marker
        ax.scatter(sub[:, 3].mean(), sub[:, 4].mean(), s=80, color=color,
                   marker="*", edgecolors="black", linewidths=0.5, zorder=5)

    ax.set_xlabel("l — length (m)")
    ax.set_ylabel("w — width (m)")
    ax.set_title("Stage 6 — Box dimensions per class\n(★ = mean, all frames)", fontsize=9)
    ax.legend(fontsize=7, markerscale=2)
    ax.grid(alpha=0.2)
    ax.set_aspect("equal", "box")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    pc_range = _parse_range_6(args.pc_range)
    voxel_size = np.array([float(v) for v in args.voxel_size.split(",")])
    view_lim = _parse_range_2(args.bev_view_range)

    frame_ids = _read_split_ids(data_root, args.split)
    if not frame_ids:
        raise RuntimeError(f"No frames found in {data_root}")
    if args.frame_index >= len(frame_ids):
        raise IndexError(f"frame_index={args.frame_index} >= {len(frame_ids)} frames")

    frame_id = frame_ids[args.frame_index]
    points_path = data_root / "points" / f"{frame_id}.npy"
    label_path = data_root / "labels" / f"{frame_id}.txt"

    if not points_path.exists():
        raise FileNotFoundError(f"Points not found: {points_path}")

    points = np.load(points_path)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Unexpected point cloud shape: {points.shape}")

    boxes, classes = _load_labels(label_path)

    # All frames for panel 6
    all_boxes, all_classes = _load_all_labels(data_root / "labels")

    unique_cls = sorted(set(all_classes)) if all_classes else sorted(set(classes))
    class_color_map = {
        cls: CLASS_COLORS[i % len(CLASS_COLORS)]
        for i, cls in enumerate(unique_cls)
    }

    # Sanity check grid size
    grid_xyz = (pc_range[3:] - pc_range[:3]) / voxel_size
    grid_ok = np.allclose(grid_xyz, np.round(grid_xyz), atol=1e-3)
    grid_note = f"{grid_xyz[0]:.1f}×{grid_xyz[1]:.1f}×{grid_xyz[2]:.1f}"
    if not grid_ok:
        grid_note += " ⚠ non-integer!"

    pts_in, pts_out = _filter_range(points, pc_range)
    grid = _voxel_bev_grid(pts_in, pc_range, voxel_size)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=args.dpi)
    ax = axes.flatten()

    panel_raw_pointcloud(ax[0], points, view_lim, args.point_size)
    panel_filtered_points(ax[1], pts_in, pts_out, view_lim, args.point_size, pc_range)
    panel_voxel_bev(ax[2], grid, pc_range)
    panel_z_distribution(ax[3], pts_in, boxes, pc_range)
    panel_gt_bev(ax[4], pts_in, boxes, classes, view_lim, args.point_size, class_color_map)
    panel_dim_scatter(ax[5], all_boxes, all_classes, class_color_map)

    # Legend for class colours
    handles = [mpatches.Patch(color=class_color_map[c], label=c) for c in unique_cls]
    if handles:
        fig.legend(handles=handles, loc="lower center", ncol=min(len(unique_cls), 8),
                   fontsize=8, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        f"Data Pipeline Stages — frame={frame_id}\n"
        f"pc_range=[{pc_range[0]},{pc_range[1]},{pc_range[2]}]→[{pc_range[3]},{pc_range[4]},{pc_range[5]}]  "
        f"voxel={voxel_size}  grid={grid_note}",
        fontsize=10, y=1.02,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1])

    if args.out:
        out_path = Path(args.out).resolve()
    else:
        out_path = data_root / "debug_vis" / f"pipeline_{frame_id}.png"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
