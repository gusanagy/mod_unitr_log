#!/usr/bin/env python3
"""Visual BEV diagnostic: render side-by-side panels for each yaw/z hypothesis.

Each panel shows the same frame's point cloud with GT boxes drawn under a
different coordinate interpretation hypothesis. The hypothesis whose boxes
best envelope the point clusters is the correct one.

Hypotheses tested (matching validate_bev_box_geometry.py):
  raw            - labels as stored
  z_plus_h2      - label z = box bottom  → center = z + h/2
  z_minus_h2     - label z = box top     → center = z - h/2
  yaw_neg        - yaw → -yaw
  yaw_p90        - yaw → yaw + π/2
  yaw_p90_swap   - yaw → yaw + π/2, swap l↔w

Usage:
  python tools/diag_gt_hypotheses.py \\
    --data_root data/bev_dataset/record_2025-10-15_09-54-30 \\
    --frame_index 0 \\
    --out debug_vis/hypothesis_frame0.png

  # Process multiple frames sequentially
  python tools/diag_gt_hypotheses.py \\
    --data_root data/bev_dataset/record_2025-10-15_09-54-30 \\
    --frame_index 0 3 5 \\
    --out debug_vis/hypothesis_{frame}.png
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

HYPOTHESES = [
    "raw",
    "z_plus_h2",
    "z_minus_h2",
    "yaw_neg",
    "yaw_p90",
    "yaw_p90_swap",
]

HYPOTHESIS_LABELS = {
    "raw":          "raw\n(as stored)",
    "z_plus_h2":    "z_plus_h2\n(z=bottom → center)",
    "z_minus_h2":   "z_minus_h2\n(z=top → center)",
    "yaw_neg":      "yaw_neg\n(yaw → -yaw)",
    "yaw_p90":      "yaw_p90\n(yaw → yaw+π/2)",
    "yaw_p90_swap": "yaw_p90_swap\n(yaw+π/2, swap l↔w)",
}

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
    p = argparse.ArgumentParser(description="BEV GT hypothesis visual diagnostic")
    p.add_argument(
        "--data_root",
        type=str,
        default="data/bev_dataset/record_2025-10-15_09-54-30",
    )
    p.add_argument(
        "--frame_index",
        type=int,
        nargs="+",
        default=[0],
        help="Index/indices into the sorted frame list",
    )
    p.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["train", "val", "all"],
    )
    p.add_argument(
        "--xlim",
        type=str,
        default="-30,30",
        help="BEV X range in metres: min,max",
    )
    p.add_argument(
        "--ylim",
        type=str,
        default="-30,30",
        help="BEV Y range in metres: min,max",
    )
    p.add_argument(
        "--point_size",
        type=float,
        default=0.4,
    )
    p.add_argument(
        "--dpi",
        type=int,
        default=120,
    )
    p.add_argument(
        "--out",
        type=str,
        default="",
        help="Output PNG path. Use {frame} placeholder for multi-frame mode.",
    )
    return p.parse_args()


def _parse_range(text: str) -> Tuple[float, float]:
    a, b = text.split(",")
    return float(a.strip()), float(b.strip())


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
        # fallback: list all label stems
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


def _apply_hypothesis(boxes: np.ndarray, name: str) -> np.ndarray:
    b = boxes.copy()
    if name == "z_plus_h2":
        b[:, 2] += b[:, 5] / 2.0
    elif name == "z_minus_h2":
        b[:, 2] -= b[:, 5] / 2.0
    elif name == "yaw_neg":
        b[:, 6] = -b[:, 6]
    elif name == "yaw_p90":
        b[:, 6] += math.pi / 2.0
    elif name == "yaw_p90_swap":
        b[:, 6] += math.pi / 2.0
        b[:, [3, 4]] = b[:, [4, 3]]
    return b


def _box_corners_xy(x, y, l, w, yaw) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    local = np.array(
        [[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2]],
        dtype=np.float32,
    )
    return local @ rot.T + np.array([x, y], dtype=np.float32)


def _count_pts_in_box_2d(points_xy: np.ndarray, boxes: np.ndarray) -> List[int]:
    """Rough 2D axis-aligned approximation for display annotation."""
    counts = []
    for box in boxes:
        x, y, l, w = box[0], box[1], box[3], box[4]
        # Use enlarged AABB to count — approximate
        mask = (
            (points_xy[:, 0] >= x - l) & (points_xy[:, 0] <= x + l) &
            (points_xy[:, 1] >= y - w) & (points_xy[:, 1] <= y + w)
        )
        counts.append(int(mask.sum()))
    return counts


def _render_panel(
    ax: plt.Axes,
    points: np.ndarray,
    boxes: np.ndarray,
    classes: List[str],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    point_size: float,
    title: str,
    class_color_map: Dict[str, str],
) -> None:
    mask = (
        (points[:, 0] >= xlim[0]) & (points[:, 0] <= xlim[1]) &
        (points[:, 1] >= ylim[0]) & (points[:, 1] <= ylim[1])
    )
    if mask.any():
        z_vals = points[mask, 2]
        z_norm = np.clip((z_vals - z_vals.min()) / (z_vals.ptp() + 1e-6), 0, 1)
        ax.scatter(
            points[mask, 0], points[mask, 1],
            s=point_size, c=z_norm, cmap="viridis", alpha=0.5, rasterized=True,
        )

    pts_2d = points[mask, :2] if mask.any() else np.zeros((0, 2))
    if len(boxes) > 0:
        pts_for_count = points[:, :2]
        counts = _count_pts_in_box_2d(pts_for_count, boxes)
        for i, (box, cls) in enumerate(zip(boxes, classes)):
            x, y, l, w, yaw = box[0], box[1], box[3], box[4], box[6]
            color = class_color_map.get(cls, "#ff0000")
            corners = _box_corners_xy(x, y, l, w, yaw)
            poly = Polygon(corners, closed=True, fill=False, linewidth=1.5, edgecolor=color)
            ax.add_patch(poly)
            # Direction arrow along l-axis
            dx_arr = math.cos(yaw) * l / 2.0
            dy_arr = math.sin(yaw) * l / 2.0
            ax.annotate(
                "", xy=(x + dx_arr, y + dy_arr), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.0),
            )
            ax.text(
                x, y, f"{counts[i]}",
                fontsize=5, color="white", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc=color, alpha=0.7, ec="none"),
            )

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", "box")
    ax.set_title(title, fontsize=8, pad=3)
    ax.set_xlabel("X (m)", fontsize=7)
    ax.set_ylabel("Y (m)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(alpha=0.15)


def process_frame(
    data_root: Path,
    frame_id: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    point_size: float,
    dpi: int,
    out_path: Path,
) -> None:
    points_path = data_root / "points" / f"{frame_id}.npy"
    label_path = data_root / "labels" / f"{frame_id}.txt"

    if not points_path.exists():
        print(f"[SKIP] Missing points: {points_path}")
        return

    points = np.load(points_path)
    if points.ndim != 2 or points.shape[1] < 3:
        print(f"[SKIP] Unexpected point cloud shape {points.shape} for frame {frame_id}")
        return

    raw_boxes, classes = _load_labels(label_path)

    # Build class → color map
    unique_cls = sorted(set(classes)) if classes else []
    class_color_map = {
        cls: CLASS_COLORS[i % len(CLASS_COLORS)]
        for i, cls in enumerate(unique_cls)
    }

    n_hyp = len(HYPOTHESES)
    n_cols = 3
    n_rows = math.ceil(n_hyp / n_cols)
    fig_w = n_cols * 5.0
    fig_h = n_rows * 5.0 + 1.0

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), dpi=dpi)
    axes_flat = axes.flatten() if n_rows > 1 else (axes if n_cols > 1 else [axes])

    for i, hyp_name in enumerate(HYPOTHESES):
        ax = axes_flat[i]
        boxes_hyp = _apply_hypothesis(raw_boxes, hyp_name) if len(raw_boxes) > 0 else raw_boxes
        _render_panel(
            ax=ax,
            points=points,
            boxes=boxes_hyp,
            classes=classes,
            xlim=xlim,
            ylim=ylim,
            point_size=point_size,
            title=HYPOTHESIS_LABELS[hyp_name],
            class_color_map=class_color_map,
        )

    # Hide unused axes
    for j in range(n_hyp, len(axes_flat)):
        axes_flat[j].set_visible(False)

    # Legend
    legend_handles = [
        mpatches.Patch(color=class_color_map[c], label=c) for c in unique_cls
    ]
    if legend_handles:
        fig.legend(
            handles=legend_handles, loc="lower center",
            ncol=min(len(unique_cls), 6), fontsize=8,
            bbox_to_anchor=(0.5, 0.0),
        )

    stats_str = (
        f"frame={frame_id} | pts={points.shape[0]} | boxes={len(raw_boxes)}"
    )
    fig.suptitle(
        f"GT Hypothesis Diagnostic\n{stats_str}",
        fontsize=10, y=1.01,
    )

    fig.tight_layout(rect=[0, 0.04, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root).resolve()
    xlim = _parse_range(args.xlim)
    ylim = _parse_range(args.ylim)

    frame_ids = _read_split_ids(data_root, args.split)
    if not frame_ids:
        raise RuntimeError(f"No frame IDs found in {data_root}/ImageSets/{args.split}.txt")

    for idx in args.frame_index:
        if idx < 0 or idx >= len(frame_ids):
            print(f"[WARN] frame_index={idx} out of range (0..{len(frame_ids)-1}), skipping")
            continue
        frame_id = frame_ids[idx]

        if args.out:
            out_path = Path(args.out.replace("{frame}", frame_id)).resolve()
        else:
            out_path = data_root / "debug_vis" / f"hypothesis_{frame_id}.png"

        process_frame(
            data_root=data_root,
            frame_id=frame_id,
            xlim=xlim,
            ylim=ylim,
            point_size=args.point_size,
            dpi=args.dpi,
            out_path=out_path,
        )


if __name__ == "__main__":
    main()
