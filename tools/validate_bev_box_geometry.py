#!/usr/bin/env python3
"""Validate z/h/yaw conversion hypotheses against point clouds.

This script compares different label interpretations and measures how many
points fall inside GT boxes for each hypothesis.

Hypotheses:
- raw: z and yaw as stored in labels
- z_plus_h2: interpret label z as box bottom and convert to center (z + h/2)
- z_minus_h2: interpret label z as box top and convert to center (z - h/2)
- yaw_neg: yaw -> -yaw
- yaw_p90: yaw -> yaw + pi/2
- yaw_p90_swap_lw: yaw -> yaw + pi/2 and swap l/w

Example:
  conda activate unitr
  python tools/validate_bev_box_geometry.py \
    --data_root data/bev_dataset/record_2025-10-15_09-54-30
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np


def _frame_sort_key(sample_id: str):
    try:
        return (0, float(sample_id))
    except Exception:
        return (1, str(sample_id))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/bev_dataset/record_2025-10-15_09-54-30",
        help="Dataset root with labels/ and points/",
    )
    parser.add_argument("--labels_dir", type=str, default="")
    parser.add_argument("--points_dir", type=str, default="")
    parser.add_argument(
        "--max_frames",
        type=int,
        default=0,
        help="Optional cap for quick checks (0 = all)",
    )
    return parser.parse_args()


def _new_stats():
    return {"boxes": 0, "pts_sum": 0, "nonzero": 0}


def _update(stats, counts):
    counts = np.asarray(counts)
    stats["boxes"] += int(counts.shape[0])
    stats["pts_sum"] += int(counts.sum())
    stats["nonzero"] += int((counts > 0).sum())


def _fmt_stats(name, s):
    if s["boxes"] == 0:
        return f"{name:16s} boxes=0"
    avg_pts = s["pts_sum"] / s["boxes"]
    nz_ratio = s["nonzero"] / s["boxes"]
    return f"{name:16s} boxes={s['boxes']:5d} avg_pts={avg_pts:9.2f} nonzero={nz_ratio:7.4f}"


def main():
    args = parse_args()

    data_root = Path(args.data_root).resolve()
    labels_dir = Path(args.labels_dir).resolve() if args.labels_dir else (data_root / "labels").resolve()
    points_dir = Path(args.points_dir).resolve() if args.points_dir else (data_root / "points").resolve()

    if not labels_dir.exists():
        raise FileNotFoundError(f"labels dir not found: {labels_dir}")
    if not points_dir.exists():
        raise FileNotFoundError(f"points dir not found: {points_dir}")

    try:
        from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils
    except Exception as e:
        raise RuntimeError(
            "Failed to import roiaware_pool3d_utils. Run inside the compiled unitr environment."
        ) from e

    hypotheses = ["raw", "z_plus_h2", "z_minus_h2", "yaw_neg", "yaw_p90", "yaw_p90_swap_lw"]
    global_stats = {k: _new_stats() for k in hypotheses}
    per_class = defaultdict(lambda: {k: _new_stats() for k in hypotheses})

    frames = sorted((p.stem for p in labels_dir.glob("*.txt")), key=_frame_sort_key)
    if args.max_frames > 0:
        frames = frames[: args.max_frames]

    used_frames = 0
    for frame_id in frames:
        label_path = labels_dir / f"{frame_id}.txt"
        points_path = points_dir / f"{frame_id}.npy"
        if not points_path.exists():
            continue

        points = np.load(points_path)
        if points.size == 0:
            continue
        points_xyz = points[:, :3].astype(np.float32)

        rows = []
        with open(label_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 8:
                    continue
                box = list(map(float, parts[:7]))
                cls_name = parts[7]
                rows.append((box, cls_name))

        if not rows:
            continue

        boxes = np.asarray([r[0] for r in rows], dtype=np.float32)
        class_names = [r[1] for r in rows]

        hy = {k: boxes.copy() for k in hypotheses}
        hy["z_plus_h2"][:, 2] += hy["z_plus_h2"][:, 5] / 2.0
        hy["z_minus_h2"][:, 2] -= hy["z_minus_h2"][:, 5] / 2.0
        hy["yaw_neg"][:, 6] = -hy["yaw_neg"][:, 6]
        hy["yaw_p90"][:, 6] += np.pi / 2.0
        hy["yaw_p90_swap_lw"][:, 6] += np.pi / 2.0
        hy["yaw_p90_swap_lw"][:, [3, 4]] = hy["yaw_p90_swap_lw"][:, [4, 3]]

        for k in hypotheses:
            inside = roiaware_pool3d_utils.points_in_boxes_cpu(points_xyz, hy[k])
            counts = inside.sum(axis=1)
            _update(global_stats[k], counts)
            for i, cls_name in enumerate(class_names):
                _update(per_class[cls_name][k], np.asarray([counts[i]]))

        used_frames += 1

    if used_frames == 0:
        raise RuntimeError("No valid frames processed (check points/labels synchronization).")

    print(f"Frames processed: {used_frames}")
    print("\nGlobal hypothesis comparison:")
    for k in hypotheses:
        print("- " + _fmt_stats(k, global_stats[k]))

    z_hy = ["raw", "z_plus_h2", "z_minus_h2"]
    yaw_hy = ["raw", "yaw_neg", "yaw_p90", "yaw_p90_swap_lw"]

    def rank_key(st):
        if st["boxes"] == 0:
            return (-1.0, -1.0)
        return (st["nonzero"] / st["boxes"], st["pts_sum"] / st["boxes"])

    best_z = max(z_hy, key=lambda k: rank_key(global_stats[k]))
    best_yaw = max(yaw_hy, key=lambda k: rank_key(global_stats[k]))

    print("\nRecommendation from global stats:")
    print(f"- Best z hypothesis: {best_z}")
    print(f"- Best yaw hypothesis: {best_yaw}")

    print("\nPer-class highlights (best z and best yaw by class):")
    for cls_name in sorted(per_class.keys()):
        best_z_cls = max(z_hy, key=lambda k: rank_key(per_class[cls_name][k]))
        best_yaw_cls = max(yaw_hy, key=lambda k: rank_key(per_class[cls_name][k]))
        print(f"- {cls_name:12s} z={best_z_cls:14s} yaw={best_yaw_cls}")


if __name__ == "__main__":
    main()
