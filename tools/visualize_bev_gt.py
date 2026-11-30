#!/usr/bin/env python3
"""Visualize BEV ground truth from converted custom dataset.

Supports:
1) Single frame image generation
2) Video generation from train/val/all splits

Label format expected per line:
    x y z l w h yaw class_name
"""

import argparse
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
import numpy as np
from matplotlib.patches import Polygon

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from visual_utils import open3d_vis_utils as o3d_vis


Label = Tuple[float, float, float, float, float, str]


def parse_range(text: str) -> Tuple[float, float]:
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 2:
        raise ValueError(f"Invalid range '{text}'. Expected format: min,max")
    return float(parts[0]), float(parts[1])


def read_split_ids(dataset_root: Path, split: str) -> List[str]:
    imagesets = dataset_root / "ImageSets"
    if split == "all":
        ids: List[str] = []
        for s in ("train", "val"):
            split_file = imagesets / f"{s}.txt"
            if split_file.exists():
                ids.extend([x.strip() for x in split_file.read_text().splitlines() if x.strip()])
        # preserve order, remove duplicates
        return list(dict.fromkeys(ids))

    split_file = imagesets / f"{split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Split file not found: {split_file}")
    return [x.strip() for x in split_file.read_text().splitlines() if x.strip()]


def load_labels(label_file: Path) -> List[Label]:
    labels: List[Label] = []
    if not label_file.exists():
        return labels
    with open(label_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            x, y, _z, l, w, _h, yaw = map(float, parts[:7])
            cls = parts[7]
            labels.append((x, y, l, w, yaw, cls))
    return labels


def load_label_boxes(label_file: Path) -> Tuple[np.ndarray, List[str]]:
    boxes: List[List[float]] = []
    class_names: List[str] = []
    if not label_file.exists():
        return np.zeros((0, 7), dtype=np.float32), class_names
    with open(label_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 8:
                continue
            boxes.append([float(v) for v in parts[:7]])
            class_names.append(parts[7])
    if not boxes:
        return np.zeros((0, 7), dtype=np.float32), class_names
    return np.asarray(boxes, dtype=np.float32), class_names


def box_corners_xy(x: float, y: float, l: float, w: float, yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    local = np.array(
        [[l / 2.0, w / 2.0], [l / 2.0, -w / 2.0], [-l / 2.0, -w / 2.0], [-l / 2.0, w / 2.0]],
        dtype=np.float32,
    )
    return local @ rot.T + np.array([x, y], dtype=np.float32)


def build_class_colors(labels: Sequence[Label]) -> Dict[str, Tuple[float, float, float]]:
    classes = sorted({lb[5] for lb in labels})
    if not classes:
        return {}
    cmap = plt.get_cmap("tab20", max(1, len(classes)))
    colors: Dict[str, Tuple[float, float, float]] = {}
    for i, name in enumerate(classes):
        r, g, b, _a = cmap(i)
        colors[name] = (r, g, b)
    return colors


def render_bev(
    points: np.ndarray,
    labels: Sequence[Label],
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    width: int,
    height: int,
    dpi: int,
    point_size: float,
    show_class_name: bool,
    title: str,
) -> np.ndarray:
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    ax = fig.add_subplot(111)

    mask = (
        (points[:, 0] >= xlim[0])
        & (points[:, 0] <= xlim[1])
        & (points[:, 1] >= ylim[0])
        & (points[:, 1] <= ylim[1])
    )
    if mask.any():
        ax.scatter(points[mask, 0], points[mask, 1], s=point_size, c="black", alpha=0.45)

    class_colors = build_class_colors(labels)
    for x, y, l, w, yaw, cls in labels:
        corners = box_corners_xy(x, y, l, w, yaw)
        color = class_colors.get(cls, (1.0, 0.0, 0.0))
        poly = Polygon(corners, closed=True, fill=False, linewidth=1.2, edgecolor=color)
        ax.add_patch(poly)
        if show_class_name:
            ax.text(x, y, cls, fontsize=6, color=color)

    ax.set_aspect("equal", "box")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(title)
    ax.grid(alpha=0.2)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    image = rgba[:, :, :3].copy()
    plt.close(fig)
    return image


def resolve_frame_id(dataset_root: Path, frame: str, split: str, index: int) -> str:
    if frame:
        return frame
    ids = read_split_ids(dataset_root, split)
    if not ids:
        raise RuntimeError(f"No frame ids found for split '{split}'")
    if index < 0 or index >= len(ids):
        raise IndexError(f"index={index} out of range for split '{split}' with {len(ids)} frames")
    return ids[index]


def generate_frame(
    dataset_root: Path,
    frame_id: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    width: int,
    height: int,
    dpi: int,
    point_size: float,
    show_class_name: bool,
    output_path: Path,
) -> None:
    point_file = dataset_root / "points" / f"{frame_id}.npy"
    label_file = dataset_root / "labels" / f"{frame_id}.txt"
    if not point_file.exists():
        raise FileNotFoundError(f"Point cloud not found: {point_file}")

    points = np.load(point_file)
    labels = load_labels(label_file)
    image = render_bev(
        points=points,
        labels=labels,
        xlim=xlim,
        ylim=ylim,
        width=width,
        height=height,
        dpi=dpi,
        point_size=point_size,
        show_class_name=show_class_name,
        title=f"BEV GT | frame={frame_id} | points={points.shape[0]} | boxes={len(labels)}",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    print(f"Saved frame visualization: {output_path}")


def _filter_points_for_open3d(
    points: np.ndarray,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    zlim: Optional[Tuple[float, float]],
) -> np.ndarray:
    mask = (
        (points[:, 0] >= xlim[0])
        & (points[:, 0] <= xlim[1])
        & (points[:, 1] >= ylim[0])
        & (points[:, 1] <= ylim[1])
    )
    if zlim is not None:
        mask = mask & (points[:, 2] >= zlim[0]) & (points[:, 2] <= zlim[1])
    return points[mask]


def visualize_frame_open3d(
    dataset_root: Path,
    frame_id: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    zlim: Optional[Tuple[float, float]],
    point_size: float,
) -> None:
    point_file = dataset_root / "points" / f"{frame_id}.npy"
    label_file = dataset_root / "labels" / f"{frame_id}.txt"
    if not point_file.exists():
        raise FileNotFoundError(f"Point cloud not found: {point_file}")

    points = np.load(point_file)
    points = _filter_points_for_open3d(points, xlim=xlim, ylim=ylim, zlim=zlim)
    boxes, class_names = load_label_boxes(label_file)

    o3d_vis.draw_dataset_frame_with_boxes(
        points=points,
        boxes=boxes,
        box_labels=class_names,
        point_size=point_size,
        window_name=f"Open3D GT | frame={frame_id} | points={points.shape[0]} | boxes={boxes.shape[0]}",
    )


def generate_video(
    dataset_root: Path,
    split: str,
    xlim: Tuple[float, float],
    ylim: Tuple[float, float],
    width: int,
    height: int,
    dpi: int,
    point_size: float,
    show_class_name: bool,
    fps: float,
    frame_step: int,
    max_frames: int,
    output_path: Path,
) -> None:
    frame_ids = read_split_ids(dataset_root, split)
    if frame_step > 1:
        frame_ids = frame_ids[::frame_step]
    if max_frames > 0:
        frame_ids = frame_ids[:max_frames]
    if not frame_ids:
        raise RuntimeError(f"No frames selected for split='{split}'")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output_path}")

    total = len(frame_ids)
    for idx, frame_id in enumerate(frame_ids, start=1):
        point_file = dataset_root / "points" / f"{frame_id}.npy"
        label_file = dataset_root / "labels" / f"{frame_id}.txt"
        if not point_file.exists():
            print(f"[{idx}/{total}] Skipping missing point cloud: {point_file}")
            continue

        points = np.load(point_file)
        labels = load_labels(label_file)
        image = render_bev(
            points=points,
            labels=labels,
            xlim=xlim,
            ylim=ylim,
            width=width,
            height=height,
            dpi=dpi,
            point_size=point_size,
            show_class_name=show_class_name,
            title=f"BEV GT | frame={frame_id} | points={points.shape[0]} | boxes={len(labels)}",
        )
        writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        print(f"[{idx}/{total}] frame={frame_id}")

    writer.release()
    print(f"Saved video: {output_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render BEV GT frame image and video from converted dataset")
    parser.add_argument(
        "--dataset_root",
        type=str,
        default="data/bev_dataset/record_2025-10-15_09-54-30",
        help="Dataset root containing points/, labels/, ImageSets/",
    )
    parser.add_argument("--xlim", type=str, default="-40,40", help="X range in meters: min,max")
    parser.add_argument("--ylim", type=str, default="-40,40", help="Y range in meters: min,max")
    parser.add_argument("--width", type=int, default=1280, help="Output width in pixels")
    parser.add_argument("--height", type=int, default=1280, help="Output height in pixels")
    parser.add_argument("--dpi", type=int, default=120, help="Matplotlib DPI")
    parser.add_argument("--point_size", type=float, default=0.25, help="Point marker size")
    parser.add_argument("--show_class_name", action="store_true", help="Draw class name on each box")
    parser.add_argument("--zlim", type=str, default="", help="Optional Z range in meters: min,max")

    sub = parser.add_subparsers(dest="mode", required=True)

    frame_p = sub.add_parser("frame", help="Render one frame image")
    frame_p.add_argument("--frame", type=str, default="", help="Frame id/timestamp, e.g. 1760532874.604852")
    frame_p.add_argument("--split", type=str, default="train", choices=["train", "val", "all"])
    frame_p.add_argument("--index", type=int, default=0, help="Index inside split if --frame is not set")
    frame_p.add_argument("--output", type=str, default="", help="Output png path")

    video_p = sub.add_parser("video", help="Render a video from split")
    video_p.add_argument("--split", type=str, default="train", choices=["train", "val", "all"])
    video_p.add_argument("--fps", type=float, default=5.0, help="Video FPS")
    video_p.add_argument("--frame_step", type=int, default=1, help="Use every N-th frame")
    video_p.add_argument("--max_frames", type=int, default=0, help="Limit number of frames (0 = all)")
    video_p.add_argument("--output", type=str, default="", help="Output mp4 path")

    open3d_p = sub.add_parser("open3d", help="Open one frame in Open3D with 3D boxes and heading arrows")
    open3d_p.add_argument("--frame", type=str, default="", help="Frame id/timestamp, e.g. 1760532874.604852")
    open3d_p.add_argument("--split", type=str, default="train", choices=["train", "val", "all"])
    open3d_p.add_argument("--index", type=int, default=0, help="Index inside split if --frame is not set")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()
    xlim = parse_range(args.xlim)
    ylim = parse_range(args.ylim)
    zlim = parse_range(args.zlim) if args.zlim else None

    if args.mode == "frame":
        frame_id = resolve_frame_id(dataset_root, args.frame, args.split, args.index)
        output = (
            Path(args.output).resolve()
            if args.output
            else (dataset_root / "debug_vis" / f"{frame_id}_bev_gt.png")
        )
        generate_frame(
            dataset_root=dataset_root,
            frame_id=frame_id,
            xlim=xlim,
            ylim=ylim,
            width=args.width,
            height=args.height,
            dpi=args.dpi,
            point_size=args.point_size,
            show_class_name=args.show_class_name,
            output_path=output,
        )
        return

    if args.mode == "open3d":
        frame_id = resolve_frame_id(dataset_root, args.frame, args.split, args.index)
        visualize_frame_open3d(
            dataset_root=dataset_root,
            frame_id=frame_id,
            xlim=xlim,
            ylim=ylim,
            zlim=zlim,
            point_size=max(1.0, args.point_size),
        )
        return

    output = (
        Path(args.output).resolve()
        if args.output
        else (dataset_root / "debug_vis" / f"bev_gt_{args.split}.mp4")
    )
    generate_video(
        dataset_root=dataset_root,
        split=args.split,
        xlim=xlim,
        ylim=ylim,
        width=args.width,
        height=args.height,
        dpi=args.dpi,
        point_size=args.point_size,
        show_class_name=args.show_class_name,
        fps=args.fps,
        frame_step=max(1, args.frame_step),
        max_frames=max(0, args.max_frames),
        output_path=output,
    )


if __name__ == "__main__":
    main()
