#!/usr/bin/env python3
"""Compute per-class 3D box statistics and suggest anchor/target parameters.

Expected label format per line:
    x y z l w h yaw class_name

Example:
    python tools/analyze_bev_box_stats.py \
      --data_root data/bev_dataset/record_2025-10-15_09-54-30 \
      --class_order carga,estrutura,humano,maquina,navegavel,obstrucao
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def _safe_float(v: str) -> float:
    return float(v)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data_root",
        type=str,
        default="data/bev_dataset/record_2025-10-15_09-54-30",
        help="Dataset root that contains labels/*.txt",
    )
    parser.add_argument(
        "--labels_dir",
        type=str,
        default="",
        help="Optional explicit labels dir; overrides data_root/labels",
    )
    parser.add_argument(
        "--class_order",
        type=str,
        default="",
        help="Comma-separated class order for snippet output",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="Optional output json path",
    )
    return parser.parse_args()


def get_thresholds(med_l: float, med_w: float, n: int):
    footprint = med_l * med_w
    if n < 25 or min(med_l, med_w) < 1.0:
        return 0.45, 0.30
    if footprint > 12.0:
        return 0.55, 0.40
    return 0.50, 0.35


def get_nms_radius(med_l: float, med_w: float):
    diag = float(np.sqrt(med_l ** 2 + med_w ** 2))
    return float(np.clip(0.2 * diag, 0.35, 1.8))


def main():
    args = parse_args()

    data_root = Path(args.data_root).resolve()
    labels_dir = Path(args.labels_dir).resolve() if args.labels_dir else (data_root / "labels").resolve()
    if not labels_dir.exists():
        raise FileNotFoundError(f"labels dir not found: {labels_dir}")

    records: Dict[str, List[List[float]]] = defaultdict(list)
    label_files = sorted(labels_dir.glob("*.txt"))
    if not label_files:
        raise RuntimeError(f"No label files found in {labels_dir}")

    for label_file in label_files:
        with open(label_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 8:
                    continue
                x, y, z, l, w, h, yaw = map(_safe_float, parts[:7])
                cls_name = parts[7]
                records[cls_name].append([x, y, z, l, w, h, yaw])

    class_order = [x.strip() for x in args.class_order.split(",") if x.strip()] if args.class_order else sorted(records.keys())
    class_order = [c for c in class_order if c in records] + [c for c in sorted(records.keys()) if c not in class_order]

    out = {}
    for cls in class_order:
        arr = np.asarray(records[cls], dtype=np.float32)
        l = arr[:, 3]
        w = arr[:, 4]
        h = arr[:, 5]
        z = arr[:, 2]
        yaw = arr[:, 6]

        med_l = float(np.median(l))
        med_w = float(np.median(w))
        med_h = float(np.median(h))
        med_z = float(np.median(z))
        med_bottom = float(np.median(z - h / 2.0))

        matched, unmatched = get_thresholds(med_l, med_w, int(arr.shape[0]))
        nms_radius = get_nms_radius(med_l, med_w)

        out[cls] = {
            "count": int(arr.shape[0]),
            "median": {
                "l": med_l,
                "w": med_w,
                "h": med_h,
                "z_center": med_z,
                "z_bottom": med_bottom,
                "yaw": float(np.median(yaw)),
            },
            "p10": {
                "l": float(np.percentile(l, 10)),
                "w": float(np.percentile(w, 10)),
                "h": float(np.percentile(h, 10)),
            },
            "p90": {
                "l": float(np.percentile(l, 90)),
                "w": float(np.percentile(w, 90)),
                "h": float(np.percentile(h, 90)),
            },
            "suggested": {
                "anchor_sizes": [round(med_l, 2), round(med_w, 2), round(med_h, 2)],
                "anchor_bottom_height": round(med_bottom, 2),
                "matched_threshold": matched,
                "unmatched_threshold": unmatched,
                "class_nms_radius": round(nms_radius, 2),
            },
        }

    print(f"Labels analyzed: {len(label_files)} files from {labels_dir}")
    print("\nPer-class summary:")
    for cls in class_order:
        s = out[cls]
        m = s["median"]
        sg = s["suggested"]
        print(
            f"- {cls:12s} n={s['count']:4d} "
            f"med(lwh)=({m['l']:.2f}, {m['w']:.2f}, {m['h']:.2f}) "
            f"z_bottom={m['z_bottom']:.2f} "
            f"thr=({sg['matched_threshold']:.2f}/{sg['unmatched_threshold']:.2f}) "
            f"nms_r={sg['class_nms_radius']:.2f}"
        )

    print("\nANCHOR_GENERATOR_CONFIG snippet (SECOND/PV-RCNN):")
    print("[")
    for i, cls in enumerate(class_order):
        sg = out[cls]["suggested"]
        comma = "," if i + 1 < len(class_order) else ""
        print("    {")
        print(f"        'class_name': '{cls}',")
        print(f"        'anchor_sizes': [[{sg['anchor_sizes'][0]}, {sg['anchor_sizes'][1]}, {sg['anchor_sizes'][2]}]],")
        print("        'anchor_rotations': [0, 1.57],")
        print(f"        'anchor_bottom_heights': [{sg['anchor_bottom_height']}],")
        print("        'align_center': False,")
        print("        'feature_map_stride': 8,")
        print(f"        'matched_threshold': {sg['matched_threshold']},")
        print(f"        'unmatched_threshold': {sg['unmatched_threshold']}")
        print(f"    }}{comma}")
    print("]")

    radius = [out[c]["suggested"]["class_nms_radius"] for c in class_order]
    print("\nCLASS_NMS_RADIUS suggestion (TransFusion order = CLASS_NAMES):")
    print(radius)

    if args.save_json:
        save_path = Path(args.save_json).resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved JSON: {save_path}")


if __name__ == "__main__":
    main()
