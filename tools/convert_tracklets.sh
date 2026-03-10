#!/usr/bin/env bash
# Convenience wrapper to convert tracklet_labels.xml -> per-frame labels for bev dataset

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
XML="$ROOT_DIR/data/record_2025-10-15_09-54-30/pointclouds/tracklet_labels.xml"
FRAME_LIST="$ROOT_DIR/data/record_2025-10-15_09-54-30/pointclouds/frame_list.txt"
OUT_DIR="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30"

mkdir -p "$OUT_DIR"
echo "Converting tracklets from $XML to labels in $OUT_DIR"
python "$ROOT_DIR/tools/xml_tracklets_to_labels.py" --xml "$XML" --frame_list "$FRAME_LIST" --out_dir "$OUT_DIR"

echo "Finished tracklet -> labels conversion."
