#!/usr/bin/env bash
# Convenience bash wrapper to convert PCD files to NPY for the record dataset.
# Usage: ./tools/convert_pcds.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
PCD_DIR="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30/annotations/pointclouds/velodyne_points"
FRAME_LIST="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30/annotations/pointclouds/frame_list.txt"
OUT_DIR="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30/points"

mkdir -p "$OUT_DIR"
echo "Converting PCDs from $PCD_DIR to $OUT_DIR"
python "$ROOT_DIR/tools/pcd_to_npy.py" --pcd_dir "$PCD_DIR" --frame_list "$FRAME_LIST" --out_dir "$OUT_DIR"

echo "Finished PCD -> NPY conversion."
