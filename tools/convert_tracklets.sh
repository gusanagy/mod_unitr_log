#!/usr/bin/env bash
# Convenience wrapper to convert tracklet_labels.xml -> per-frame labels for bev dataset

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
XML="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30/annotations/pointclouds/tracklet_labels.xml"
FRAME_LIST="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30/annotations/pointclouds/frame_list.txt"
OUT_DIR="$ROOT_DIR/data/bev_dataset/record_2025-10-15_09-54-30"
Z_MODE="${Z_MODE:-center}"
YAW_OFFSET="${YAW_OFFSET:-0.0}"
YAW_NEGATE="${YAW_NEGATE:-0}"
NO_WRAP_YAW="${NO_WRAP_YAW:-0}"
ANNOTATION_FRAME="${ANNOTATION_FRAME:-lidar}"
POSES_JSON="${POSES_JSON:-$OUT_DIR/matrizes_finais_bev.json}"
LIDAR_SENSOR_KEY="${LIDAR_SENSOR_KEY:-lidar_front_link}"
SENSOR_POSE_CONVENTION="${SENSOR_POSE_CONVENTION:-base_to_sensor}"

mkdir -p "$OUT_DIR"
echo "Converting tracklets from $XML to labels in $OUT_DIR"
CMD=(
  python "$ROOT_DIR/tools/xml_tracklets_to_labels.py"
  --xml "$XML"
  --frame_list "$FRAME_LIST"
  --out_dir "$OUT_DIR"
  --z_mode "$Z_MODE"
  --yaw_offset "$YAW_OFFSET"
  --annotation_frame "$ANNOTATION_FRAME"
)
if [[ "$YAW_NEGATE" == "1" ]]; then
  CMD+=(--yaw_negate)
fi
if [[ "$NO_WRAP_YAW" == "1" ]]; then
  CMD+=(--no_wrap_yaw)
fi
if [[ "$ANNOTATION_FRAME" == "base" ]]; then
  CMD+=(
    --poses_json "$POSES_JSON"
    --lidar_sensor_key "$LIDAR_SENSOR_KEY"
    --sensor_pose_convention "$SENSOR_POSE_CONVENTION"
  )
fi
"${CMD[@]}"

echo "Finished tracklet -> labels conversion."
