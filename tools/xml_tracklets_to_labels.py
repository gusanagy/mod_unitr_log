"""Parse tracklet_labels.xml and generate per-frame label text files.

Expected inputs:
 - tracklet_labels.xml (boost serialization style as in dataset)
 - pointclouds/frame_list.txt mapping frame indices to timestamps

Output:
 - data/bev_dataset/record_xxx/labels/<timestamp>.txt with lines:
       x y z l w h angle class_name

By default, objectType names are preserved as class names. Use --class_map only
if you want to remap classes explicitly.

Usage:
  python tools/xml_tracklets_to_labels.py --xml path/to/tracklet_labels.xml \
      --frame_list path/to/frame_list.txt --out_dir data/bev_dataset/record_xxx

Optional geometry controls:
  --z_mode center|bottom|top
      How to interpret tz in XML. Output labels always store box center-z.
      center: z = tz
      bottom: z = tz + h/2
      top:    z = tz - h/2
  --yaw_offset <rad>
      Add constant offset to rz.
  --yaw_negate
      Use -rz before applying yaw_offset.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import collections
import math

import numpy as np


DEFAULT_CLASS_MAP = {}


def parse_frame_list(frame_list_path: Path):
    mapping = {}
    with open(frame_list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                idx, ts = int(parts[0]), parts[1]
                mapping[idx] = ts
    return mapping


def parse_tracklets(xml_path: Path):
    tree = ET.parse(str(xml_path))
    root = tree.getroot()
    # find all item under tracklets
    items = root.findall('.//item')
    # The file contains a mixture of nested items; we'll iterate and find those with objectType
    tracklets = []
    for item in items:
        objType = item.find('objectType')
        if objType is None:
            continue
        # This is a tracklet
        t = {}
        t['objectType'] = objType.text.strip()
        # dims
        h = item.find('h')
        w = item.find('w')
        l = item.find('l')
        t['h'] = float(h.text) if h is not None else 0.0
        t['w'] = float(w.text) if w is not None else 0.0
        t['l'] = float(l.text) if l is not None else 0.0
        first_frame = item.find('first_frame')
        t['first_frame'] = int(first_frame.text) if first_frame is not None else 0

        poses = []
        poses_node = item.find('poses')
        if poses_node is not None:
            for p in poses_node.findall('item'):
                tx = p.find('tx')
                ty = p.find('ty')
                tz = p.find('tz')
                rz = p.find('rz')
                if tx is None or ty is None or tz is None:
                    continue
                pose = {
                    'tx': float(tx.text),
                    'ty': float(ty.text),
                    'tz': float(tz.text),
                    'rz': float(rz.text) if rz is not None else 0.0
                }
                poses.append(pose)
        t['poses'] = poses
        tracklets.append(t)
    return tracklets


def _wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_to_rotmat(yaw):
    c = math.cos(yaw)
    s = math.sin(yaw)
    return np.array(
        [[c, -s, 0.0],
         [s,  c, 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _yaw_from_rotmat(rot):
    return math.atan2(float(rot[1, 0]), float(rot[0, 0]))


def _load_lidar_from_base_transform(poses_json_path, lidar_sensor_key, sensor_pose_convention):
    with open(poses_json_path, 'r') as f:
        records = json.load(f)

    if not isinstance(records, list) or len(records) == 0:
        raise ValueError(f'Invalid poses JSON: {poses_json_path}')

    sensors = None
    for record in records:
        if isinstance(record, dict) and isinstance(record.get('sensors'), dict):
            sensors = record['sensors']
            break

    if sensors is None:
        raise ValueError(f'No "sensors" block found in {poses_json_path}')
    if lidar_sensor_key not in sensors:
        raise KeyError(f'Lidar sensor key "{lidar_sensor_key}" not found in {poses_json_path}')

    lidar_pose = np.asarray(sensors[lidar_sensor_key], dtype=np.float64)
    if lidar_pose.shape != (4, 4):
        raise ValueError(
            f'Expected a 4x4 pose for "{lidar_sensor_key}" in {poses_json_path}, got shape {lidar_pose.shape}'
        )

    pose_convention = str(sensor_pose_convention).lower()
    if pose_convention == 'base_to_sensor':
        return lidar_pose
    if pose_convention == 'sensor_to_base':
        return np.linalg.inv(lidar_pose)
    raise ValueError(f'Unsupported sensor_pose_convention: {sensor_pose_convention}')


def _transform_center_and_yaw(x, y, z, yaw, lidar_from_source):
    center_src = np.array([x, y, z, 1.0], dtype=np.float64)
    center_lidar = lidar_from_source @ center_src
    rot_lidar_box = lidar_from_source[:3, :3] @ _yaw_to_rotmat(yaw)
    yaw_lidar = _wrap_to_pi(_yaw_from_rotmat(rot_lidar_box))
    return float(center_lidar[0]), float(center_lidar[1]), float(center_lidar[2]), yaw_lidar


def _sample_id_sort_key(sample_id):
    try:
        return (0, float(sample_id))
    except Exception:
        return (1, str(sample_id))


def build_labels_per_frame(
    tracklets,
    frame_map,
    class_map,
    z_mode='center',
    yaw_offset=0.0,
    yaw_negate=False,
    wrap_yaw=True,
    lidar_from_annotation=None,
):
    # labels[ts] = list of label lines
    labels = collections.defaultdict(list)
    for tr in tracklets:
        cls = class_map.get(tr['objectType'], tr['objectType'])
        first = tr['first_frame']
        for offset, pose in enumerate(tr['poses']):
            frame_idx = first + offset
            ts = frame_map.get(frame_idx)
            if ts is None:
                # missing frame mapping
                continue
            # pose tx,ty,tz and dims: reorder to x y z l w h angle
            x = pose['tx']
            y = pose['ty']
            z = pose['tz']
            l = tr['l']
            w = tr['w']
            h = tr['h']
            if z_mode == 'bottom':
                z = z + 0.5 * h
            elif z_mode == 'top':
                z = z - 0.5 * h
            elif z_mode != 'center':
                raise ValueError(f'Unsupported z_mode: {z_mode}')

            angle = pose.get('rz', 0.0)
            if yaw_negate:
                angle = -angle
            angle = angle + float(yaw_offset)
            if lidar_from_annotation is not None:
                x, y, z, angle = _transform_center_and_yaw(x, y, z, angle, lidar_from_annotation)
            if wrap_yaw:
                angle = _wrap_to_pi(angle)
            line = f"{x} {y} {z} {l} {w} {h} {angle} {cls}"
            labels[ts].append(line)
    return labels


def save_labels(labels_dict, out_labels_dir: Path):
    out_labels_dir.mkdir(parents=True, exist_ok=True)
    for ts, lines in labels_dict.items():
        with open(out_labels_dir / f"{ts}.txt", 'w') as f:
            for ln in lines:
                f.write(ln + '\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--xml', required=True, type=str)
    parser.add_argument('--frame_list', required=True, type=str)
    parser.add_argument('--out_dir', required=True, type=str)
    parser.add_argument('--class_map', required=False, type=str, default='')
    parser.add_argument('--z_mode', required=False, type=str, default='center', choices=['center', 'bottom', 'top'])
    parser.add_argument('--yaw_offset', required=False, type=float, default=0.0)
    parser.add_argument('--yaw_negate', action='store_true')
    parser.add_argument('--no_wrap_yaw', action='store_true')
    parser.add_argument('--annotation_frame', required=False, type=str, default='lidar', choices=['lidar', 'base'])
    parser.add_argument('--poses_json', required=False, type=str, default='')
    parser.add_argument('--lidar_sensor_key', required=False, type=str, default='lidar_front_link')
    parser.add_argument(
        '--sensor_pose_convention',
        required=False,
        type=str,
        default='base_to_sensor',
        choices=['base_to_sensor', 'sensor_to_base'],
    )
    args = parser.parse_args()

    xml_path = Path(args.xml)
    frame_list = Path(args.frame_list)
    out_dir = Path(args.out_dir)
    labels_out = out_dir / 'labels'

    frame_map = parse_frame_list(frame_list)
    tracklets = parse_tracklets(xml_path)

    # class_map parsing (optional) – expected format: key1:val1,key2:val2
    # If omitted, class names from objectType are kept as-is.
    class_map = DEFAULT_CLASS_MAP.copy()
    if args.class_map:
        for pair in args.class_map.split(','):
            if ':' in pair:
                k, v = pair.split(':', 1)
                class_map[k.strip()] = v.strip()

    lidar_from_annotation = None
    if args.annotation_frame == 'base':
        if not args.poses_json:
            raise ValueError('--poses_json is required when --annotation_frame=base')
        lidar_from_annotation = _load_lidar_from_base_transform(
            poses_json_path=Path(args.poses_json),
            lidar_sensor_key=args.lidar_sensor_key,
            sensor_pose_convention=args.sensor_pose_convention,
        )

    labels_dict = build_labels_per_frame(
        tracklets=tracklets,
        frame_map=frame_map,
        class_map=class_map,
        z_mode=args.z_mode,
        yaw_offset=args.yaw_offset,
        yaw_negate=args.yaw_negate,
        wrap_yaw=not args.no_wrap_yaw,
        lidar_from_annotation=lidar_from_annotation,
    )
    save_labels(labels_dict, labels_out)

    # Keep the split temporal and numerically ordered for float timestamps.
    sample_ids = sorted(labels_dict.keys(), key=_sample_id_sort_key)
    imageset_dir = out_dir / 'ImageSets'
    imageset_dir.mkdir(parents=True, exist_ok=True)
    n = len(sample_ids)
    ntrain = int(n * 0.8)
    with open(imageset_dir / 'train.txt', 'w') as f:
        for ts in sample_ids[:ntrain]:
            f.write(str(ts) + '\n')
    with open(imageset_dir / 'val.txt', 'w') as f:
        for ts in sample_ids[ntrain:]:
            f.write(str(ts) + '\n')

    if args.annotation_frame == 'base':
        print(
            f'Applied base->lidar annotation transform from {args.poses_json} '
            f'(lidar_sensor_key={args.lidar_sensor_key}, convention={args.sensor_pose_convention})'
        )

    print(f'Saved {len(sample_ids)} label files to {labels_out} and ImageSets to {imageset_dir}')


if __name__ == '__main__':
    main()
