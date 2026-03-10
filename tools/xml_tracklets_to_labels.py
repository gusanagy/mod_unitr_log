"""Parse tracklet_labels.xml and generate per-frame label text files.

Expected inputs:
 - tracklet_labels.xml (boost serialization style as in dataset)
 - pointclouds/frame_list.txt mapping frame indices to timestamps

Output:
 - data/bev_dataset/record_xxx/labels/<timestamp>.txt with lines:
       x y z l w h angle class_name

Default mapping (objectType -> class):
  navegavel -> Vehicle
  humano -> Pedestrian
  carga -> Cyclist
  maquina -> Vehicle

Usage:
  python tools/xml_tracklets_to_labels.py --xml path/to/tracklet_labels.xml \
      --frame_list path/to/frame_list.txt --out_dir data/bev_dataset/record_xxx
"""
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET
import collections


DEFAULT_CLASS_MAP = {
    'navegavel': 'Vehicle',
    'humano': 'Pedestrian',
    'carga': 'Cyclist',
    'maquina': 'Vehicle'
}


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


def build_labels_per_frame(tracklets, frame_map, class_map):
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
            angle = pose.get('rz', 0.0)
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
    args = parser.parse_args()

    xml_path = Path(args.xml)
    frame_list = Path(args.frame_list)
    out_dir = Path(args.out_dir)
    labels_out = out_dir / 'labels'

    frame_map = parse_frame_list(frame_list)
    tracklets = parse_tracklets(xml_path)

    # class_map parsing (optional) – expected format: key1:val1,key2:val2
    class_map = DEFAULT_CLASS_MAP.copy()
    if args.class_map:
        for pair in args.class_map.split(','):
            if ':' in pair:
                k, v = pair.split(':', 1)
                class_map[k.strip()] = v.strip()

    labels_dict = build_labels_per_frame(tracklets, frame_map, class_map)
    save_labels(labels_dict, labels_out)

    # also create ImageSets files (simple split)
    sample_ids = sorted(labels_dict.keys())
    imageset_dir = out_dir / 'ImageSets'
    imageset_dir.mkdir(parents=True, exist_ok=True)
    # create a simple train/val split: 80/20
    n = len(sample_ids)
    ntrain = int(n * 0.8)
    with open(imageset_dir / 'train.txt', 'w') as f:
        for ts in sample_ids[:ntrain]:
            f.write(str(ts) + '\n')
    with open(imageset_dir / 'val.txt', 'w') as f:
        for ts in sample_ids[ntrain:]:
            f.write(str(ts) + '\n')

    print(f'Saved {len(sample_ids)} label files to {labels_out} and ImageSets to {imageset_dir}')


if __name__ == '__main__':
    main()
