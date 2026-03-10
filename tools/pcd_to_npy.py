"""Convert a directory of PCD files to .npy point arrays.

This script expects PCD files named by timestamp (or any name). It will read
the PCD using open3d (recommended) and save a Nx4 float32 numpy array with
columns [x,y,z,intensity]. If intensity is missing, it will be filled with 0s.

Usage:
    python tools/pcd_to_npy.py --pcd_dir /path/to/velodyne_points/data \
        --frame_list /path/to/pointclouds/frame_list.txt \
        --out_dir /path/to/data/bev_dataset/record_xxx/points

Note: Requires open3d. Install with `pip install open3d` if missing.
"""
import argparse
from pathlib import Path
import numpy as np
import sys


def read_pcd_open3d(path: Path):
    """Try to read PCD using open3d if available, otherwise fall back to a
    lightweight parser that supports common PCD layouts (ASCII and
    binary_little_endian) with float32 fields (x,y,z,intensity).
    """
    try:
        import open3d as o3d
    except Exception:
        # fall back to pure-python parser
        return read_pcd_fallback(path)

    pcd = o3d.io.read_point_cloud(str(path))
    pts = np.asarray(pcd.points, dtype=np.float32)
    # try to get intensity; open3d may store it in colors or not at all
    intensity = None
    try:
        colors = np.asarray(pcd.colors)
        if colors.shape[0] == pts.shape[0] and colors.shape[1] >= 1:
            # use luminance as a proxy if available
            intensity = colors.mean(axis=1, keepdims=True).astype(np.float32)
    except Exception:
        intensity = None

    if intensity is None:
        intensity = np.zeros((pts.shape[0], 1), dtype=np.float32)

    arr = np.hstack((pts, intensity)).astype(np.float32)
    return arr


def read_pcd_fallback(path: Path):
    """A simple PCD reader supporting ASCII and binary_little_endian common
    cases. It reads the header to find FIELDS, SIZE, TYPE, COUNT and POINTS and
    then parses the data portion accordingly. This is not a fully general PCD
    implementation but works for typical Velodyne-style PCDs with fields
    x y z [intensity]."""
    with open(path, 'rb') as f:
        header_lines = []
        # read header
        while True:
            line = f.readline()
            if not line:
                break
            header_lines.append(line.decode('utf-8', errors='ignore').rstrip())
            if line.strip().startswith(b'DATA'):
                break

        header = '\n'.join(header_lines)
        # parse header
        def get_val(key):
            for ln in header_lines:
                if ln.startswith(key):
                    return ln.split(' ', 1)[1].strip()
            return None

        fields = get_val('FIELDS')
        sizes = get_val('SIZE')
        types = get_val('TYPE')
        counts = get_val('COUNT')
        data_type = get_val('DATA')
        points = get_val('POINTS')

        if fields is None:
            raise RuntimeError(f'PCD header missing FIELDS: {path}')

        field_names = fields.split()
        sizes = [int(x) for x in sizes.split()] if sizes else [4] * len(field_names)
        types = types.split() if types else ['F'] * len(field_names)
        counts = [int(x) for x in counts.split()] if counts else [1] * len(field_names)
        n_points = int(points) if points is not None else None

        # calculate numpy dtype for raw read assuming little-endian
        # only handle common cases where each field is a single value and size 4
        single_float32 = all(t == 'F' and s == 4 and c == 1 for t, s, c in zip(types, sizes, counts))

        # read remaining bytes
        remainder = f.read()

        if data_type is not None and data_type.lower().startswith('ascii'):
            text = remainder.decode('utf-8', errors='ignore')
            # split by whitespace lines
            vals = [list(map(float, ln.strip().split())) for ln in text.splitlines() if ln.strip()]
            arr = np.asarray(vals, dtype=np.float32)
        else:
            # binary case, assume float32 layout if simple
            if not single_float32:
                # fallback: try to interpret as float32 sequence
                try:
                    arr = np.frombuffer(remainder, dtype=np.float32)
                    if n_points is not None:
                        arr = arr.reshape((n_points, -1))
                    else:
                        arr = arr.reshape((-1, len(field_names)))
                except Exception as e:
                    raise RuntimeError(f'Binary PCD parsing failed for {path}: {e}')
            else:
                arr = np.frombuffer(remainder, dtype=np.float32)
                if n_points is not None:
                    arr = arr.reshape((n_points, len(field_names)))
                else:
                    arr = arr.reshape((-1, len(field_names)))

        # ensure arr has at least x,y,z
        if arr.shape[1] < 3:
            raise RuntimeError(f'PCD data has fewer than 3 columns: {path}')

        # build output Nx4: x,y,z,intensity
        x = arr[:, 0:3].astype(np.float32)
        if arr.shape[1] >= 4:
            intensity = arr[:, 3:4].astype(np.float32)
        else:
            intensity = np.zeros((x.shape[0], 1), dtype=np.float32)

        out = np.hstack((x, intensity)).astype(np.float32)
        return out


def parse_frame_list(frame_list_path: Path):
    mapping = {}
    if not frame_list_path.exists():
        return mapping
    with open(frame_list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                idx, ts = parts[0], parts[1]
                mapping[int(idx)] = ts
    return mapping


def main():
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parent.parent
    default_pcd = repo_root / 'data' / 'record_2025-10-15_09-54-30' / 'pointclouds' / 'velodyne_points' / 'data'
    default_frame_list = repo_root / 'data' / 'record_2025-10-15_09-54-30' / 'pointclouds' / 'frame_list.txt'
    default_out = repo_root / 'data' / 'bev_dataset' / 'record_2025-10-15_09-54-30' / 'points'

    parser.add_argument('--pcd_dir', required=False, type=str, default=str(default_pcd))
    parser.add_argument('--frame_list', required=False, type=str, default=str(default_frame_list))
    parser.add_argument('--out_dir', required=False, type=str, default=str(default_out))
    parser.add_argument('--ext', type=str, default='.pcd')
    args = parser.parse_args()

    pcd_dir = Path(args.pcd_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame_map = parse_frame_list(Path(args.frame_list)) if args.frame_list else {}

    files = sorted([p for p in pcd_dir.iterdir() if p.suffix.lower() == args.ext.lower()])
    if len(files) == 0:
        print('No PCD files found in', pcd_dir)
        sys.exit(1)

    print(f'Found {len(files)} pcd files. Converting to {out_dir} ...')
    for p in files:
        try:
            arr = read_pcd_open3d(p)
        except Exception as e:
            print(f'Failed to read {p}: {e}')
            continue

        # determine output name: try to match frame_list index by ordering
        name = p.stem
        # if we have frame_map and p.stem is an index, prefer mapped ts
        out_name = name
        # save
        out_path = out_dir / (out_name + '.npy')
        np.save(str(out_path), arr)
        print('Saved', out_path)


if __name__ == '__main__':
    main()
