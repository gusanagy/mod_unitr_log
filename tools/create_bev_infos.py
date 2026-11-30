"""Create info files (custom_infos_*.pkl) and groundtruth database for bev_record dataset.

This script wraps the CustomDataset.create_custom_infos helper and uses the
dataset config to find DATA_PATH. Usage:

  python tools/create_bev_infos.py tools/cfgs/dataset_configs/bev_record_dataset.yaml

It will create `bev_infos_train.pkl`, `bev_infos_val.pkl` and a groundtruth
database under the dataset folder.
"""
import sys
import json
import pickle
import shutil
from pathlib import Path
import numpy as np
import yaml
from easydict import EasyDict

# Ensure repository root is on PYTHONPATH so we can import pcdet.
# tools/_init_path.py (provided in the repo) will add the root to sys.path
repo_root = Path(__file__).resolve().parent.parent
# Always ensure the repo root is on sys.path so `import pcdet` works regardless
# of how the script is invoked (from tools/ or repo root).
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

try:
    from pcdet.datasets.custom.custom_dataset import create_custom_infos
except Exception as e:
    print('Failed to import pcdet; ensure you run this script from the repository or that the repo root is readable.')
    print('repo_root inserted to sys.path:', repo_root)
    raise


def _to_serializable(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.float32, np.float64, np.float16)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serializable(v) for v in obj]
    return obj


def export_camera_metadata(info_pkl: Path, output_json: Path):
    if not info_pkl.exists():
        return
    with open(info_pkl, 'rb') as f:
        infos = pickle.load(f)

    metadata = {}
    for info in infos:
        if 'cams' not in info:
            continue
        frame_id = str(info.get('point_cloud', {}).get('lidar_idx', ''))
        if frame_id == '':
            continue
        metadata[frame_id] = {
            'point_cloud': info.get('point_cloud', {}),
            'cams': info['cams'],
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, 'w') as f:
        json.dump(_to_serializable(metadata), f, indent=2)
    print(f'Camera metadata saved to {output_json} ({len(metadata)} frames)')


def main():
    if len(sys.argv) < 2:
        print('Usage: python tools/create_bev_infos.py <cfg_file>')
        sys.exit(1)
    cfg_file = Path(sys.argv[1])
    cfg = EasyDict(yaml.safe_load(open(cfg_file)))

    data_path = (Path(__file__).resolve().parent.parent / Path(cfg.DATA_PATH)).resolve()
    save_path = data_path
    print('DATA PATH:', data_path)

    class_names = cfg.get('CLASS_NAMES', None)
    if class_names is None:
        labels_dir = data_path / 'labels'
        inferred = set()
        for label_path in sorted(labels_dir.glob('*.txt')):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 8:
                        inferred.add(parts[-1])
        class_names = sorted(inferred)

    if len(class_names) == 0:
        raise RuntimeError(f'No classes found. Set CLASS_NAMES in cfg or provide labels in {data_path / "labels"}')

    print('CLASS NAMES:', class_names)

    create_custom_infos(
        dataset_cfg=cfg,
        class_names=class_names,
        data_path=data_path,
        save_path=save_path,
        workers=4
    )

    # Keep compatibility with bev_record_dataset.yaml expected filenames.
    compat_files = {
        'custom_infos_train.pkl': 'bev_infos_train.pkl',
        'custom_infos_val.pkl': 'bev_infos_val.pkl',
        'custom_dbinfos_train.pkl': 'bev_dbinfos_train.pkl',
    }
    for src_name, dst_name in compat_files.items():
        src = save_path / src_name
        dst = save_path / dst_name
        if src.exists():
            shutil.copy2(src, dst)
            print(f'Copied {src.name} -> {dst.name}')

    export_camera_metadata(save_path / 'custom_infos_train.pkl', save_path / 'camera_metadata_train.json')
    export_camera_metadata(save_path / 'custom_infos_val.pkl', save_path / 'camera_metadata_val.json')


if __name__ == '__main__':
    main()
