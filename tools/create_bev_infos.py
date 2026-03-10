"""Create info files (custom_infos_*.pkl) and groundtruth database for bev_record dataset.

This script wraps the CustomDataset.create_custom_infos helper and uses the
dataset config to find DATA_PATH. Usage:

  python tools/create_bev_infos.py tools/cfgs/dataset_configs/bev_record_dataset.yaml

It will create `bev_infos_train.pkl`, `bev_infos_val.pkl` and a groundtruth
database under the dataset folder.
"""
import sys
from pathlib import Path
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


def main():
    if len(sys.argv) < 2:
        print('Usage: python tools/create_bev_infos.py <cfg_file>')
        sys.exit(1)
    cfg_file = Path(sys.argv[1])
    cfg = EasyDict(yaml.safe_load(open(cfg_file)))

    data_path = (Path(__file__).resolve().parent.parent / Path(cfg.DATA_PATH)).resolve()
    save_path = data_path
    print('DATA PATH:', data_path)

    create_custom_infos(
        dataset_cfg=cfg,
        class_names=['Vehicle', 'Pedestrian', 'Cyclist'],
        data_path=data_path,
        save_path=save_path,
        workers=4
    )


if __name__ == '__main__':
    main()
