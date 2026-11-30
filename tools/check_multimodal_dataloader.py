#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from easydict import EasyDict

import _init_path  # noqa: F401
from pcdet.datasets import build_dataloader
from pcdet.utils import common_utils


def shape_of(value):
    if isinstance(value, torch.Tensor):
        return tuple(value.shape)
    if isinstance(value, np.ndarray):
        return value.shape
    if isinstance(value, list):
        return f'list(len={len(value)})'
    return type(value).__name__


def main():
    parser = argparse.ArgumentParser(description='Validate multimodal dataloader keys/shapes for BEV record dataset')
    parser.add_argument(
        '--cfg_file',
        type=str,
        default='tools/cfgs/dataset_configs/bev_record_multimodal_dataset.yaml'
    )
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    args = parser.parse_args()

    cfg_path = Path(args.cfg_file)
    cfg = EasyDict(yaml.safe_load(open(cfg_path)))
    logger = common_utils.create_logger()

    dataset, dataloader, _ = build_dataloader(
        dataset_cfg=cfg,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=False,
        workers=args.workers,
        logger=logger,
        training=True
    )
    print(f'Dataset: {cfg.DATASET} | samples: {len(dataset)}')
    batch = next(iter(dataloader))

    print('Batch keys:')
    for key in sorted(batch.keys()):
        print(f'  - {key}: {shape_of(batch[key])}')

    if 'camera_imgs' in batch:
        print(f"camera_imgs shape = {tuple(batch['camera_imgs'].shape)}  # expected (B, N, C, H, W)")
    if 'lidar2image' in batch:
        print(f"lidar2image shape = {shape_of(batch['lidar2image'])}  # expected (B, N, 4, 4)")
    if 'camera_intrinsics' in batch:
        print(f"camera_intrinsics shape = {shape_of(batch['camera_intrinsics'])}  # expected (B, N, 4, 4)")
    if 'img_aug_matrix' in batch:
        print(f"img_aug_matrix shape = {shape_of(batch['img_aug_matrix'])}  # expected (B, N, 4, 4)")


if __name__ == '__main__':
    main()
