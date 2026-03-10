"""
BevRecordDataset

A thin wrapper over CustomDataset that points defaults to the bev_dataset/record structure
created by the conversion scripts. It reuses the same interfaces as CustomDataset and only
changes logging and a few defaults if needed.

Expect structure under root_path (e.g. data/bev_dataset/record_...):
  - points/<timestamp>.npy
  - labels/<timestamp>.txt
  - ImageSets/train.txt, ImageSets/val.txt
  - (optional) bev infos produced by create_infos step

This file was created to register a dataset name 'BevRecordDataset' that can be
selected in a dataset config (see tools/cfgs/dataset_configs/bev_record_dataset.yaml).
"""
from ..custom.custom_dataset import CustomDataset


class BevRecordDataset(CustomDataset):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        # delegate to CustomDataset but keep the class name and logger
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger)
        # no further changes required for the basic pipeline since conversion scripts
        # create files in the same layout expected by CustomDataset (points/, labels/, ImageSets/)
