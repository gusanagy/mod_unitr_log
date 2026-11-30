import copy
import json
import math
import os
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

from ...ops.roiaware_pool3d import roiaware_pool3d_utils
from ...utils import common_utils
from ..dataset import DatasetTemplate


class CustomDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        """
        Args:
            root_path:
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.root_path = Path(self.root_path).resolve()
        self.split = self.dataset_cfg.DATA_SPLIT[self.mode]

        split_dir = os.path.join(self.root_path, 'ImageSets', (self.split + '.txt'))
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if os.path.exists(split_dir) else None

        # Keep defaults explicit so DatasetTemplate.prepare_data can safely access them.
        self.use_map = False
        self.map_classes = []
        self.use_camera = False

        self.camera_config = self.dataset_cfg.get('CAMERA_CONFIG', None)
        self.camera_image_config = None
        self.camera_order = []
        self.camera_dirs = {}
        self.camera_sync_strategy = 'nearest'
        self.camera_sync_max_dt = 0.05
        self.camera_allow_missing = False
        self.camera_file_index = {}
        self.camera_calib = {}
        self.camera_extrinsics = {}
        self.map_pose_timestamps = np.array([], dtype=np.float64)
        self.map_pose_matrices = []
        self.map_ref_from_car = []
        self.map_pose_max_dt = 2.0
        self.map_pose_allow_interpolation = True
        self.map_location_name = 'mapa_plastipak'

        if self.camera_config is not None and self.camera_config.get('USE_CAMERA', False):
            self.use_camera = True
            self.camera_image_config = self.camera_config.get('IMAGE', None)
            self._init_camera_support()

        self.map_config = self.dataset_cfg.get('MAP_CONFIG', None)
        if self.map_config is not None and self.map_config.get('USE_MAP', False):
            self.use_map = True
            self.map_classes = list(self.map_config.get('CLASS_NAMES', []))
            self._init_map_support()

        self.custom_infos = []
        self.include_data(self.mode)
        cfg_map = self.dataset_cfg.get('MAP_CLASS_TO_KITTI', None)
        if cfg_map is None:
            # Default to identity mapping so evaluation uses dataset-native class names.
            self.map_class_to_kitti = {name: name for name in self.class_names}
        else:
            self.map_class_to_kitti = dict(cfg_map)
            for name in self.class_names:
                self.map_class_to_kitti.setdefault(name, name)

    @staticmethod
    def _parse_ts(text):
        try:
            return float(str(text))
        except Exception:
            return None

    def _init_camera_support(self):
        default_order = ['zed_left', 'fisheye_left', 'fisheye_right']
        self.camera_order = list(self.camera_config.get('CAMERA_ORDER', default_order))

        sync_cfg = self.camera_config.get('SYNC', {})
        self.camera_sync_strategy = str(sync_cfg.get('STRATEGY', 'nearest')).lower()
        self.camera_sync_max_dt = float(sync_cfg.get('MAX_TIME_DIFF_SEC', 0.05))
        self.camera_allow_missing = bool(sync_cfg.get('ALLOW_MISSING', False))

        default_dir_map = {
            'zed_left': 'data/zed_left',
            'zed_right': 'data/zed_right',
            'fisheye_left': 'data/fisheye_left',
            'fisheye_right': 'data/fisheye_right',
            'fish_eye_left': 'data/fisheye_left',
            'fish_eye_right': 'data/fisheye_right',
        }
        dir_map = dict(default_dir_map)
        dir_map.update(dict(self.camera_config.get('CAMERA_DIR_MAP', {})))

        for cam in self.camera_order:
            rel = dir_map.get(cam, f'data/{cam}')
            cam_dir = (self.root_path / rel).resolve()
            if not cam_dir.exists():
                raise FileNotFoundError(f'Camera directory not found for "{cam}": {cam_dir}')
            self.camera_dirs[cam] = cam_dir

        self._build_camera_file_index()
        self._load_camera_calibrations()
        self._load_camera_extrinsics()

    def _init_map_support(self):
        pose_file = self.root_path / self.map_config.get('POSES_FILE', 'matrizes_finais_bev.json')
        if not pose_file.exists():
            raise FileNotFoundError(f'Map poses file not found: {pose_file}')

        with open(pose_file, 'r') as f:
            records = json.load(f)
        if not isinstance(records, list) or len(records) == 0:
            raise ValueError(f'Invalid map poses json: {pose_file}')

        lidar_sensor_key = self.map_config.get(
            'LIDAR_SENSOR_KEY',
            self.camera_config.get('LIDAR_SENSOR_KEY', 'lidar_front_link') if self.camera_config is not None else 'lidar_front_link'
        )

        timestamps = []
        poses = []
        ref_from_car_list = []
        for row in records:
            if not isinstance(row, dict):
                continue
            if 'timestamp' not in row or 'ego_pose' not in row:
                continue
            sensors = row.get('sensors', {})
            if lidar_sensor_key not in sensors:
                continue
            try:
                timestamps.append(float(row['timestamp']))
                poses.append(np.asarray(row['ego_pose'], dtype=np.float64))
                ref_from_car_list.append(np.asarray(sensors[lidar_sensor_key], dtype=np.float64))
            except Exception:
                continue

        if len(timestamps) == 0:
            raise RuntimeError(f'No valid pose records found in {pose_file} for lidar key "{lidar_sensor_key}"')

        order = np.argsort(np.asarray(timestamps, dtype=np.float64))
        self.map_pose_timestamps = np.asarray([timestamps[i] for i in order], dtype=np.float64)
        self.map_pose_matrices = [poses[i] for i in order]
        self.map_ref_from_car = [ref_from_car_list[i] for i in order]
        self.map_pose_max_dt = float(self.map_config.get('POSE_MAX_TIME_DIFF_SEC', 2.0))
        self.map_pose_allow_interpolation = bool(self.map_config.get('ALLOW_POSE_INTERPOLATION', True))
        self.map_location_name = str(self.map_config.get('LOCATION_NAME', 'mapa_plastipak'))

    @staticmethod
    def _yaw_from_matrix(mat):
        return math.atan2(float(mat[1, 0]), float(mat[0, 0]))

    @staticmethod
    def _wrap_angle(angle):
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @classmethod
    def _interp_angle(cls, a0, a1, ratio):
        delta = cls._wrap_angle(a1 - a0)
        return cls._wrap_angle(a0 + ratio * delta)

    @classmethod
    def _interpolate_pose(cls, pose0, pose1, ratio):
        ratio = float(np.clip(ratio, 0.0, 1.0))
        out = np.eye(4, dtype=np.float64)
        out[:3, 3] = (1.0 - ratio) * pose0[:3, 3] + ratio * pose1[:3, 3]
        yaw0 = cls._yaw_from_matrix(pose0)
        yaw1 = cls._yaw_from_matrix(pose1)
        yaw = cls._interp_angle(yaw0, yaw1, ratio)
        c, s = math.cos(yaw), math.sin(yaw)
        out[:3, :3] = np.array(
            [[c, -s, 0.0],
             [s,  c, 0.0],
             [0.0, 0.0, 1.0]],
            dtype=np.float64
        )
        return out

    def _resolve_map_pose(self, sample_idx):
        if self.map_pose_timestamps.size == 0:
            raise RuntimeError('Map support enabled but no poses were loaded')

        frame_ts = self._parse_ts(sample_idx)
        if frame_ts is None:
            raise ValueError(f'Frame id is not a numeric timestamp: {sample_idx}')

        ts = self.map_pose_timestamps
        pos = int(np.searchsorted(ts, frame_ts))

        if self.map_pose_allow_interpolation and 0 < pos < ts.size:
            t0, t1 = float(ts[pos - 1]), float(ts[pos])
            if t1 > t0:
                if abs(frame_ts - t0) <= self.map_pose_max_dt and abs(t1 - frame_ts) <= self.map_pose_max_dt:
                    ratio = (frame_ts - t0) / (t1 - t0)
                    ego_pose = self._interpolate_pose(self.map_pose_matrices[pos - 1], self.map_pose_matrices[pos], ratio)
                    ref_from_car = self.map_ref_from_car[pos - 1]
                    return ego_pose.astype(np.float32), ref_from_car.astype(np.float32)

        candidate_idxs = []
        if pos < ts.size:
            candidate_idxs.append(pos)
        if pos > 0:
            candidate_idxs.append(pos - 1)
        if len(candidate_idxs) == 0:
            raise RuntimeError(f'No pose candidates found for frame {sample_idx}')

        best_idx = min(candidate_idxs, key=lambda idx: abs(float(ts[idx] - frame_ts)))
        best_dt = abs(float(ts[best_idx] - frame_ts))
        if best_dt > self.map_pose_max_dt:
            raise RuntimeError(
                f'Nearest pose for frame {sample_idx} is too far away: dt={best_dt:.3f}s (limit={self.map_pose_max_dt:.3f}s)'
            )
        return self.map_pose_matrices[best_idx].astype(np.float32), self.map_ref_from_car[best_idx].astype(np.float32)

    def _build_camera_file_index(self):
        exts = ['*.png', '*.jpg', '*.jpeg', '*.bmp']
        for cam, cam_dir in self.camera_dirs.items():
            files = []
            for ext in exts:
                files.extend(cam_dir.glob(ext))
            files = sorted(set(files))

            timestamps = []
            rel_paths = []
            stem_to_rel = {}
            for p in files:
                ts = self._parse_ts(p.stem)
                if ts is None:
                    continue
                timestamps.append(ts)
                rel = self._as_relpath_to_root(p)
                rel_paths.append(rel)
                stem_to_rel[p.stem] = rel

            self.camera_file_index[cam] = {
                'timestamps': np.array(timestamps, dtype=np.float64),
                'paths': rel_paths,
                'stem_to_rel': stem_to_rel,
            }

    def _as_relpath_to_root(self, path: Path):
        try:
            return str(path.relative_to(self.root_path).as_posix())
        except ValueError:
            return str(Path(os.path.relpath(path, self.root_path)).as_posix())

    @staticmethod
    def _parse_camera_info_csv(csv_path: Path):
        if not csv_path.exists():
            raise FileNotFoundError(f'Calibration file not found: {csv_path}')
        rows = {}
        with open(csv_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = [x.strip() for x in line.split(',') if x.strip() != '']
                if len(parts) < 2:
                    continue
                rows[parts[0]] = parts[1:]

        width = int(float(rows.get('width', ['0'])[0]))
        height = int(float(rows.get('height', ['0'])[0]))
        if 'K' not in rows:
            raise ValueError(f'Missing "K" intrinsics in {csv_path}')
        k = np.array([float(x) for x in rows['K']], dtype=np.float32).reshape(3, 3)
        return {'width': width, 'height': height, 'K': k}

    def _load_camera_calibrations(self):
        calib_dir = self.root_path / 'calibrations'
        default_calib_map = {
            'zed_left': 'zed_left_camera_info.csv',
            'zed_right': 'zed_right_camera_info.csv',
            'fisheye_left': 'camera_left_camera_info.csv',
            'fisheye_right': 'camera_right_camera_info.csv',
            'fish_eye_left': 'camera_left_camera_info.csv',
            'fish_eye_right': 'camera_right_camera_info.csv',
        }
        calib_map = dict(default_calib_map)
        calib_map.update(dict(self.camera_config.get('CAMERA_CALIB_FILES', {})))

        for cam in self.camera_order:
            calib_file = calib_map.get(cam)
            if calib_file is None:
                raise KeyError(f'No calibration file mapped for camera "{cam}"')
            self.camera_calib[cam] = self._parse_camera_info_csv(calib_dir / calib_file)

    def _load_camera_extrinsics(self):
        extr_file = self.root_path / self.camera_config.get('EXTRINSICS_FILE', 'matrizes_finais_bev.json')
        if not extr_file.exists():
            raise FileNotFoundError(f'Extrinsics file not found: {extr_file}')

        with open(extr_file, 'r') as f:
            records = json.load(f)
        if not isinstance(records, list) or len(records) == 0:
            raise ValueError(f'Invalid extrinsics JSON: {extr_file}')
        sensors = records[0].get('sensors', {})
        if not sensors:
            raise ValueError(f'No "sensors" block in extrinsics JSON: {extr_file}')

        default_sensor_key_map = {
            'zed_left': 'camera_zed_left_calib_link',
            'zed_right': 'camera_zed_right_calib_link',
            'fisheye_left': 'camera_left_calib_link',
            'fisheye_right': 'camera_right_calib_link',
            'fish_eye_left': 'camera_left_calib_link',
            'fish_eye_right': 'camera_right_calib_link',
        }
        sensor_key_map = dict(default_sensor_key_map)
        sensor_key_map.update(dict(self.camera_config.get('CAMERA_SENSOR_KEYS', {})))

        lidar_sensor_key = self.camera_config.get('LIDAR_SENSOR_KEY', 'lidar_front_link')
        if lidar_sensor_key not in sensors:
            raise KeyError(f'Lidar sensor key "{lidar_sensor_key}" not found in {extr_file}')
        t_base_lidar = np.array(sensors[lidar_sensor_key], dtype=np.float64)

        pose_convention = str(self.camera_config.get('SENSOR_POSE_CONVENTION', 'base_to_sensor')).lower()
        for cam in self.camera_order:
            sensor_key = sensor_key_map.get(cam)
            if sensor_key not in sensors:
                raise KeyError(f'Camera sensor key "{sensor_key}" for "{cam}" not found in {extr_file}')
            t_base_sensor = np.array(sensors[sensor_key], dtype=np.float64)

            if pose_convention == 'base_to_sensor':
                t_sensor_lidar = np.linalg.inv(t_base_sensor) @ t_base_lidar
                t_sensor_ego = t_base_sensor
            elif pose_convention == 'sensor_to_base':
                t_sensor_lidar = t_base_sensor @ np.linalg.inv(t_base_lidar)
                t_sensor_ego = np.linalg.inv(t_base_sensor)
            else:
                raise ValueError(f'Unsupported SENSOR_POSE_CONVENTION: {pose_convention}')

            self.camera_extrinsics[cam] = {
                'sensor2lidar_rotation': t_sensor_lidar[:3, :3].astype(np.float32),
                'sensor2lidar_translation': t_sensor_lidar[:3, 3].astype(np.float32),
                'sensor2ego_matrix': t_sensor_ego.astype(np.float32),
            }

    def _resolve_camera_image(self, cam, sample_idx):
        index = self.camera_file_index.get(cam, None)
        if index is None:
            return None

        sample_idx = str(sample_idx)
        stem_to_rel = index['stem_to_rel']
        if sample_idx in stem_to_rel:
            return stem_to_rel[sample_idx]

        if self.camera_sync_strategy == 'exact':
            return None

        frame_ts = self._parse_ts(sample_idx)
        if frame_ts is None:
            return None
        ts = index['timestamps']
        if ts.size == 0:
            return None

        pos = int(np.searchsorted(ts, frame_ts))
        candidate_idxs = []
        if pos < ts.size:
            candidate_idxs.append(pos)
        if pos > 0:
            candidate_idxs.append(pos - 1)
        if not candidate_idxs:
            return None

        best_idx = None
        best_dt = None
        for idx in candidate_idxs:
            dt = abs(float(ts[idx] - frame_ts))
            if best_dt is None or dt < best_dt:
                best_dt = dt
                best_idx = idx
        if best_idx is None:
            return None
        if best_dt > self.camera_sync_max_dt:
            return None

        return index['paths'][best_idx]

    def _build_cams_info(self, sample_idx):
        cams = {}
        for cam in self.camera_order:
            rel_path = self._resolve_camera_image(cam, sample_idx)
            if rel_path is None:
                if self.camera_allow_missing:
                    return None
                raise FileNotFoundError(
                    f'Failed to sync camera "{cam}" for frame "{sample_idx}" '
                    f'(strategy={self.camera_sync_strategy}, max_dt={self.camera_sync_max_dt}).'
                )
            calib = self.camera_calib.get(cam, None)
            extr = self.camera_extrinsics.get(cam, None)
            if calib is None or extr is None:
                raise KeyError(f'Missing camera metadata for "{cam}"')

            cams[cam] = {
                'data_path': rel_path,
                'camera_intrinsics': calib['K'].astype(np.float32),
                'sensor2lidar_rotation': extr['sensor2lidar_rotation'].astype(np.float32),
                'sensor2lidar_translation': extr['sensor2lidar_translation'].astype(np.float32),
                'sensor2ego_matrix': extr['sensor2ego_matrix'].astype(np.float32),
                'width': int(calib['width']),
                'height': int(calib['height']),
            }
        return cams

    def include_data(self, mode):
        self.logger.info('Loading Custom dataset.')
        custom_infos = []

        for info_path in self.dataset_cfg.INFO_PATH[mode]:
            info_path = self.root_path / info_path
            if not info_path.exists():
                continue
            with open(info_path, 'rb') as f:
                infos = pickle.load(f)
                custom_infos.extend(infos)

        self.custom_infos.extend(custom_infos)
        self.logger.info('Total samples for CUSTOM dataset: %d' % (len(custom_infos)))

    def get_label(self, idx):
        label_file = self.root_path / 'labels' / ('%s.txt' % idx)
        assert label_file.exists()
        with open(label_file, 'r') as f:
            lines = f.readlines()

        # [N, 8]: (x y z dx dy dz heading_angle category_id)
        gt_boxes = []
        gt_names = []
        for line in lines:
            line_list = line.strip().split(' ')
            gt_boxes.append(line_list[:-1])
            gt_names.append(line_list[-1])

        return np.array(gt_boxes, dtype=np.float32), np.array(gt_names)

    def get_lidar(self, idx):
        lidar_file = self.root_path / 'points' / ('%s.npy' % idx)
        assert lidar_file.exists()
        point_features = np.load(lidar_file)
        return point_features

    def set_split(self, split):
        super().__init__(
            dataset_cfg=self.dataset_cfg, class_names=self.class_names, training=self.training,
            root_path=self.root_path, logger=self.logger
        )
        self.split = split

        split_dir = self.root_path / 'ImageSets' / (self.split + '.txt')
        self.sample_id_list = [x.strip() for x in open(split_dir).readlines()] if split_dir.exists() else None

    def __len__(self):
        if self._merge_all_iters_to_one_epoch:
            return len(self.sample_id_list) * self.total_epochs

        return len(self.custom_infos)

    def crop_image(self, input_dict):
        if self.camera_image_config is None:
            input_dict['img_process_infos'] = [[1.0, (0, 0, img.size[0], img.size[1]), False, 0] for img in input_dict['camera_imgs']]
            return input_dict

        imgs = input_dict['camera_imgs']
        img_process_infos = []
        crop_images = []
        for img in imgs:
            w, h = img.size
            f_h, f_w = self.camera_image_config.FINAL_DIM
            if self.training:
                resize_lim = self.camera_image_config.RESIZE_LIM_TRAIN
                resize = float(np.random.uniform(*resize_lim))
                resize_dims = (int(w * resize), int(h * resize))
                new_w, new_h = resize_dims
                crop_h = max(0, new_h - f_h)
                crop_w = int(np.random.uniform(0, max(0, new_w - f_w)))
                crop = (crop_w, crop_h, crop_w + f_w, crop_h + f_h)
            else:
                resize_lim = self.camera_image_config.RESIZE_LIM_TEST
                resize = float(np.mean(resize_lim))
                resize_dims = (int(w * resize), int(h * resize))
                new_w, new_h = resize_dims
                crop_h = max(0, new_h - f_h)
                crop_w = int(max(0, new_w - f_w) / 2)
                crop = (crop_w, crop_h, crop_w + f_w, crop_h + f_h)

            img = img.resize(resize_dims)
            img = img.crop(crop)
            crop_images.append(img)
            img_process_infos.append([resize, crop, False, 0])

        input_dict['img_process_infos'] = img_process_infos
        input_dict['camera_imgs'] = crop_images
        return input_dict

    def load_camera_info(self, input_dict, info):
        input_dict["image_paths"] = []
        input_dict["lidar2camera"] = []
        input_dict["lidar2image"] = []
        input_dict["camera2ego"] = []
        input_dict["camera_intrinsics"] = []
        input_dict["camera2lidar"] = []

        cams = info.get('cams', {})
        for cam_name in self.camera_order:
            camera_info = cams.get(cam_name, None)
            if camera_info is None:
                continue

            input_dict["image_paths"].append(camera_info["data_path"])

            sensor2lidar_rotation = np.asarray(camera_info["sensor2lidar_rotation"], dtype=np.float32)
            sensor2lidar_translation = np.asarray(camera_info["sensor2lidar_translation"], dtype=np.float32)

            # lidar to camera transform (following nuScenes conversion format used in UniTR codebase)
            lidar2camera_r = np.linalg.inv(sensor2lidar_rotation)
            lidar2camera_t = sensor2lidar_translation @ lidar2camera_r.T
            lidar2camera_rt = np.eye(4, dtype=np.float32)
            lidar2camera_rt[:3, :3] = lidar2camera_r.T
            lidar2camera_rt[3, :3] = -lidar2camera_t
            input_dict["lidar2camera"].append(lidar2camera_rt.T)

            camera_intrinsics = np.eye(4, dtype=np.float32)
            camera_intrinsics[:3, :3] = np.asarray(camera_info["camera_intrinsics"], dtype=np.float32)
            input_dict["camera_intrinsics"].append(camera_intrinsics)

            lidar2image = camera_intrinsics @ lidar2camera_rt.T
            input_dict["lidar2image"].append(lidar2image)

            sensor2ego_matrix = np.asarray(camera_info.get("sensor2ego_matrix", np.eye(4, dtype=np.float32)), dtype=np.float32)
            input_dict["camera2ego"].append(sensor2ego_matrix)

            camera2lidar = np.eye(4, dtype=np.float32)
            camera2lidar[:3, :3] = sensor2lidar_rotation
            camera2lidar[:3, 3] = sensor2lidar_translation
            input_dict["camera2lidar"].append(camera2lidar)

        images = []
        for name in input_dict["image_paths"]:
            path = self.root_path / name
            if not path.exists():
                raise FileNotFoundError(f'Camera image not found: {path}')
            rgb = np.array(Image.open(str(path)))
            # Keep BGR convention, same as nuScenes loader in this repository.
            images.append(Image.fromarray(rgb[:, :, ::-1]))

        if len(images) == 0:
            raise RuntimeError(f'No camera images loaded for frame {input_dict.get("frame_id", "unknown")}')

        input_dict["camera_imgs"] = images
        input_dict["ori_shape"] = images[0].size
        input_dict = self.crop_image(input_dict)
        return input_dict

    def __getitem__(self, index):
        if self._merge_all_iters_to_one_epoch:
            index = index % len(self.custom_infos)

        info = copy.deepcopy(self.custom_infos[index])
        sample_idx = info['point_cloud']['lidar_idx']
        points = self.get_lidar(sample_idx)
        input_dict = {
            'frame_id': sample_idx,
            'points': points
        }

        if 'annos' in info:
            annos = info['annos']
            annos = common_utils.drop_info_with_name(annos, name='DontCare')
            gt_names = annos['name']
            gt_boxes_lidar = annos['gt_boxes_lidar']
            input_dict.update({
                'gt_names': gt_names,
                'gt_boxes': gt_boxes_lidar
            })

        if self.use_map:
            ego_pose, ref_from_car = self._resolve_map_pose(sample_idx)
            input_dict.update({
                'ref_from_car': ref_from_car,
                'car_from_global': np.linalg.inv(ego_pose).astype(np.float32),
                'location': self.map_location_name,
            })

        if self.use_camera and 'cams' in info:
            input_dict = self.load_camera_info(input_dict, info)

        data_dict = self.prepare_data(data_dict=input_dict)

        return data_dict

    def evaluation(self, det_annos, class_names, **kwargs):
        if 'annos' not in self.custom_infos[0].keys():
            return 'No ground-truth boxes for evaluation', {}

        def kitti_eval(eval_det_annos, eval_gt_annos, map_name_to_kitti):
            from ..kitti.kitti_object_eval_python import eval as kitti_eval
            from ..kitti import kitti_utils

            kitti_utils.transform_annotations_to_kitti_format(eval_det_annos, map_name_to_kitti=map_name_to_kitti)
            kitti_utils.transform_annotations_to_kitti_format(
                eval_gt_annos, map_name_to_kitti=map_name_to_kitti,
                info_with_fakelidar=self.dataset_cfg.get('INFO_WITH_FAKELIDAR', False)
            )
            kitti_class_names = [map_name_to_kitti[x] for x in class_names]
            ap_result_str, ap_dict = kitti_eval.get_official_eval_result(
                gt_annos=eval_gt_annos, dt_annos=eval_det_annos, current_classes=kitti_class_names
            )
            return ap_result_str, ap_dict

        eval_det_annos = copy.deepcopy(det_annos)
        eval_gt_annos = [copy.deepcopy(info['annos']) for info in self.custom_infos]

        if kwargs['eval_metric'] == 'kitti':
            ap_result_str, ap_dict = kitti_eval(eval_det_annos, eval_gt_annos, self.map_class_to_kitti)
        else:
            raise NotImplementedError

        return ap_result_str, ap_dict

    def evaluation_map_segmentation(self, results):
        import torch

        thresholds = torch.tensor([0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65])

        num_classes = len(self.map_classes)
        num_thresholds = len(thresholds)

        tp = torch.zeros(num_classes, num_thresholds)
        fp = torch.zeros(num_classes, num_thresholds)
        fn = torch.zeros(num_classes, num_thresholds)

        for result in results:
            pred = result["masks_bev"]
            label = result["gt_masks_bev"]
            pred = pred.detach().reshape(num_classes, -1)
            label = label.detach().bool().reshape(num_classes, -1)

            pred = pred[:, :, None].cpu() >= thresholds
            label = label[:, :, None].cpu()

            tp += (pred & label).sum(dim=1)
            fp += (pred & ~label).sum(dim=1)
            fn += (~pred & label).sum(dim=1)

        ious = tp / (tp + fp + fn + 1e-7)

        metrics = {}
        for index, name in enumerate(self.map_classes):
            metrics[f"map/{name}/iou@max"] = ious[index].max().item()
            for threshold, iou in zip(thresholds, ious[index]):
                metrics[f"map/{name}/iou@{threshold.item():.2f}"] = iou.item()
        metrics["map/mean/iou@max"] = ious.max(dim=1).values.mean().item()
        return metrics

    def get_infos(self, class_names, num_workers=4, has_label=True, sample_id_list=None, num_features=4):
        import concurrent.futures as futures

        def process_single_scene(sample_idx):
            print('%s sample_idx: %s' % (self.split, sample_idx))
            info = {}
            pc_info = {'num_features': num_features, 'lidar_idx': sample_idx}
            info['point_cloud'] = pc_info

            if self.use_camera:
                cams = self._build_cams_info(sample_idx)
                if cams is None:
                    return None
                info['cams'] = cams

            if has_label:
                annotations = {}
                gt_boxes_lidar, name = self.get_label(sample_idx)
                annotations['name'] = name
                annotations['gt_boxes_lidar'] = gt_boxes_lidar[:, :7]
                info['annos'] = annotations

            return info

        sample_id_list = sample_id_list if sample_id_list is not None else self.sample_id_list

        with futures.ThreadPoolExecutor(num_workers) as executor:
            infos = list(executor.map(process_single_scene, sample_id_list))
        filtered_infos = [x for x in infos if x is not None]
        dropped = len(infos) - len(filtered_infos)
        if dropped > 0:
            self.logger.warning(f'Dropped {dropped} frames while building infos due to missing camera sync.')
        return filtered_infos

    def create_groundtruth_database(self, info_path=None, used_classes=None, split='train'):
        import torch

        database_save_path = Path(self.root_path) / ('gt_database' if split == 'train' else ('gt_database_%s' % split))
        db_info_save_path = Path(self.root_path) / ('custom_dbinfos_%s.pkl' % split)

        database_save_path.mkdir(parents=True, exist_ok=True)
        all_db_infos = {}

        with open(info_path, 'rb') as f:
            infos = pickle.load(f)

        for k in range(len(infos)):
            print('gt_database sample: %d/%d' % (k + 1, len(infos)))
            info = infos[k]
            sample_idx = info['point_cloud']['lidar_idx']
            points = self.get_lidar(sample_idx)
            annos = info['annos']
            names = annos['name']
            gt_boxes = annos['gt_boxes_lidar']

            num_obj = gt_boxes.shape[0]
            point_indices = roiaware_pool3d_utils.points_in_boxes_cpu(
                torch.from_numpy(points[:, 0:3]), torch.from_numpy(gt_boxes)
            ).numpy()  # (nboxes, npoints)

            for i in range(num_obj):
                filename = '%s_%s_%d.bin' % (sample_idx, names[i], i)
                filepath = database_save_path / filename
                gt_points = points[point_indices[i] > 0]

                gt_points[:, :3] -= gt_boxes[i, :3]
                with open(filepath, 'w') as f:
                    gt_points.tofile(f)

                if (used_classes is None) or names[i] in used_classes:
                    db_path = str(filepath.relative_to(self.root_path))  # gt_database/xxxxx.bin
                    db_info = {'name': names[i], 'path': db_path, 'gt_idx': i,
                               'box3d_lidar': gt_boxes[i], 'num_points_in_gt': gt_points.shape[0]}
                    if names[i] in all_db_infos:
                        all_db_infos[names[i]].append(db_info)
                    else:
                        all_db_infos[names[i]] = [db_info]

        # Output the num of all classes in database
        for k, v in all_db_infos.items():
            print('Database %s: %d' % (k, len(v)))

        with open(db_info_save_path, 'wb') as f:
            pickle.dump(all_db_infos, f)

    @staticmethod
    def create_label_file_with_name_and_box(class_names, gt_names, gt_boxes, save_label_path):
        with open(save_label_path, 'w') as f:
            for idx in range(gt_boxes.shape[0]):
                boxes = gt_boxes[idx]
                name = gt_names[idx]
                if name not in class_names:
                    continue
                line = "{x} {y} {z} {l} {w} {h} {angle} {name}\n".format(
                    x=boxes[0], y=boxes[1], z=(boxes[2]), l=boxes[3],
                    w=boxes[4], h=boxes[5], angle=boxes[6], name=name
                )
                f.write(line)


def create_custom_infos(dataset_cfg, class_names, data_path, save_path, workers=4):
    dataset = CustomDataset(
        dataset_cfg=dataset_cfg, class_names=class_names, root_path=data_path,
        training=False, logger=common_utils.create_logger()
    )
    train_split, val_split = 'train', 'val'
    num_features = len(dataset_cfg.POINT_FEATURE_ENCODING.src_feature_list)

    train_filename = save_path / ('custom_infos_%s.pkl' % train_split)
    val_filename = save_path / ('custom_infos_%s.pkl' % val_split)

    print('------------------------Start to generate data infos------------------------')

    dataset.set_split(train_split)
    custom_infos_train = dataset.get_infos(
        class_names, num_workers=workers, has_label=True, num_features=num_features
    )
    with open(train_filename, 'wb') as f:
        pickle.dump(custom_infos_train, f)
    print('Custom info train file is saved to %s' % train_filename)

    dataset.set_split(val_split)
    custom_infos_val = dataset.get_infos(
        class_names, num_workers=workers, has_label=True, num_features=num_features
    )
    with open(val_filename, 'wb') as f:
        pickle.dump(custom_infos_val, f)
    print('Custom info train file is saved to %s' % val_filename)

    print('------------------------Start create groundtruth database for data augmentation------------------------')
    dataset.set_split(train_split)
    dataset.create_groundtruth_database(train_filename, split=train_split)
    print('------------------------Data preparation done------------------------')


if __name__ == '__main__':
    import sys

    if sys.argv.__len__() > 1 and sys.argv[1] == 'create_custom_infos':
        import yaml
        from easydict import EasyDict

        dataset_cfg = EasyDict(yaml.safe_load(open(sys.argv[2])))
        root_dir = (Path(__file__).resolve().parent / '../../../').resolve()
        class_names = dataset_cfg.get('CLASS_NAMES', ['Vehicle', 'Pedestrian', 'Cyclist'])
        create_custom_infos(
            dataset_cfg=dataset_cfg,
            class_names=class_names,
            data_path=root_dir / 'data' / 'custom',
            save_path=root_dir / 'data' / 'custom',
        )
