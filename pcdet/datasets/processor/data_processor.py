from functools import partial
from pathlib import Path

import numpy as np
from skimage import transform
import torch
import torchvision
import yaml
from ...utils import box_utils, common_utils
from PIL import Image

tv = None
try:
    import cumm.tensorview as tv
except:
    pass


class VoxelGeneratorWrapper():
    def __init__(self, vsize_xyz, coors_range_xyz, num_point_features, max_num_points_per_voxel, max_num_voxels):
        try:
            from spconv.utils import VoxelGeneratorV2 as VoxelGenerator
            self.spconv_ver = 1
        except:
            try:
                from spconv.utils import VoxelGenerator
                self.spconv_ver = 1
            except:
                from spconv.utils import Point2VoxelCPU3d as VoxelGenerator
                self.spconv_ver = 2

        if self.spconv_ver == 1:
            self._voxel_generator = VoxelGenerator(
                voxel_size=vsize_xyz,
                point_cloud_range=coors_range_xyz,
                max_num_points=max_num_points_per_voxel,
                max_voxels=max_num_voxels
            )
        else:
            self._voxel_generator = VoxelGenerator(
                vsize_xyz=vsize_xyz,
                coors_range_xyz=coors_range_xyz,
                num_point_features=num_point_features,
                max_num_points_per_voxel=max_num_points_per_voxel,
                max_num_voxels=max_num_voxels
            )

    def generate(self, points):
        if self.spconv_ver == 1:
            voxel_output = self._voxel_generator.generate(points)
            if isinstance(voxel_output, dict):
                voxels, coordinates, num_points = \
                    voxel_output['voxels'], voxel_output['coordinates'], voxel_output['num_points_per_voxel']
            else:
                voxels, coordinates, num_points = voxel_output
        else:
            assert tv is not None, f"Unexpected error, library: 'cumm' wasn't imported properly."
            voxel_output = self._voxel_generator.point_to_voxel(tv.from_numpy(points))
            tv_voxels, tv_coordinates, tv_num_points = voxel_output
            # make copy with numpy(), since numpy_view() will disappear as soon as the generator is deleted
            voxels = tv_voxels.numpy()
            coordinates = tv_coordinates.numpy()
            num_points = tv_num_points.numpy()
        return voxels, coordinates, num_points


class DataProcessor(object):
    def __init__(self, processor_configs, point_cloud_range, training, num_point_features):
        self.point_cloud_range = point_cloud_range
        self.training = training
        self.num_point_features = num_point_features
        self.mode = 'train' if training else 'test'
        self.grid_size = self.voxel_size = None
        self.data_processor_queue = []

        self.voxel_generator = None

        for cur_cfg in processor_configs:
            cur_processor = getattr(self, cur_cfg.NAME)(config=cur_cfg)
            self.data_processor_queue.append(cur_processor)

    def _compute_grid_size(self, voxel_size):
        voxel_size = np.asarray(voxel_size, dtype=np.float64)
        grid_size = (
            np.asarray(self.point_cloud_range[3:6], dtype=np.float64) -
            np.asarray(self.point_cloud_range[0:3], dtype=np.float64)
        ) / voxel_size
        rounded = np.round(grid_size)
        if not np.allclose(grid_size, rounded, atol=1e-6):
            raise ValueError(
                'Non-integer voxel grid detected. '
                f'POINT_CLOUD_RANGE={np.asarray(self.point_cloud_range).tolist()} '
                f'VOXEL_SIZE={voxel_size.tolist()} '
                f'GRID_SIZE={grid_size.tolist()}'
            )
        return rounded.astype(np.int64)

    def mask_points_and_boxes_outside_range(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.mask_points_and_boxes_outside_range, config=config)

        if data_dict.get('points', None) is not None:
            mask = common_utils.mask_points_by_range(data_dict['points'], self.point_cloud_range)
            data_dict['points'] = data_dict['points'][mask]

        if data_dict.get('gt_boxes', None) is not None and config.REMOVE_OUTSIDE_BOXES and self.training:
            mask = box_utils.mask_boxes_outside_range_numpy(
                data_dict['gt_boxes'], self.point_cloud_range, min_num_corners=config.get('min_num_corners', 1), 
                use_center_to_filter=config.get('USE_CENTER_TO_FILTER', True)
            )
            data_dict['gt_boxes'] = data_dict['gt_boxes'][mask]
        return data_dict

    def shuffle_points(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.shuffle_points, config=config)

        if config.SHUFFLE_ENABLED[self.mode]:
            points = data_dict['points']
            shuffle_idx = np.random.permutation(points.shape[0])
            points = points[shuffle_idx]
            data_dict['points'] = points

        return data_dict

    def transform_points_to_voxels_placeholder(self, data_dict=None, config=None):
        # just calculate grid size
        if data_dict is None:
            self.grid_size = self._compute_grid_size(config.VOXEL_SIZE)
            self.voxel_size = config.VOXEL_SIZE
            return partial(self.transform_points_to_voxels_placeholder, config=config)
        
        return data_dict

    def double_flip(self, points):
        # y flip
        points_yflip = points.copy()
        points_yflip[:, 1] = -points_yflip[:, 1]

        # x flip
        points_xflip = points.copy()
        points_xflip[:, 0] = -points_xflip[:, 0]

        # x y flip
        points_xyflip = points.copy()
        points_xyflip[:, 0] = -points_xyflip[:, 0]
        points_xyflip[:, 1] = -points_xyflip[:, 1]

        return points_yflip, points_xflip, points_xyflip

    def transform_points_to_voxels(self, data_dict=None, config=None):
        if data_dict is None:
            self.grid_size = self._compute_grid_size(config.VOXEL_SIZE)
            self.voxel_size = config.VOXEL_SIZE
            # just bind the config, we will create the VoxelGeneratorWrapper later,
            # to avoid pickling issues in multiprocess spawn
            return partial(self.transform_points_to_voxels, config=config)

        if self.voxel_generator is None:
            self.voxel_generator = VoxelGeneratorWrapper(
                vsize_xyz=config.VOXEL_SIZE,
                coors_range_xyz=self.point_cloud_range,
                num_point_features=self.num_point_features,
                max_num_points_per_voxel=config.MAX_POINTS_PER_VOXEL,
                max_num_voxels=config.MAX_NUMBER_OF_VOXELS[self.mode],
            )

        points = data_dict['points']
        voxel_output = self.voxel_generator.generate(points)
        voxels, coordinates, num_points = voxel_output

        if not data_dict['use_lead_xyz']:
            voxels = voxels[..., 3:]  # remove xyz in voxels(N, 3)

        if config.get('DOUBLE_FLIP', False):
            voxels_list, voxel_coords_list, voxel_num_points_list = [voxels], [coordinates], [num_points]
            points_yflip, points_xflip, points_xyflip = self.double_flip(points)
            points_list = [points_yflip, points_xflip, points_xyflip]
            keys = ['yflip', 'xflip', 'xyflip']
            for i, key in enumerate(keys):
                voxel_output = self.voxel_generator.generate(points_list[i])
                voxels, coordinates, num_points = voxel_output

                if not data_dict['use_lead_xyz']:
                    voxels = voxels[..., 3:]
                voxels_list.append(voxels)
                voxel_coords_list.append(coordinates)
                voxel_num_points_list.append(num_points)

            data_dict['voxels'] = voxels_list
            data_dict['voxel_coords'] = voxel_coords_list
            data_dict['voxel_num_points'] = voxel_num_points_list
        else:
            data_dict['voxels'] = voxels
            data_dict['voxel_coords'] = coordinates
            data_dict['voxel_num_points'] = num_points
        return data_dict

    def sample_points(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.sample_points, config=config)

        num_points = config.NUM_POINTS[self.mode]
        if num_points == -1:
            return data_dict

        points = data_dict['points']
        if num_points < len(points):
            pts_depth = np.linalg.norm(points[:, 0:3], axis=1)
            pts_near_flag = pts_depth < 40.0
            far_idxs_choice = np.where(pts_near_flag == 0)[0]
            near_idxs = np.where(pts_near_flag == 1)[0]
            choice = []
            if num_points > len(far_idxs_choice):
                near_idxs_choice = np.random.choice(near_idxs, num_points - len(far_idxs_choice), replace=False)
                choice = np.concatenate((near_idxs_choice, far_idxs_choice), axis=0) \
                    if len(far_idxs_choice) > 0 else near_idxs_choice
            else: 
                choice = np.arange(0, len(points), dtype=np.int32)
                choice = np.random.choice(choice, num_points, replace=False)
            np.random.shuffle(choice)
        else:
            choice = np.arange(0, len(points), dtype=np.int32)
            if num_points > len(points):
                extra_choice = np.random.choice(choice, num_points - len(points), replace=False)
                choice = np.concatenate((choice, extra_choice), axis=0)
            np.random.shuffle(choice)
        data_dict['points'] = points[choice]
        return data_dict

    def calculate_grid_size(self, data_dict=None, config=None):
        if data_dict is None:
            self.grid_size = self._compute_grid_size(config.VOXEL_SIZE)
            self.voxel_size = config.VOXEL_SIZE
            return partial(self.calculate_grid_size, config=config)
        return data_dict

    def downsample_depth_map(self, data_dict=None, config=None):
        if data_dict is None:
            self.depth_downsample_factor = config.DOWNSAMPLE_FACTOR
            return partial(self.downsample_depth_map, config=config)

        data_dict['depth_maps'] = transform.downscale_local_mean(
            image=data_dict['depth_maps'],
            factors=(self.depth_downsample_factor, self.depth_downsample_factor)
        )
        return data_dict
    
    def image_normalize(self, data_dict=None, config=None):
        if data_dict is None:
            return partial(self.image_normalize, config=config)
        mean = config.mean
        std = config.std
        compose = torchvision.transforms.Compose(
            [
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(mean=mean, std=std),
            ]
        )
        if config.get('bgr2rgb', False):
            data_dict["camera_imgs"] = [Image.fromarray(np.array(img)[:,:,::-1]) for img in data_dict["camera_imgs"]]
        data_dict["camera_imgs"] = [compose(img) for img in data_dict["camera_imgs"]]
        return data_dict
    
    def image_calibrate(self,data_dict=None, config=None):
        if data_dict is None:
            return partial(self.image_calibrate, config=config)
        img_process_infos = data_dict['img_process_infos']
        transforms = []
        for img_process_info in img_process_infos:
            resize, crop, flip, rotate = img_process_info

            rotation = torch.eye(2)
            translation = torch.zeros(2)
            # post-homography transformation
            rotation *= resize
            translation -= torch.Tensor(crop[:2])
            if flip:
                A = torch.Tensor([[-1, 0], [0, 1]])
                b = torch.Tensor([crop[2] - crop[0], 0])
                rotation = A.matmul(rotation)
                translation = A.matmul(translation) + b
            theta = rotate / 180 * np.pi
            A = torch.Tensor(
                [
                    [np.cos(theta), np.sin(theta)],
                    [-np.sin(theta), np.cos(theta)],
                ]
            )
            b = torch.Tensor([crop[2] - crop[0], crop[3] - crop[1]]) / 2
            b = A.matmul(-b) + b
            rotation = A.matmul(rotation)
            translation = A.matmul(translation) + b
            transform = torch.eye(4)
            transform[:2, :2] = rotation
            transform[:2, 3] = translation
            transforms.append(transform.numpy())
        data_dict["img_aug_matrix"] = transforms
        data_dict.pop("img_process_infos", None)
        return data_dict

    def load_bev_segmentation(self, data_dict=None, config=None):
        if data_dict is None:
            from nuscenes.map_expansion.map_api import NuScenesMap
            xbound = config.xbound
            ybound = config.ybound
            patch_h = ybound[1] - ybound[0]
            patch_w = xbound[1] - xbound[0]
            canvas_h = int(patch_h / ybound[2])
            canvas_w = int(patch_w / xbound[2])
            config.patch_size = (patch_h, patch_w)
            config.canvas_size = (canvas_h, canvas_w)
            self.maps = {}
            for location in config.location:
                self.maps[location] = NuScenesMap(config.dataset_root, location)
            return partial(self.load_bev_segmentation, config=config)

        lidar_aug_matrix = data_dict["lidar_aug_matrix"].copy()
        # reverse flip 
        if 'flip_x' in data_dict and data_dict['flip_x']:
            lidar_aug_matrix[:3,:] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]) @ lidar_aug_matrix[:3,:]
        if 'flip_y' in data_dict and data_dict['flip_y']:
            lidar_aug_matrix[:3,:] = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]) @ lidar_aug_matrix[:3,:]
        lidar2point = lidar_aug_matrix
        point2lidar = np.linalg.inv(lidar2point)
        lidar2ego = np.linalg.inv(data_dict["ref_from_car"])
        ego2global = np.linalg.inv(data_dict["car_from_global"])
        lidar2global = ego2global @ lidar2ego @ point2lidar

        map_pose = lidar2global[:2, 3]
        patch_box = (map_pose[0], map_pose[1], config.patch_size[0], config.patch_size[1])

        rotation = lidar2global[:3, :3]
        v = np.dot(rotation, np.array([1, 0, 0]))
        yaw = np.arctan2(v[1], v[0])
        patch_angle = yaw / np.pi * 180

        mappings = {}

        for name in config.classes:
            if name == "drivable_area*":
                mappings[name] = ["road_segment", "lane"]
            elif name == "divider":
                mappings[name] = ["road_divider", "lane_divider"]
            else:
                mappings[name] = [name]

        layer_names = []
        for name in mappings:
            layer_names.extend(mappings[name])
        layer_names = list(set(layer_names))

        location = data_dict["location"]
        masks = self.maps[location].get_map_mask(
            patch_box=patch_box,
            patch_angle=patch_angle,
            layer_names=layer_names,
            canvas_size=(config.canvas_size[0],config.canvas_size[1]),
        )
        masks = masks.astype(np.bool)

        num_classes = len(config.classes)
        labels = np.zeros((num_classes, *config.canvas_size), dtype=np.long)
        for k, name in enumerate(config.classes):
            for layer_name in mappings[name]:
                index = layer_names.index(layer_name)
                labels[k, masks[index]] = 1
        
        if 'flip_y' in data_dict and data_dict['flip_y']:
            labels = labels[:, :, ::-1].copy()
        if 'flip_x' in data_dict and data_dict['flip_x']:
            labels = labels[:, ::-1, :].copy()

        data_dict["gt_masks_bev"] = labels
        data_dict.pop('location')

        return data_dict

    def load_bev_segmentation_raster(self, data_dict=None, config=None):
        if data_dict is None:
            map_dir = Path(config.map_dir)
            yaml_path = map_dir / config.get('map_yaml', 'static_map.yaml')
            if not yaml_path.exists():
                raise FileNotFoundError(f'Raster map yaml not found: {yaml_path}')

            with open(yaml_path, 'r') as f:
                map_meta = yaml.safe_load(f)

            image_path = (yaml_path.parent / map_meta['image']).resolve()
            if not image_path.exists():
                raise FileNotFoundError(f'Raster map image not found: {image_path}')

            map_image = np.array(Image.open(image_path), dtype=np.uint8)
            if map_image.ndim != 2:
                raise ValueError(f'Expected grayscale raster map, got shape={map_image.shape}')

            xbound = config.xbound
            ybound = config.ybound
            patch_h = ybound[1] - ybound[0]
            patch_w = xbound[1] - xbound[0]
            canvas_h = int(round(patch_h / ybound[2]))
            canvas_w = int(round(patch_w / xbound[2]))

            config.patch_size = (patch_h, patch_w)
            config.canvas_size = (canvas_h, canvas_w)
            config._map_image = map_image
            config._map_origin_xy = tuple(float(v) for v in map_meta.get('origin', [0.0, 0.0, 0.0])[:2])
            config._map_resolution = float(map_meta.get('resolution', 0.05))
            config._free_min = int(config.get('free_min', 250))
            config._occupied_max = int(config.get('occupied_max', 10))
            config._unknown_value = int(config.get('unknown_value', 205))
            return partial(self.load_bev_segmentation_raster, config=config)

        lidar_aug_matrix = data_dict["lidar_aug_matrix"].copy()
        if 'flip_x' in data_dict and data_dict['flip_x']:
            lidar_aug_matrix[:3, :] = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]]) @ lidar_aug_matrix[:3, :]
        if 'flip_y' in data_dict and data_dict['flip_y']:
            lidar_aug_matrix[:3, :] = np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]]) @ lidar_aug_matrix[:3, :]

        point2lidar = np.linalg.inv(lidar_aug_matrix)
        lidar2ego = np.linalg.inv(np.asarray(data_dict["ref_from_car"], dtype=np.float64))
        ego2global = np.linalg.inv(np.asarray(data_dict["car_from_global"], dtype=np.float64))
        lidar2global = ego2global @ lidar2ego @ point2lidar

        xbound = config.xbound
        ybound = config.ybound
        canvas_h, canvas_w = config.canvas_size

        xs = np.arange(xbound[0] + xbound[2] / 2.0, xbound[1], xbound[2], dtype=np.float64)
        ys = np.arange(ybound[1] - ybound[2] / 2.0, ybound[0], -ybound[2], dtype=np.float64)
        if xs.shape[0] != canvas_w:
            xs = np.linspace(xbound[0] + xbound[2] / 2.0, xbound[1] - xbound[2] / 2.0, canvas_w, dtype=np.float64)
        if ys.shape[0] != canvas_h:
            ys = np.linspace(ybound[1] - ybound[2] / 2.0, ybound[0] + ybound[2] / 2.0, canvas_h, dtype=np.float64)

        grid_x, grid_y = np.meshgrid(xs, ys)
        local_points = np.stack(
            [grid_x, grid_y, np.zeros_like(grid_x), np.ones_like(grid_x)],
            axis=-1
        ).reshape(-1, 4)
        global_points = (lidar2global @ local_points.T).T

        origin_x, origin_y = config._map_origin_xy
        resolution = config._map_resolution
        map_image = config._map_image
        map_h, map_w = map_image.shape[:2]

        px = np.rint((global_points[:, 0] - origin_x) / resolution).astype(np.int64)
        py = np.rint(map_h - 1.0 - (global_points[:, 1] - origin_y) / resolution).astype(np.int64)
        inside = (px >= 0) & (px < map_w) & (py >= 0) & (py < map_h)

        sampled = np.full((global_points.shape[0],), config._unknown_value, dtype=np.uint8)
        sampled[inside] = map_image[py[inside], px[inside]]
        sampled = sampled.reshape(canvas_h, canvas_w)

        free_mask = sampled >= config._free_min
        occupied_mask = sampled <= config._occupied_max
        unknown_mask = ~(free_mask | occupied_mask)

        labels = np.zeros((len(config.classes), canvas_h, canvas_w), dtype=np.int64)
        for idx, name in enumerate(config.classes):
            lname = str(name).lower()
            if lname in {'navegavel', 'drivable_area', 'free_space', 'free', 'livre'}:
                labels[idx] = free_mask.astype(np.int64)
            elif lname in {'ocupado', 'occupied', 'obstacle', 'obstrucao', 'blocked'}:
                labels[idx] = occupied_mask.astype(np.int64)
            elif lname in {'unknown', 'desconhecido', 'desconhecida'}:
                labels[idx] = unknown_mask.astype(np.int64)
            else:
                raise ValueError(
                    f'Unsupported raster map class "{name}". '
                    'Use one of: navegavel/drivable_area/free_space, ocupado/obstrucao/occupied, unknown.'
                )

        data_dict["gt_masks_bev"] = labels
        data_dict.pop('location', None)
        return data_dict
    
    def forward(self, data_dict):
        """
        Args:
            data_dict:
                points: (N, 3 + C_in)
                gt_boxes: optional, (N, 7 + C) [x, y, z, dx, dy, dz, heading, ...]
                gt_names: optional, (N), string
                ...

        Returns:
        """

        for cur_processor in self.data_processor_queue:
            data_dict = cur_processor(data_dict=data_dict)

        return data_dict
