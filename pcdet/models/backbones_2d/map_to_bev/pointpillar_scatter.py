import torch
import torch.nn as nn


class PointPillarScatter(nn.Module):
    def __init__(self, model_cfg, grid_size=None, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES
        if grid_size is None:
            input_shape = self.model_cfg.get('INPUT_SHAPE', None)
            if input_shape is None:
                raise ValueError('PointPillarScatter requires grid_size or INPUT_SHAPE in config')
            grid_size = input_shape

        self.nx, self.ny, self.nz = int(grid_size[0]), int(grid_size[1]), int(grid_size[2])

    def forward(self, batch_dict, **kwargs):
        pillar_features = batch_dict['voxel_features']
        coords = batch_dict['voxel_coords']
        batch_size = int(coords[:, 0].max().item()) + 1

        batch_spatial_features = []
        for batch_idx in range(batch_size):
            spatial_feature = pillar_features.new_zeros(self.num_bev_features, self.nz * self.nx * self.ny)

            batch_mask = coords[:, 0] == batch_idx
            this_coords = coords[batch_mask, :]
            # voxel_coords are [batch_idx, z, y, x] in this codebase
            indices = this_coords[:, 1] + this_coords[:, 2] * self.nx + this_coords[:, 3]
            indices = indices.long()
            pillars = pillar_features[batch_mask, :].t()
            spatial_feature[:, indices] = pillars
            batch_spatial_features.append(spatial_feature)

        batch_spatial_features = torch.stack(batch_spatial_features, 0)
        batch_spatial_features = batch_spatial_features.view(batch_size, self.num_bev_features * self.nz, self.ny, self.nx)
        batch_dict['spatial_features'] = batch_spatial_features
        return batch_dict


class PointPillarScatter3d(PointPillarScatter):
    """Compat layer used by configs that expect PointPillarScatter3d."""
