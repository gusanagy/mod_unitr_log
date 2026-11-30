import torch.nn as nn


class Conv2DCollapse(nn.Module):
    """Fallback collapse from (B, C, Z, H, W) to (B, C, H, W)."""

    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        spatial_features = batch_dict['spatial_features']
        if spatial_features.dim() == 5:
            spatial_features = spatial_features.mean(dim=2)
        batch_dict['spatial_features'] = spatial_features
        return batch_dict

