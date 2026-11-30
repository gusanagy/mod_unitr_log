from .spconv_backbone import VoxelBackBone8x, VoxelResBackBone8x
from .spconv_backbone_2d import PillarBackBone8x, PillarRes18BackBone8x
from .spconv_backbone_focal import VoxelBackBone8xFocal
from .spconv_backbone_voxelnext import VoxelResBackBone8xVoxelNeXt
from .spconv_backbone_voxelnext2d import VoxelResBackBone8xVoxelNeXt2D
from .spconv_unet import UNetV2
try:
    from .dsvt import DSVT
except Exception:
    DSVT = None

try:
    from .pointnet2_backbone import PointNet2Backbone, PointNet2MSG
except Exception:
    PointNet2Backbone = None
    PointNet2MSG = None

__all__ = {
    'VoxelBackBone8x': VoxelBackBone8x,
    'UNetV2': UNetV2,
    'VoxelResBackBone8x': VoxelResBackBone8x,
    'VoxelBackBone8xFocal': VoxelBackBone8xFocal,
    'VoxelResBackBone8xVoxelNeXt': VoxelResBackBone8xVoxelNeXt,
    'VoxelResBackBone8xVoxelNeXt2D': VoxelResBackBone8xVoxelNeXt2D,
    'PillarBackBone8x': PillarBackBone8x,
    'PillarRes18BackBone8x': PillarRes18BackBone8x,
}
if DSVT is not None:
    __all__['DSVT'] = DSVT

if PointNet2Backbone is not None:
    __all__['PointNet2Backbone'] = PointNet2Backbone
if PointNet2MSG is not None:
    __all__['PointNet2MSG'] = PointNet2MSG
