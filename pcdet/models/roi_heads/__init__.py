from .roi_head_template import RoIHeadTemplate
try:
    from .partA2_head import PartA2FCHead
except Exception:
    PartA2FCHead = None
try:
    from .pointrcnn_head import PointRCNNHead
except Exception:
    PointRCNNHead = None
try:
    from .pvrcnn_head import PVRCNNHead
except Exception:
    PVRCNNHead = None
try:
    from .second_head import SECONDHead
except Exception:
    SECONDHead = None
try:
    from .voxelrcnn_head import VoxelRCNNHead
except Exception:
    VoxelRCNNHead = None
try:
    from .mppnet_head import MPPNetHead
except Exception:
    MPPNetHead = None
try:
    from .mppnet_memory_bank_e2e import MPPNetHeadE2E
except Exception:
    MPPNetHeadE2E = None

__all__ = {
    'RoIHeadTemplate': RoIHeadTemplate,
}

if PartA2FCHead is not None:
    __all__['PartA2FCHead'] = PartA2FCHead
if PVRCNNHead is not None:
    __all__['PVRCNNHead'] = PVRCNNHead
if SECONDHead is not None:
    __all__['SECONDHead'] = SECONDHead
if PointRCNNHead is not None:
    __all__['PointRCNNHead'] = PointRCNNHead
if VoxelRCNNHead is not None:
    __all__['VoxelRCNNHead'] = VoxelRCNNHead
if MPPNetHead is not None:
    __all__['MPPNetHead'] = MPPNetHead
if MPPNetHeadE2E is not None:
    __all__['MPPNetHeadE2E'] = MPPNetHeadE2E
