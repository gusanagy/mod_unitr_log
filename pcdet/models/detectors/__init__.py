from .detector3d_template import Detector3DTemplate
try:
    from .PartA2_net import PartA2Net
except Exception:
    PartA2Net = None
try:
    from .point_rcnn import PointRCNN
except Exception:
    PointRCNN = None
try:
    from .pointpillar import PointPillar
except Exception:
    PointPillar = None
try:
    from .pv_rcnn import PVRCNN
except Exception:
    PVRCNN = None
try:
    from .second_net import SECONDNet
except Exception:
    SECONDNet = None
try:
    from .second_net_iou import SECONDNetIoU
except Exception:
    SECONDNetIoU = None
try:
    from .caddn import CaDDN
except Exception:
    CaDDN = None
try:
    from .voxel_rcnn import VoxelRCNN
except Exception:
    VoxelRCNN = None
try:
    from .centerpoint import CenterPoint
except Exception:
    CenterPoint = None
try:
    from .pv_rcnn_plusplus import PVRCNNPlusPlus
except Exception:
    PVRCNNPlusPlus = None
try:
    from .mppnet import MPPNet
except Exception:
    MPPNet = None
try:
    from .mppnet_e2e import MPPNetE2E
except Exception:
    MPPNetE2E = None
try:
    from .pillarnet import PillarNet
except Exception:
    PillarNet = None
try:
    from .voxelnext import VoxelNeXt
except Exception:
    VoxelNeXt = None
try:
    from .transfusion import TransFusion
except Exception:
    TransFusion = None
try:
    from .bevfusion import BevFusion
except Exception:
    BevFusion = None
try:
    from .unitr import UniTR
except Exception:
    UniTR = None
try:
    from .unitr_map import UniTRMAP
except Exception:
    UniTRMAP = None
__all__ = {
    'Detector3DTemplate': Detector3DTemplate,
}

if SECONDNet is not None:
    __all__['SECONDNet'] = SECONDNet
if PartA2Net is not None:
    __all__['PartA2Net'] = PartA2Net
if PVRCNN is not None:
    __all__['PVRCNN'] = PVRCNN
if PointPillar is not None:
    __all__['PointPillar'] = PointPillar
if PointRCNN is not None:
    __all__['PointRCNN'] = PointRCNN
if SECONDNetIoU is not None:
    __all__['SECONDNetIoU'] = SECONDNetIoU
if CaDDN is not None:
    __all__['CaDDN'] = CaDDN
if VoxelRCNN is not None:
    __all__['VoxelRCNN'] = VoxelRCNN
if CenterPoint is not None:
    __all__['CenterPoint'] = CenterPoint
if PillarNet is not None:
    __all__['PillarNet'] = PillarNet
if PVRCNNPlusPlus is not None:
    __all__['PVRCNNPlusPlus'] = PVRCNNPlusPlus
if MPPNet is not None:
    __all__['MPPNet'] = MPPNet
if MPPNetE2E is not None:
    __all__['MPPNetE2E'] = MPPNetE2E
if VoxelNeXt is not None:
    __all__['VoxelNeXt'] = VoxelNeXt
if TransFusion is not None:
    __all__['TransFusion'] = TransFusion
if BevFusion is not None:
    __all__['BevFusion'] = BevFusion
if UniTR is not None:
    __all__['UniTR'] = UniTR
if UniTRMAP is not None:
    __all__['UniTRMAP'] = UniTRMAP


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
