try:
    from .voxel_set_abstraction import VoxelSetAbstraction
except Exception:
    VoxelSetAbstraction = None

__all__ = {}
if VoxelSetAbstraction is not None:
    __all__['VoxelSetAbstraction'] = VoxelSetAbstraction
