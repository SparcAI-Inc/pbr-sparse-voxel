import importlib

__attributes = {
    'PBRSparseVoxelDataset': 'pbr_sparse_voxel',
    'SyntheticPBRSparseVoxelDataset': 'pbr_sparse_voxel',
    'PBROVoxelDataset': 'pbr_ovoxel',
    'MultiViewImageConditionedPBROVoxelDataset': 'pbr_ovoxel_multiview',
}

__all__ = list(__attributes.keys())


def __getattr__(name):
    if name not in globals():
        if name in __attributes:
            module = importlib.import_module(f".{__attributes[name]}", __name__)
            globals()[name] = getattr(module, name)
        else:
            raise AttributeError(f"module {__name__} has no attribute {name}")
    return globals()[name]