import importlib

__attributes = {
    'BasicTrainer': 'basic',
    'SparsePBRVoxelVAETrainer': 'flow_matching.pbr_sparse_voxel_pbr_vae',
    'SparsePBRVoxelPatchVAETrainer': 'flow_matching.pbr_sparse_voxel_pbr_vae',
    'SparsePBRVoxelFlowTrainer': 'flow_matching.pbr_sparse_voxel_matching',
    'SparsePBRVoxelFlowCFGTrainer': 'flow_matching.pbr_sparse_voxel_matching',
    'ImageConditionedSparsePBRVoxelFlowCFGTrainer': 'flow_matching.pbr_sparse_voxel_matching',
    'DINOAttnResImageConditionedSparsePBRVoxelFlowCFGTrainer': 'flow_matching.pbr_sparse_voxel_matching',
    'MultiViewImageConditionedSparsePBRVoxelFlowCFGTrainer': 'flow_matching.pbr_sparse_voxel_matching',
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