"""block 采样常量 (原 G-PAINTER 仓库无此文件, 由 mesh2voxel 的 shim 提供; 此处固化为真实模块)。

pbr_renderer 的 textured-mesh 渲染仅依赖这些常量, 不含 block 编码实现。
"""
BLOCK_GRID = 64
BLOCK_INNER = 15
BLOCK_DIM = BLOCK_INNER + 1
SAMPLE_RES = BLOCK_GRID * BLOCK_INNER
PBR_CHANNELS = 6