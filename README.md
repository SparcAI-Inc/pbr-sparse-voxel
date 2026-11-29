# PBR — 稀疏 PBR 体素 VAE + 图像条件 UNet DiT

从 `sp_aw_vae`（训练包）与 `G-PAINTER`（数据制备链）整理出的干净独立项目，包含两条训练链路：

| config | 模型 | 任务 |
| --- | --- | --- |
| `configs/vae.json` | `SparsePBRSCVAEAttnDownModel`（639.0M attn / 638.2M spconv） | 6ch PBR 体素 SCVAE：ConvNeXt k3s1 块 + **k2 attn conv 下采样**，patch VAE 训练（L1 + KL） |
| `configs/u_dit.json` | `SparsePBRUNetAttnConvDiTModel`（192.5M） | 图像条件 flow matching：UNet（attn conv mean 下采样）+ 12 层 windowed DiT bottleneck，x0_l2 + CFG |

包内绝对导入已全部改为 `pbr`；数据制备脚本的 `gpainter.dataset_toolkits` 改为 `data_prep/toolkits`。
除下述两处打包修正外，算子/模型/训练器代码与源仓库逐字一致：
`train_accelerate.py --backend` 默认值改为读 `SPARSE_BACKEND` 环境变量（避免 CLI 默认值覆盖环境变量开关）；
`data_prep/toolkits/mesh2block.py` 将原仓库运行时 shim 常量固化为真实模块。

## 1. 目录结构

```
PBR/
├── configs/{vae,u_dit}.json      # 两条训练链路配置（默认指向自带 data/, 全量训练改 roots）
├── data/                         # 自带 100 组样例数据 (90 train / 10 test, 211MB, 见 §3)
├── train_accelerate.py           # 训练入口（单卡 / accelerate launch 多卡）
├── smoke_test.py                 # 打包完整性冒烟: 双 config 前反向 + 真实数据 + CFG 采样 + 制备链导入
├── requirements.txt
├── pbr/                          # 训练包（懒加载注册表, 只含两条链路闭包）
│   ├── models/                   # scvae 基类/k2attn down、unet dit 基类/attnconv mean、dense_flow
│   ├── modules/sparse/           # SparseTensor/Linear/Conv 分派、transformer、window_attn(SDPA)
│   │   └── conv/                 # conv_spconv / conv_attn + sp_attn_conv 融合核族 + sp_tap_conv
│   ├── datasets/                 # PBROVoxelDataset(voxel 直读) / MultiView 图像条件 / sparse voxel 基类
│   ├── trainers/                 # basic(AMP/EMA/grad clip) + flow_matching + patch VAE + mixins(CFG/img cond)
│   ├── pipelines/samplers/       # FlowSampler / FlowGuidanceIntervalSampler(区间 CFG)
│   ├── dataset_toolkits/         # 训练期 snapshot 渲染子集 (mesh2voxel 渲染版 + mesh_render)
│   └── utils/
└── data_prep/                    # 原始 Toys4K GLB → 训练数据（离线, 见 §3）
    ├── encode_toys4k_ovoxel_256.py / launch_toys4k_ovoxel_256.sh / validate_toys4k_ovoxel_256.py
    ├── launch_toys4k_render_cond_512.sh
    ├── build_toys4k_metadata.py
    └── toolkits/                 # mesh2voxel(encode/decode/render) / encode_mesh_voxel /
        │                         # encode_ovoxel_256_training_data / render_cond / pbr_renderer /
        │                         # mesh2block(常量) / utils / bos_utils
        └── blender_script/       # dump_pbr / dump_mesh / render_cond / install_pillow (Blender headless)
```

## 2. 环境要求

- Python 3.11 + CUDA 12.6，GPU 为 H200（sm90）。`pip install -r requirements.txt`
  （torch/torchvision 需 cu126 wheel：`--index-url https://download.pytorch.org/whl/cu126`）。
- **版本闭包硬约束**（任取最新版会解析失败或运行期不兼容）：
  `spconv-cu126==2.3.8` 只配 `cumm-cu126==0.7.11`；`numpy==1.26.4`（spconv/cumm 编译期假设，
  连带 `plyfile==1.1`）；`sympy==1.13.3` + `mpmath==1.3.0`（torch 2.7.0 要求，mpmath 自动选版会挑 alpha）；
  `networkx==3.4.2`（最新版要求 py≥3.12）。
- `triton==3.3.0` 随 torch 自带，融合核无需额外安装。**不需要 flash_attn / xformers**：
  windowed attention 走 PyTorch SDPA。
- 编译扩展（仅数据制备与 snapshot 渲染需要，训练主路不 import）：
  `o_voxel`、`nvdiffrast`（源码编译，需 nvcc 12.6；无 root 机器可用 NVIDIA deb 解包搭工具链，
  `TORCH_CUDA_ARCH_LIST="9.0" MAX_JOBS=8`）。
- **Blender 4.5 headless**（系统安装，非 pip）：PBR bake / mesh dump / 条件图渲染；
  路径经 `BLENDER_PATH` 环境变量或 `--blender_path` 传入。
- **DINOv2 vitl14_reg4**：u_dit 条件特征由 trainer 在线 `torch.hub` 提取（518 输入 → 1374 tokens × 1024）；
  hub 仓库与权重建议预缓存到本地。
- 集群产物落 cephfs home；编译缓存（triton/torchinductor）建议指到 home 下以跨 run 复用。

## 3. 数据制备：原始 Toys4K GLB → 训练数据

**自带样例数据**：`data/` 内放了从已处理好的 Toys4K 全量数据中挑出的 **100 组**
（`pbr_voxel_256/{sha}.npz` + `renders_cond/{sha}/` 8 视角透明 RGBA + `metadata.csv`，
90 train / 10 test，共 211MB），两个 config 的 `roots` 默认指向它，克隆即可跑通训练/冒烟。
`roots` 支持相对路径（相对**项目根**解析，与启动目录无关），默认 `"data"`；绝对路径亦可。
全量训练（1681 组）把 config 四处 `roots` 改回 `/mnt/cephfs/home/diedong/data/toys4k_ovoxel_256`，
或按下述链路从原始 GLB 重新制备。

数据 root 约定 `/mnt/cephfs/home/diedong/data/toys4k_ovoxel_256`（config `roots` 可改）。
原始输入为 Toys4K GLB + manifest csv（`sha256,local_path` 两列，缺 `local_path` 会直接 ValueError）。

1. **PBR o-voxel 256（vae 与 u_dit 的目标体素）**
   ```bash
   cd data_prep && bash launch_toys4k_ovoxel_256.sh     # 16 rank 分片, GPU 由 GPUS 环境变量指定
   # 单 case: CUDA_VISIBLE_DEVICES=0 python encode_toys4k_ovoxel_256.py --out $ROOT --resolution 256 --rank 0 --world_size 1
   python validate_toys4k_ovoxel_256.py --root $ROOT
   ```
   链路：Blender `dump_pbr`（Cycles bake base_color/roughness/metallic）→ `o_voxel` flexible dual grid
   → `pbr_voxel_256/{sha}.npz`（6ch，非 block 直读格式）。全量 1684 带贴图资产约 35 分钟量级（16 rank）。
2. **shape o-voxel（可选，shape prior 用）**：`python -m toolkits.encode_mesh_voxel --root $ROOT --rank 0 --world_size 16`
   （Blender `dump_mesh` → dual grid，纯 CPU，`CUDA_VISIBLE_DEVICES=""` 可跑）→ `mesh_voxel_256/{sha}.npz`。
   全量补齐用默认连续分片（不加 `--shard_after_skip`），使 records 并集覆盖全部条目。
3. **img cond 渲染（u_dit 条件图）**
   ```bash
   cd data_prep && bash launch_toys4k_render_cond_512.sh   # 16 rank × 1 Blender × 12 固定线程, 纯 CPU
   ```
   8 视角 × 512 **透明底 RGBA** + `transforms.json` → `renders_cond/{sha}/000.png…`。
   两个必守约定：`--transparent`（训练侧靠 alpha 裁 bbox，灰底会污染 DINO 特征）；
   `--up_axis=-z`（Toys4K 多数资产 -Z up；**负号值必须用 `--key=value` 合并形式**传 argparse，父子进程两处都会踩）。
4. **metadata 与划分**：`python build_toys4k_metadata.py --data_root $ROOT`
   → `metadata.csv`（train/test 划分 + 剔除 3 个已知 Cycles bake 全黑坏 case）。
   索引以 PBR npz 存在性过滤；`raw/metadata.csv` 与各 `new_records/part_*.csv` 加性 merge。

数据集行为：`PBROVoxelDataset` 直读 `pbr_voxel_256/*.npz`（过滤 `.tmp.`）；
`MultiViewImageConditionedPBROVoxelDataset` 读 RGBA、alpha 裁 bbox、`rgb*alpha` 置零背景，
`num_cond_views=1`（u_dit config）；条件特征训练时在线提取，不落盘。

## 4. 训练与验证

```bash
# 先 nvidia-smi 确认空闲卡
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/gpainter/bin/python train_accelerate.py \
  --config configs/vae.json   --output_dir results/vae   --backend attn
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/gpainter/bin/python train_accelerate.py \
  --config configs/u_dit.json --output_dir results/u_dit --backend attn
# 多卡: accelerate launch --num_processes N train_accelerate.py --config ... --backend attn
# 打包冒烟: CUDA_VISIBLE_DEVICES=<空闲卡> python smoke_test.py [attn|spconv]
```

- `--backend` 切换 stride=1 3³ submanifold 卷积实现（`spconv` 库核 / 自研 attn 融合核），
  默认读 `SPARSE_BACKEND` 环境变量；启动日志确认 `[SPARSE] Backend: xxx`。
  **k2 attn 下采样块不受开关影响**（8 子体素注意力 softmax 加权聚合语义 spconv 表达不了）。
- 入口强制 `use_fp16=False` 兼容 Accelerate AMP（fp16 + GradScaler）；bf16 用 `--mixed_precision bf16`。
- u_dit 训练 `p_uncond=0.1` 逐样本 drop 学无条件分支；snapshot 用 `FlowGuidanceIntervalSampler`：
  t∈cfg_interval 时 `x0 = (1+s)·x0_cond − s·x0_neg`（neg_cond 为全零 DINOv2 token），
  默认 `cfg_strength=1.5, cfg_interval=(0,1)`（全程 CFG，等价标准 scale 2.5）、50 步 Euler。
- tensorboard：`tensorboard --logdir results --host 127.0.0.1 --port 6006`，本地 SSH `-L 6006:localhost:6006` 转发。
- vae 参数量构成（attn 后端 639.0M 实测分账）：enc/dec 的 1024ch ConvNeXt stages 各 146.9M、
  512ch 各 73.5M、256ch 各 13.8M、128ch 各 2.3M；decoder ups 159.8M（其中 1024→512 的
  C2S 残差块 120.2M）；k2attn downs 仅 5.6M；latent 投影 0.1M。大头是 27·C² 的 k3s1 卷积 +
  4× 扩张 pointwise MLP 在高通道 stage 的堆叠。spconv 后端 638.2M，差 0.8M 为 attn conv
  逐 tap bias（27 个 vs spconv 1 个）。

## 5. attn conv（mean）优化经验与困难

语义：k3s1 submanifold attn conv = 27-tap 动态权重（query=命中邻居 raw 特征 scatter 均值，
key=LN(value)，logits=q·k/√C+offset_bias，scatter-softmax 加权聚合）；k2s2 下采样 = 8 子体素同语义。
`SP_ATTN_QUERY_MODE=mean`、`SP_ATTN_COMPUTE_DTYPE=bf16` 为当前默认。

### 5.1 诊断结论（稳态实测为准）

- 初观 attn 比 spconv 慢 ~5.4x、显存 ~2x（1.111s/17.75GiB vs 0.207s/8.76GiB，batch8 H200）。
  **单次探针会把 spconv 首步 indice 构建开销计入而得出相反结论**，一切性能结论以热身后稳态为准。
- profiler 分解推翻"高通道 chunk 路径是热点"的预设：最大热点是低通道融合核的
  `_fused_bwd_atomic`（36.6%，399ms/步）；grad_W 分槽原子归约（NSLOT=32）无收益 → 瓶颈非同址竞争。
- 显存差拆账（saved_tensors_hooks）：为反向保存 9.23 vs 6.91 GiB（fp32 激活 vs spconv fp16 副本 ~1.3GiB、
  fp32 stack 权重 ~0.4GiB）+ 前向瞬态 +2.2GiB + 反向瞬态 +2.6GiB（spconv 反向 workspace 仅 0.09GiB）。
- spconv 的 grad_input 同样逐体素 scatter-add，但融合在 CUTLASS 大 tile gather-GEMM-scatter 一体核
  epilogue 里，grad_weight 全 GEMM 归约不用原子；attn 额外承担动态权重的 gl/m1/m2/gq 反向数学。

### 5.2 已落地优化（1.111s/17.75GiB → 0.731s/15.98GiB，差距 5.4x → 3.5x）

1. 低通道融合核 atomic 反向 `num_warps 4→8` + `atomic_bn=32`：单层 175→84ms，显存不变。
2. 高通道可选全融合核 `sp_attn_conv_fused_highc.py`（`SP_ATTN_HIGHC_FUSED=1`）：
   通道分块流式、前向 2 遍 + 反向 3 遍重算 value GEMM；显存 17.75→13.85GiB 但更慢（1.012→1.426s），
   故**默认仍走 chunk 路径**，全融合仅作显存受限时的开关。
3. 流式尾部融合核 `sp_attn_pool_highc.py`（默认启用）：chunk 路径的 torch LN+打分+softmax+聚合
   尾部 + bias 加法 + hit mask 全部入核，chunk 路径只剩 1 个 einsum + 1 个融合核。
4. 剩余差距大头是低通道融合核对（396ms，占差距 63%）。后续方向：bf16 保存省 ~1.7GiB、
   gather/scatter 入核省 ~65ms、低通道大 tile 重写收益上限最大但工程量最高。

### 5.3 困难与陷阱清单（调试中真实踩过）

- **Triton 3.3 编译崩溃**：`OptimizeThreadLocality` pass 在"跨阶段归约布局 + 多 dot 混用"核上
  `PassManager::run failed`；该 pass 纯性能性质，launch 期间作用域化 monkey-patch 为 no-op 规避
  （不可全局污染其他已调优核）。二分定位时 `@triton.jit` 核不能写在 `python -c` 内联脚本（inspect 拿不到源码）。
- **einsum 输出 stride 为转置布局** `(C, N·C, 1)`：按连续布局索引读错数据；核内传 stride_n/stride_k，
  免 `.contiguous()` 拷贝。
- **融合核保存 values[N,K,C] 会跨层累积**使峰值 17.75→32.6GiB：反向改为从 feats/nbr/W/b 重算。
- **autocast 上下文外重算 einsum 走 fp32 SIMT GEMM**：按 compute_dtype 显式包 autocast。
- **把 +bias/*mask 移进核内改变 dtype 提升链**：bf16 不再隐式提升 fp32，下游低通道核收到 bf16 feats
  触发 `atomic_add does not support bf16`；out 按 `promote_types(values.dtype, b.dtype)` 分配复刻原语义。
- **stride=2 输出继承输入 layout** 致 DiT adaLN 广播行数错：stride>1 必须重建 layout。
- **fp16 autocast 无 GradScaler 时梯度非零计数假性偏低**（小 loss 梯度下溢）：精度对拍以 bf16/fp32
  为判据，或 GradScaler 包住 scale/backward/step；trainer 默认 `fp16_mode='inflat_all'` 的 optimizer
  作用于 flatten master 副本，手动冒烟训练步须改 `fp16_mode='amp'` + `use_fp16=False` + `trainer.scaler`。
- **autograd.Function 返回梯度数必须与 forward 输入数严格一致**；返回 None 表示该输入不经此节点反传，
  须自行完成其上游（如 einsum）反向并直接返回 feats/W/b 梯度，避免重复计数。
- 修改公式后等价性误差逐位不变 ≠ 缓存问题，可能是新旧写法数学恒等（同错）：回参考实现逐行核对数学。
- Triton 核 grid Y/Z 超 65535 致大 N 时 CUDA invalid argument；核内全局常量须 `tl.constexpr(...)`。
- 等价性门禁：vector/mean × C512/1024 × fp32/bf16 共 8 组探针（fp32 ~3e-6、bf16 ~4e-3）+ 训练冒烟，
  每步优化后必跑。

### 5.4 环境开关速查

| 开关 | 默认 | 作用 |
| --- | --- | --- |
| `SPARSE_BACKEND` / `--backend` | attn | stride=1 3³ conv 分派 spconv / attn |
| `SP_ATTN_QUERY_MODE` | mean | query 语义 mean / matrix / vector |
| `SP_ATTN_COMPUTE_DTYPE` | bf16 | attn 核计算精度（fp32 累加） |
| `SP_ATTN_HIGHC_FUSED` | 0 | 高通道全融合核（省显存、更慢） |
| `SP_ATTN_GRAD_W_MODE` / `--grad-w-mode` | atomic | grad_W 归约 atomic / gemm（gemm 只省时间不省显存）；`flex` 切换到 §5.5 的 FlexGEMM 式实现 |
| `SP_FLEX_AUTOTUNE` | 1 | flex 核 autotune；0 时每核只用默认配置（对拍探针用，省编译时间） |
| `SP_FLEX_CHUNK_MB` | 512 | flex 高通道路径每块 [n, C] fp32 缓冲上限（MiB），控制瞬态显存 |
| `SPCONV_ALGO` | auto | spconv 算法；k2s2 fp32 无 MaskImplicitGemm 算法须 native |

### 5.5 FlexGEMM 式实现（`--grad-w-mode flex`）

`pbr/modules/sparse/conv/sp_attn_conv_flex.py`，k3s1 submanifold，vector / mean，与原实现 state_dict 互通：

- **Cin/Cout ≤ 256（`SPFlexAttnConv3d`）**：骨架取自 FlexGEMM masked implicit GEMM——体素按 27-bit 邻居掩码的
  Gray 码排序，每个行块只遍历块内命中并集里的 tap（命中率实测仅 ~50%，原核对缺失 tap 照算）；tap 在外、Cin 在内，
  每 tap 后做 LN + online softmax。反向拆三核且无大缓冲：pass A 按输出行重算 v 得逐命中对标量 (α, β, γ, δ)，
  使 gv = α·gout_i + β·q_i + γ·v + δ；pass B 按输入行（对称 tap）求 grad_feats；pass C 按 tap split-K 求 grad_W。
  grad_feats / grad_W 均无逐体素原子（原 `_fused_bwd_atomic` 的 grad_W 原子写约 3.6×10⁹ 次/层是头号热点）。
- **更高通道（`SPFlexAttnConv3dHighC`，含 C2S 的 8 倍通道卷积）**：FlexGEMM explicit-GEMM 式——只对真实命中对按 tap
  做 cuBLAS GEMM（bf16 入 fp32 出），LN/打分/gv 走逐对 Triton 行核，输出与 grad_feats 用 [N, 27] 命中对编号表 gather
  求和（无原子）；前向只存逐对 μ/rstd/logit/w 标量，反向重算 V；按命中对分块（`SP_FLEX_CHUNK_MB`）控制瞬态显存。
- **mean query**：`NbrMean` 用 gather 核直接求命中邻居均值（反向利用邻居对称性同核求梯度），不再物化 [P, Cin]。
- **邻居预处理按 coords 张量身份跨层共享**：原实现每层返回的新 SparseTensor 带空 spatial cache，VAE 一步重建邻居索引
  55 次；flex 模块改为同分辨率共用一份（弱引用，coords 释放即删除）。

对拍（`_bench/probe_flex.py`，相对 fp64 直写参照）：C128/256/512/1024 × vector/mean × fp32/bf16 共 16 组，
flex 误差与原实现同量级（bf16 ≤ 5e-3，高通道 bf16 低于原分块路径；`SP_FLEX_CHUNK_MB=8` 强制多块结果一致）。

实测（H200，torch 2.9.1 / triton 3.5.1，batch 8 Toys4K 样例 N=1.05M，fp16 AMP，`_bench/bench_vae.py`）：

| VAE 一步训练 | 耗时 | 显存峰值 |
| --- | --- | --- |
| attn 原实现（atomic） | 1756 ms | 37.8 GiB |
| attn flex | 595 ms | 34.6 GiB |
| spconv | 390 ms | 29.8 GiB |

单层前向+反向（`_bench/probe_flex.py`，同上设置）：

| 层 | 原实现 | flex | spconv |
| --- | --- | --- | --- |
| C128 @128³（N=253k） | 45.7 ms | 9.2 ms | 7.3 ms |
| C256 @64³（N=60k） | 33.4 ms | 7.4 ms | 4.8 ms |
| C512 @32³（N=14k） | 15.6 ms | 5.4 ms | 3.8 ms |
| C1024 @16³（N=2.9k） | 7.9 ms | 4.4 ms | 2.7 ms |

剩余热点：低通道四核合计 ~159 ms/步；`_gather_wsum` 分块时每块全表扫描（~88 ms/步）；高通道逐 tap 27 次 cuBLAS
调用与小核的启动开销。k2s2 下采样仍走原 `SPAttnConv3d`。

