# xfold 在 BW1100 上的 CPU Profiling

xfold 固定在 `e53d83183070d7090b5acff4c7c5fce7e8065b9f`，辅助 AlphaFold 3 实现固定在 `lvjx04/alphafold3@396a05c099f3967f835ceed4fc3f4830045aad09`。使用 PyTorch 2.5.1+cpu、JAX 0.4.34 和 NumPy 2.1.3。主机镜像提供 Python 3.12.16，学校环境使用 3.11.15。模型参数使用同一官方权重文件，沿用学校已验证的 11 次 trunk 调用和扩散随机噪声修正，CPU 路径关闭 fastnn Triton 实现。

## 调用链和测量边界

| 阶段 | 源码 | 工作负载 |
|---|---|---|
| 读取与特征化 | `run_alphafold.py` → 辅助包 `data.featurisation.featurise_input` | 固定 2JO9 和 1TCE JSON 内嵌的 MSA 与模板，复用给定 seed。CLI 输出特征化时间，另存特征 shape 和 dtype。 |
| 目标特征初始化 | `xfold/alphafold3.py` → `AlphaFold3.create_target_feat_embedding` | 整理 token 与 atom 特征，初始化 single 和 pair 表示。 |
| 循环更新 | `xfold/alphafold3.py` → `Evoformer.forward` | 11 次调用，每次更新模板表示，MSA 最多取 1024 行，经过 4 个 MSA block 与 48 个 Pairformer block。single 384 通道，pair 128 通道。 |
| 扩散结构生成 | `xfold/alphafold3.py` → `AlphaFold3._sample_diffusion` → `xfold/nn/diffusion_head.py` | 5 个样本各串行执行 200 步，每步包含随机刚体变换、噪声、条件计算、atom 编码、24 个 diffusion transformer block、atom 解码。 |
| 置信度与距离分布 | `xfold/nn/head.py` | 每个样本单独调用置信度头，最后从 trunk pair 表示计算一次 distogram。 |
| 输出 | `run_alphafold.py` → `ModelRunner.extract_structures` | 转换模型结果、写入样本 CIF 和排名。CLI 单独报告结构提取时间。 |

每个输入运行三种模式。baseline 使用 CLI 推理时钟与进程峰值 RSS。stages 增加顶层和子阶段的 CPU 墙钟时间，部分子阶段有包含关系。operators 在指定 recycle、去噪步和置信度调用上采集实际 ATen 调用和输入形状，另存 Chrome trace。算子记录的 self CPU time 避免重复统计嵌套操作，用于窗口内归因。插桩开销由同一输入的各模式独立日志计算。

相同的 JSON 和权重用于两套框架。在框架间解读实验前报告真实 token/MSA padding 与数据类型。xfold 的辅助特征化版本、浮点路径和随机数实现可能与官方 JAX 不同。数值检查对照 xfold 自身的 baseline，每个样本检查 atom 标识、有限坐标、坐标误差和 ranking score。

CPU 核 10–19 与 NUMA 节点 0 在启动命令中固定，PyTorch intra-op 10、inter-op 1。推理禁用网络。和官方 JAX 并行时的结果可用来定位各自阶段的瓶颈。框架间时间比较应使用串行复测，并保持一致的核心数和 NUMA 条件。

远端运行目录位于 `/data/researcher-af3-thesis-v305/dual-research/torch`，`current_results.txt` 指向当前批次，`started.txt` 和 `finished.txt` 分别记录各次运行进入和完成的时间。

## 构建来源与复现

| 归档 | 下载地址 | SHA-256 |
|---|---|---|
| `xfold.tar.gz` | [lvjx04/xfold e53d831](https://codeload.github.com/lvjx04/xfold/tar.gz/e53d83183070d7090b5acff4c7c5fce7e8065b9f) | `c513a8c10cedf5fd0d6fe97d5010b71a5842315374ce86348d3aae972dab7932` |
| `aux-verified.tar.gz` | [lvjx04/alphafold3 396a05c](https://codeload.github.com/lvjx04/alphafold3/tar.gz/396a05c099f3967f835ceed4fc3f4830045aad09) | `7d78bdb65a48a0c238d8acd86d3af4ee7051611d2e3c9853bef225ad1a374e93` |

辅助包编译从 BW1100 的 `source-v305/.af3-dep-archives` 复用以下归档。按表核对全部文件，前两列也用于独立获取同版本源码。

| 归档文件 | 仓库与提交或标签 | SHA-256 |
|---|---|---|
| `abseil-cpp.tar.gz` | abseil/abseil-cpp `d7aaad83b488fd62bd51c81ecf16cd938532cc0a` | `3a1f642ea21f45b220a01708d06b46042a3b750f31772b52371d6268f02d5bbc` |
| `pybind11.tar.gz` | pybind/pybind11 `2e0815278cb899b20870a67ca8205996ef47e70f` | `a50dfa85eda59b4c95180dd06baec89437ee1bc28ba92c5d9d1f853738ddd490` |
| `pybind11_abseil.tar.gz` | pybind/pybind11_abseil `bddf30141f9fec8e577f515313caec45f559d319` | `a92e5faba0397eb4a6ba79317ab57de7891dc69ca8848cf2326abe28d5179c8f` |
| `cifpp.tar.gz` | pdb-redo/libcifpp `ac98531a2fc8daf21131faa0c3d73766efa46180` | `5fa208efa5aa7890b2a31ac1743ffb4dfc8bdc2605f590cc4639cc8922b18890` |
| `dssp.tar.gz` | PDB-REDO/dssp `57560472b4260dc41f457706bc45fc6ef0bc0f10` | `6cf3068527117e9a613728633a62f489af8890d5c30e7db919183b470e972258` |
| `libmcfp.tar.gz` | mhekkel/libmcfp `v1.3.1` | `28d298940d48610f45ea357c5b34c0d9e8c072cbb5e3582c27ce9a9038c1c400` |
| `boost-rx.tar.gz` | boostorg/regex `boost-1.83.0` | `1aa9cbe85e9a0077b20a3da3d1a48dbf2b9564d1c770e0cc5895354aff9f4616` |
| `my-eigen3.tar.gz` | libeigen/eigen `3.4.0` | `8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72` |

首次布置该轨道时，设置 `bundle` 为这些研究文件所在目录，`compat` 为仓库内 `experiments/af3_cpu/attention_cpu_compat.py` 的绝对路径。将两个已校验的源归档放到 `$track`，再准备构建上下文。

```bash
base=/data/researcher-af3-thesis-v305
track="$base/dual-research/torch"
mkdir -p "$track"/runtime "$track"/context/{aux,xfold,archives} "$track"/weights
tar -xf "$track/xfold.tar.gz" -C "$track/context/xfold" --strip-components=1
tar -xf "$track/aux-verified.tar.gz" -C "$track/context/aux" --strip-components=1
cp -a "$base/source-v305/.af3-dep-archives/." "$track/context/archives/"
cp "$compat" "$track/context/attention_cpu_compat.py"
cp "$bundle/Dockerfile.runtime" "$track/runtime/Dockerfile"
cp "$bundle"/{Dockerfile.aux,Dockerfile.research,build_aux.sh,run_bw1100.sh,run_xfold_research.py,prepare_research_data.py,verify_output.py} "$track/context/"

model="$track/context/xfold/xfold/alphafold3.py"
sed -i -e 's/range(self.num_recycles):/range(self.num_recycles + 1):/' \
       -e '/^        noise = noise_scale$/d' "$model"
docker build --network host -t researcher/af3-xfold-runtime:torch251cpu "$track/runtime"
docker build --network host -f "$track/context/Dockerfile.aux" \
  -t researcher/af3-xfold-aux:396a05c "$track/context"
```

第一处模型改动将默认的 10 次设定执行为首轮加 10 次 recycle。第二处改动保留 `noise_scale * torch.randn(...)`，避免随后被一行确定性的 `noise = noise_scale` 覆盖。辅助包只替换为已有 CPU 兼容 attention 导入逻辑。整合镜像从辅助包的已锁定 libcifpp 源码复制字典并导入测试 `alphafold3.cpp`。PyTorch wheel 来自 PyTorch 官方索引，其余 Python wheel 通过阿里云 PyPI 镜像下载。Dockerfile 固定主要依赖版本，当次运行以镜像 ID 追溯全部依赖。

模型权重须由有权限的使用者在 `$base/models/af3.bin.zst` 提供。解压并验证后将 `af3.bin` 放在 `$track/weights`。由运行脚本用同一 CCD 生成 legacy cache，以及用 JAX 0.4.34 生成 xfold 的 Fourier 常量。推理以只读挂载访问这些资产。

| 固定资产 | SHA-256 |
|---|---|
| `$base/inputs/37aa_2JO9.json` | `8c1d06cf2108c818e785af5e84f2f0a8f46e660b03d5e366f4b292648246c3ce` |
| `$base/inputs/107aa_1TCE.json` | `5503fb206c126db2a9a23228e34c8ffd238a95f11ee1827b9701d81fded1e7e0` |
| `$base/ccd/components.cif` | `67f59910f76c31d43e877a671a19dcd761acb0793020b2b91ace770276f1f4fe` |
| `$base/models/af3.bin.zst` | `74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff` |
| `$track/weights/af3.bin` | `df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b` |

准备资产和两个依赖镜像后，由 `bash "$track/context/run_bw1100.sh"` 构建整合镜像和运行各模式。2026-11-22 批次 `20261122_194144` 的基础镜像为 `84287820add6a9b9741976fadccdd1c372f4605e8fad16493daddc816aad23f3`，Torch 层为 `7340e2e6f9c93e0f6df7ab73204c2b383733756588b6aec32046260d3c570e7a`，aux 层为 `e71d53d0b0258ba95fa731faa94048d2739cac467ceb9a03727b477a6c2724d0`，实际推理镜像为 `4c710883b9a9ff408dc4fb77ed47f85e28cd73ffc989644d2f979a52a2bf5f4c`。

## 首批诊断结果

2JO9 基线前向为 151.85 s，runner 164.06 s，峰值 RSS 6,156,652 KiB。阶段版前向为 147.43 s，runner 162.47 s。两次运行的 5 个样本各含 302 个原子，CIF 坐标、原子标识和排名分数一致。基线和阶段版与 JAX 的运行时段部分重合，当前时间差合并了插桩与资源波动。

1TCE 基线前向为 309.70 s，runner 322.14 s，峰值 RSS 6,291,904 KiB。5 个样本各含 854 个原子且坐标有限，排名分数范围为 0.83492–0.84737。与 0–9 核的首次去噪诊断和微基准部分重叠。

2JO9 完整算子采样产生 2 个 trunk、5 个去噪及 1 个置信度窗口。前向 193.95 s，runner 208.96 s，峰值 RSS 8,163,048 KiB，5 个样本的 CIF 坐标与排名仍和 baseline 一致。相对 baseline 的前向时间差为 +27.7%，包含并发变化。去噪首步中所选两类矩阵乘占 ATen self CPU time 的 25.1%，第 101、200、201 次调用分别为 18.3%、19.5%、19.6%。

| 2JO9 阶段 | 秒 | 占对应阶段 |
|---|---:|---:|
| 扩散采样 | 134.09 | 前向 91.0% |
| 11 次主干 | 10.55 | 前向 7.2% |
| 扩散 Transformer | 86.66 | 扩散 64.6% |
| 去噪 atom encoder | 27.91 | 扩散 20.8% |
| 去噪 atom decoder | 14.84 | 扩散 11.1% |
| 去噪条件构造 | 3.95 | 扩散 3.0% |

1TCE 阶段版前向为 312.90 s，runner 为 326.42 s。与自身 baseline 对照，5 个样本的坐标、原子标识及 ranking 相同。扩散采样 260.02 s，占前向 83.1%。11 次主干共 48.93 s，占前向 15.6%。扩散中 Transformer 为 139.93 s（53.8%），atom encoder 为 66.39 s（25.5%），atom decoder 为 34.13 s（13.1%），条件构造为 18.55 s（7.1%）。与 2JO9 对比，1TCE 的主干和条件构造比重更高，两例不能单独分离 token 数与输入内容的影响。

首次去噪诊断由 `capture_first_window.py` 在 JAX 结束释放的 0–9 核运行，保持相同 seed、5 个样本与 200 步的配置，在持久化第一个窗口后退出。该单窗口与 1TCE 基线并行，保存在批次的 `37aa_2JO9/first-denoise/metrics`。全部已归因 ATen self CPU time 为 203.53 ms，标记区域 token attention 占 78.33 ms，token transition 占 76.14 ms。attention 的 QK 和 AV 两类 `aten::bmm` 合计 1.07 ms。Transition 的 `[37,768] × [768,3072]` 和 `[37,1536] × [1536,768]` GEMM 均执行 24 次，两类 `aten::mm` 累计 53.00 ms，占窗口 26.0%。

`transition_microbench.py` 单独比较 baseline 与 oneDNN FP32 权重预打包后的两次 GEMM 和一次 SiLU 门控。10 线程，每形状 8 个交替批次，每个批次重复 30 次。预打包在计时前进行，单个固定权重形状的热点缓存较理想，完整模型会轮流访问 24 层不同权重。原始结果在批次下的 `transition_fp32_microbench.json`。

| Token 数 | Baseline 中位数 | 预打包中位数 | 局部耗时变化 | 最大绝对数值差 |
|---:|---:|---:|---:|---:|
| 37 | 803.31 µs | 416.31 µs | -48.2% | 2.98e-6 |
| 107 | 1566.63 µs | 894.57 µs | -42.9% | 3.10e-6 |

完整模型候选仅对扩散 Transformer 的 24 个 token transition 层预打包两组 FP32 权重，保持归一化、SiLU、门控和采样逻辑。`run_transition_candidate.py --self-check` 在带条件归一化和门控的完整 transition 层验证 37/107 token，最大绝对数值差分别为 1.71e-7 和 1.79e-7。候选保留两组 packed weight 时仅权重数据约需额外 324 MiB。

将 `run_transition_candidate.py`、`verify_transition_pair.py` 和 `run_transition_pair.sh` 放入 `$track/context`，运行 `bash "$track/context/run_transition_pair.sh"` 启动 2JO9 完整模型探索配对。该脚本在同一镜像、CPU 0–9、NUMA 0 下按 baseline、packed 顺序运行，与原 10–19 核 profiling 队列可以并行。该次配对记录打包时间、模型前向、runner 和峰值 RSS。预定检查为实际覆盖 24 个 token transition，5 个样本原子标识一致，坐标、排名和所比较的置信度有限，逐样本坐标 RMSD 不大于 0.02 Å，最大坐标差不大于 0.1 Å，排名绝对差不大于 0.001，pLDDT 及 PAE 的逐元素最大差不大于 0.1。结果放在批次下的 `37aa_2JO9/transition-full-pair`。如通过，应按相同 CPU 控制条件将 2JO9 与 1TCE 的配对各交替复测。

该批的完整 2JO9 探索配对已完成。baseline 前向 127.56 s，packed 126.15 s（-1.11%）。runner 为 138.96 → 137.94 s，进程峰值 RSS 为 6,162,956 → 6,168,232 KiB。实际覆盖 24 层，打包合计 0.0265 s。5 个样本均通过数值检查，最大坐标差 0.001 Å，最大的逐样本 RMSD 0.000230 Å，序列化 ranking、pLDDT 和 PAE 相同。配对期间另一组核心从 2JO9 算子采样切换到 1TCE 阶段计时。主机拓扑显示 CPU 8–15 共用 32 MiB L3，两组容器均有核心位于该域。当前单对结果不足以确认整模型收益。
