# 学校服务器 AF3 实验环境

配置与验证时间：2026-11-07（北京时间）。主机 `s2` (`cpu-host`)，账户 `researcher`。毕业设计的主线是 **xfold CPU 推理分析与优化**；官方 GPU v3.0.0 环境用于参考。源码、权重、输入、日志和输出位于共享 NFS 家目录 `/home/researcher/nfs/research/bishe`；CPU 虚拟环境位于 `s2` 本地 `/var/tmp/researcher-af3/env`，避免在 NFS 上解包和读取 PyTorch 的大量文件。CPU 环境若被系统清理，需按本记录重建。

## CPU 主线环境

- xfold CPU 分支固定提交 `e53d83183070d7090b5acff4c7c5fce7e8065b9f`，源码包 SHA256 `c513a8c10cedf5fd0d6fe97d5010b71a5842315374ce86348d3aae972dab7932`，目录 `~/bishe/xfold-cpu`。
- AF3 辅助库固定提交 `396a05c099f3967f835ceed4fc3f4830045aad09`，源码包 SHA256 `7d78bdb65a48a0c238d8acd86d3af4ee7051611d2e3c9853bef225ad1a374e93`，目录 `~/bishe/af3-aux-cpu`。[构建脚本](build_cpu.sh)只将其 Triton 导入延后，和[先前 CPU 实验补丁](../early/attention_cpu_compat.py)一致，不改变 CPU 计算表达式。
- Python 3.11.15、PyTorch `2.5.1+cpu`、JAX/jaxlib `0.4.34`、NumPy `2.1.3`。验证：`torch.cuda.is_available()` 为 `False`，JAX 仅显示 `CpuDevice`。本地 CPU 环境与官方 GPU 参考环境相互独立。
- xfold 所需的解压权重 `~/bishe/cpu-weights/af3.bin` 来自同一官方压缩包，SHA256 `df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b`；Fourier 常量由 JAX `PRNGKey(42)` 生成。[准备脚本](prepare_cpu_assets.py)可复做。
- CPU 环境的 `build_data` 已完成，日志 `~/bishe/logs/build_data_cpu.log`。单次运行脚本 [run_xfold_cpu.py](run_xfold_cpu.py)强制 CPU、禁用 GPU、设置线程数、30 分钟超时，并独立记录日志与峰值 RSS。
- CPU 环境的实际安装包清单在 `~/bishe/logs/cpu_installed_packages.txt`。

2026-11-07 的空 MSA 冒烟：`2JO9` 37 aa、seed 1、2 线程、`--fastnn=False`，运行 372.50 秒，其中模型阶段 340.55 秒；峰值 RSS 6,868,640 KiB（约 6.55 GiB）。退出码 0，5 个 CIF 各 302 原子、坐标和排名分数有限。日志和指标分别是 `~/bishe/logs/xfold_cpu_2jo9_empty_msa_t2.log`、`.json`；输出位于 `~/bishe/outputs/xfold_cpu_2jo9_empty_msa_t2/`。运行期间两张 GPU 显存一直为 0 MiB。这证明 CPU 链路可运行，不证明结构准确或性能优于任何参考。

带 MSA 候选输入首次运行：`37aa_2JO9.json` 的 SHA256 `8c1d06cf2108c818e785af5e84f2f0a8f46e660b03d5e366f4b292648246c3ce`，含 4460 条 unpaired MSA 记录、paired MSA 和 4 个模板。2 线程、seed 1、原始 xfold 参数，墙钟 368.14 秒，模型阶段 335.92 秒；峰值 RSS 6,879,136 KiB（约 6.56 GiB）。退出码 0，5 个 CIF 各 302 原子、坐标和排名分数有限；GPU 显存仍为 0 MiB。日志和指标为 `~/bishe/logs/xfold_cpu_2jo9_msa_t2.log`、`.json`，输出为 `~/bishe/outputs/xfold_cpu_2jo9_msa_t2/`。该输入来自公开镜像，缺少官方原包哈希作独立验证；本次单次运行不是重复测量基线或结构精度证明。

当前 xfold 分支默认主干执行 10 次，而官方 v3.0.0 默认执行 11 次；这次运行保留原始分支行为，不能用两者时间直接计算加速比。正式比较前须在独立实验版本中对齐循环语义和精度，并保留两版结果。

2026-11-09 已在独立源码副本中对齐主干为 11 次，并完成同一带 MSA 输入的单次 CPU 运行。源码差异、指标及限制见[主干循环对齐记录](recycle_alignment.md)。

随后用官方 v3.0.0 对同一带 MSA 输入运行，并与 PDB 2JO9 链 A 做 US-align 对照。首次 V100 官方运行及原始 xfold 的采样均发现问题；按照官方后续文档修正 V100 数值路径、在独立 CPU 副本删除 xfold 对随机噪声的覆盖后，本例结果恢复为相近结构。详情见[结构对照与源码修正记录](2jo9_structure_comparison.md)。这仍不是整模型等价证明或性能结论。

同日完成 [107 aa 1TCE 第二例对照](1tce_structure_comparison.md)。修复版 CPU 和修正 V100 官方输出均接近实验结构链 A，且彼此高度接近。随后用[探索性 CPU 重复计时脚本](run_cpu_baseline_grid.sh)在 s2 上对 37 aa 带 MSA 输入按 1/2/4 线程各 3 次交错执行，19:18–20:18 CST 共 9 次均完成；结果见[线程基线记录](cpu_thread_baseline.md)。

之后用独立计时副本完成 4 线程的一次[模块耗时初测](cpu_stage_profile.md)：扩散采样约占模型前向时间的 94%，主干约 6%；继续拆分扩散内部模块。

基于热点对三个单点候选进行[筛选试验](optimization_screening.md)：Q/K/V 投影合并、删除未使用的参考原子成对特征计算、缓存同批输入的参考原子条件特征。对应样本结构未改变，但一次完整运行尚未显示可确认的加速；正式优化方向待更长输入的热点核查。

样本级并行的[隔离试验](parallel_samples_trial.md)已在 37 aa 输入完成三轮：5 个扩散样本并发运行，模型阶段中位数 80.77 秒；串行 4 线程基线为 253.58 秒，单次 12 线程串行对照为 153.03 秒。107 aa 一轮的并行/12 线程串行模型阶段为 193.71/281.79 秒；两例结构对参考链 A 的 TM 范围与现有修正版相近。另以独立每样本随机流的串行和并行副本验证：37 aa 的 5 个 CIF 除时间戳外逐字段相同，排名分数相同。并行使用更多 CPU 核，须同时报告资源消耗；更多长度与重复计时待补。

## 官方 GPU 参考环境

## 固定版本与文件

- 官方源码：`google-deepmind/alphafold3` 标签 `v3.0.0`，标签提交 `4f52a3bb624fd7245fb1ad0bf62d752ffa46f0ce`。通过 GitHub codeload 源码包获取，SHA256 `f4fde43daf4cdf25e4da712f440b8aa8bd8798e2be936a254a562f6cb6eb32df`。源码目录：`~/bishe/alphafold3-v3.0.0`。
- Python 3.11.15；环境 `~/bishe/af3-v3-py311-env`。依照源码中的 `dev-requirements.txt` 锁定依赖安装：JAX/jaxlib/CUDA 插件 0.4.34、NumPy 2.1.3、Triton 3.1.0、RDKit 2024.03.5。额外装 `setuptools==75.6.0` 供 Triton 导入；源码和模型计算代码未修改。
- 实际安装包清单保存在 `~/bishe/logs/installed_packages.txt`。
- C++ 构建依赖用源码 CMake 指定的提交，通过源码包预取并由 `FETCHCONTENT_SOURCE_DIR_*` 传入，原因是服务器上 GitHub `git clone` 卡住。[预取脚本](fetch_build_deps.sh)、[构建脚本](build_official.sh)记录了精确来源；Eigen 3.4.0 使用镜像发布包，源码包哈希由预取脚本输出。
- 官方权重：`~/bishe/models/af3.bin.zst`，从 [Google 公布的地址](https://raw.githubusercontent.com/google-deepmind/alphafold3/main/docs/installation.md)下载，SHA256 `74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff`，与先前 CPU 实验记录相同。须遵守 [权重条款](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)。
- `build_data` 已成功执行，日志 `~/bishe/logs/build_data.log`；生成 `ccd.pickle`（约 570 MiB）及 `chemical_component_sets.pickle`。
- 候选赛题输入来自公开镜像，压缩包 SHA256 `ce0aaf93e559367e974fd9d1d2ad3f71616e4851065f42696ab81c25bb19c9de`，解出 12 个 JSON 到 `~/bishe/inputs/asc25_candidate/processed/`。镜像与此前记录一致，但没有官方原包哈希用于独立比对。

## 实际验证

在 `s2` 的 GPU 1 上，JAX 0.4.34 识别 `CudaDevice`，2×2 矩阵乘法正确完成。随后用 37 aa 的 2JO9 单链、空 MSA、空模板输入执行官方 v3.0.0 推理。输入来自先前实验的 `2jo9_a_single_sequence_smoke_data.json`，复制为 `~/bishe/inputs/2jo9_a_empty_msa.json`，SHA256 `b1f5706d57492f3fe188ea374b121ccccf3d32dff0485ed4ce9434deb1f1fbf0`。

```sh
ssh s2
CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda \
  XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
  XLA_PYTHON_CLIENT_PREALLOCATE=false \
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  "$HOME/bishe/af3-v3-py311-env/bin/python" \
  "$HOME/bishe/alphafold3-v3.0.0/run_alphafold.py" \
  --json_path="$HOME/bishe/inputs/2jo9_a_empty_msa.json" \
  --model_dir="$HOME/bishe/models" \
  --output_dir="$HOME/bishe/outputs/official_v3_2jo9_empty_msa" \
  --norun_data_pipeline \
  --flash_attention_implementation=xla
```

退出码 0，墙钟 98 秒（含首次编译），日志中模型推理阶段 73.64 秒。输出在 `~/bishe/outputs/official_v3_2jo9_empty_msa/2jo9_a_single_sequence_smoke/`。用 [验证脚本](verify_smoke.py)检查：5 个 CIF 均可解析，每个 302 原子、坐标有限，排名分数有限。日志保存在 `~/bishe/logs/official_v3_2jo9_empty_msa.log`。运行时出现置信度计算的空切片 `RuntimeWarning`；输出检查通过，但没有结构准确度结论。

这是**官方版本运行链路验证**，不是候选比赛输入基线。下一步是用 `37aa_2JO9.json` 的预计算 MSA/模板做单独运行，保留独立日志和输出，再开展正确性与性能对照。V100 路径的官方精度未验证，且后续长序列可能超过 32 GiB 显存。完整数据库未下载；已预计算 MSA/模板的输入可用 `--norun_data_pipeline` 跳过搜索阶段。
