# 面向 CPU 平台的 AlphaFold 3 推理性能分析与优化

本仓库归档 CPU 推理实验、阶段计时、算子采样、内存记录和自动优化系统。快照截至 2026-12-24 北京时间 15:08。负结果、超时及精度失败均保留。

**最新结果**　海光 86 轮和鲲鹏 73 轮共 159 份算子研究回执，其中包含一次 FP64 诊断。按当前验收标准，两台机器均尚无通过整模型双配对的候选。早期 JAX 线程实验与这批 xfold 实验分开统计。

[全部 159 轮 CSV](rounds.csv) · [研究迭代与回执](docs/研究迭代与回执.md) · [系统与复现说明](system/README.md) · [跨平台对照](comparisons/README.md)

## 583 残基 1CF3 基线

同一行的优化结果只和本机同配置对照。两台机器的性能差异同时受数学库、线程与平台环境影响。固定 8 核、FP32、5 份输出。

| 平台 | 原版墙钟 | 峰值 RSS | 8 线程 FP32 MM | 逻辑复制带宽 | 原始记录 |
| --- | ---: | ---: | ---: | ---: | --- |
| 海光 x86_64 | 11864.36 s | 13.71 GiB | 148.57 GFLOP/s | 38.48 GB/s | [硬件与 Profile](results/hygon/study.json) · [阶段计时](results/hygon/study/profile/metrics/stage_times.json) · [算子](results/hygon/lab) |
| 鲲鹏 aarch64 | 7352.77 s | 12.96 GiB | 412.23 GFLOP/s | 115.05 GB/s | [硬件与 Profile](results/kunpeng/study.json) · [整模型](results/kunpeng/explore/model) · [算子](results/kunpeng/lab) |

硬件列为预热后七次测量的中位数，复制带宽按逻辑读写量计算。硬件测试结果不等于理论峰值。两个 study.json 包含 hardware、profile、baseline 和 plan。阶段计时可能嵌套，不能直接相加。

### 有代表性的实验

- **海光数学库**　[指令采样](results/diagnostics/dispatch.json) 与 [第 78 轮 FP64 参考对照](results/hygon/lab/round-00078.json) 表明，oneDNN 局部耗时可降低约 70%，但结果与默认 FP32 库有逐元素偏差，未进入整模型收益统计。
- **鲲鹏 Softmax**　[第 53 轮](results/kunpeng/lab/round-00053.json) 的两个种子局部降幅均超过 43%。583 首对原版 7348.32 s、候选 7389.92 s，实际多用 41.60 s。预测节省 537.97 s，差额约 579.57 s。原估计使用单次回放的 CPU 自耗时占比，微基准与真实张量规模相差约 166 倍。[第 74 轮](results/kunpeng/pending/round-00074.plan.json) 是待执行的归因计划，未计入已有回执。
- **内存与布局**　[鲲鹏复测](results/kunpeng/lab/round-00053.json) 中 receipt.investigation 保存了分块校验及非连续张量对照。局部验证额外峰值从 1661.31 MiB 降至 24.83 MiB。该数字不代表整模型节省量。[SiLU 第 3 轮](results/kunpeng/lab/round-00003.json) 与 [第 6 轮](results/kunpeng/lab/round-00006.json) 均未达到整模型性能门槛。
- **官方 JAX 线程设置**　[1TCE 配对分析](experiments/research/README.md) 在固定主机、10 个物理核、六组热缓存配对中测得关闭 Eigen 多线程后端到端耗时降幅中位数 28.50%。结论限于该输入和配置。

## 归档导航

| 内容 | 位置 |
| --- | --- |
| 早期 CPU 环境、输入清单、资源记录 | [启动实验](experiments/early) · [学校环境](experiments/af3_school) |
| JAX 与 PyTorch 阶段分析 | [双实现对照](experiments/research/dual-implementation) · [BW1100](experiments/af3_school/bw1100_v305_trial.md) |
| 早期自动筛选 | [海光 6 轮](results/hygon/explore) · [鲲鹏 30 轮](results/kunpeng/explore) · [历史实验](results/legacy) |
| 自动优化与验证 | [海光控制器](system/scnet) · [鲲鹏控制器](system/kunpeng) · [执行端](system/worker) · [海光生成的算子](results/hygon/generated) |
| 历史加速卡对照 | [BI-V150 与 BW1100](results/historical) · [独立设备测试](comparisons) |

在仓库根目录运行 `python verify.py` 即可离线校验索引、回执、JSON、压缩追踪文件和 SHA-256。建议使用 Python 3.10 或更高版本。公开版做过脱敏，原始实验里的文件摘要对应当时的运行环境，公开快照的摘要见 [SHA256SUMS](SHA256SUMS)。

## 早期 AMD 与 ARM 实验

以下为此前归档时的覆盖情况，和后续增量测量分开列示。

### 样本覆盖

12 例公开镜像候选输入中，已确认 **8 个不同输入**完成过结构预测，仓库内有 **7 例**的可核对结果。官方 JAX 完成 2JO9、1TCE、3DB6、1MUU。ARM64 xfold 完成 4XWK、1CF3、4A5S，另用 2JO9 做环境验证。7LZH 在 11 月 24 日的旧实例上完成，当时已核对校验摘要，原始 Profile 尚未找回。仍无完成记录的四例是 5L6H、1G9A、1T3T、5KIS。每个成功输入的 5 份结构是同一输入的独立扩散样本，均通过有限坐标和排名分数检查。结构准确度需要单独评估。

## 官方 JAX · AMD EPYC 9K84

AlphaFold 3 v3.0.5、JAX 0.10.2，固定 NUMA 0 的 10 个物理核、32 GiB 容器内存上限、Eigen 多线程关闭。每例用独立冷缓存，尝试一次，单例限时 90 分钟。

| 输入 | 有效 / 编译桶 token | 端到端 | 峰值 RSS |
| --- | ---: | ---: | ---: |
| 2JO9 | 37 / 128 | 4.09 min | 6.74 GiB |
| 1TCE | 107 / 128 | 4.07 min | 6.63 GiB |
| 3DB6 | 301 / 384 | 38.20 min | 9.61 GiB |
| 1MUU | 436 / 512 | 54.02 min | 12.33 GiB |

1CF3、4A5S、7LZH、5L6H 在模型阶段达到 90 分钟超时。4XWK、1G9A、1T3T、5KIS 在 1536-token 编译桶下触发 cgroup OOM。两例 128 桶的模型时间均约 229 秒。[12 例原始汇总](results/jax-amd/summary.json)

## xfold · ARM64 CPU

xfold CPU 分支使用 PyTorch 2.5.1，绑定 10 个高性能核，实例内存上限 112 GiB。4XWK 使用 1284-token 特征张量，模型推理耗时 **8 小时 24 分 32 秒**，进程峰值 RSS 为 **76.8 GiB**。5 份候选各含 9,981 个原子，坐标与排名分数通过完整性检查。置信度后处理记录了运行时警告。

| 4XWK 阶段 | 耗时（秒） | 占模型前向 |
| --- | ---: | ---: |
| 主干 | 22,112.35 | 73.0% |
| 扩散采样 | 7,485.32 | 24.7% |
| 置信度 | 672.61 | 2.2% |

在这个长输入上，热点集中在主干。阶段诊断中的子模块计时含嵌套区间，不能直接相加。两组实验的框架、硬件、填充与内存约束不同，分别作为各自条件下的基线。[运行与校验指标](results/xfold-arm/run_metrics.json) · [4XWK 阶段计时](results/xfold-arm/stage_times_4xwk.json)

### 11 月 30 日 Spark 重跑

固定 10 个 Cortex-X925 核，实例内存上限 110 GiB。两例使用未分块的 xfold CPU 路径，各生成 5 份通过校验的结构。原始指标、逐阶段计时、三角注意力及三角乘法的算子采样和内存时序来自两个字节一致的 Longhorn 副本。

| 输入 | 端到端 | 峰值 RSS | 主干占比 | 三角注意力占比 |
| --- | ---: | ---: | ---: | ---: |
| [1CF3，583 残基](results/xfold-arm/spark-rerun-2026-11-30/583aa_1CF3) | 78.96 min | 13.09 GiB | 53.8% | 34.9% |
| [4A5S，740 残基](results/xfold-arm/spark-rerun-2026-11-30/740aa_4A5S) | 133.29 min | 20.23 GiB | 57.9% | 39.7% |

实例停机时，7LZH 的重跑已进入第 3 次主干计算。该批需要补齐的 Profile 共 5 例，包括 7LZH 和后续 4 例。三角注意力计时跨多个调用位置，与主干计时区间可能重叠。
