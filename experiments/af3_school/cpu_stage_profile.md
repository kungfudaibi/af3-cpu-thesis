# 修复版 xfold CPU 模块耗时初测

记录：2026-11-09，学校 `s2`。以 37 aa `2JO9` 带 MSA 候选输入为例，4 线程、11 次主干、扩散随机噪声修复。该结果是**一次带计时代码的诊断运行**，用于选热点，不用作正式性能对照。

在独立源码副本 `~/bishe/xfold-cpu-recycle11-noise-profile` 中，只增加 `time.perf_counter()` 计时和结果打印；[构建脚本](prepare_stage_profile.py)可重做。单次运行退出码 0，5 个 CIF 均可解析、坐标和排名分数有限。总墙钟 292.79 秒，模型阶段与计时得到的前向合计均约 260.36 秒；[无计时版基线](cpu_thread_baseline.md) 4 线程模型阶段中位数 253.58 秒。计时版的额外开销或共享服务器波动未分离，因此仅使用各模块的大致占比。

| 模块 | 秒 | 占前向时间 |
| --- | ---: | ---: |
| 输入特征嵌入和初始化 | 1.01 | 0.4% |
| 11 次主干计算合计 | 15.28 | 5.9% |
| 扩散采样 | 243.63 | 93.6% |
| 5 个样本的置信度计算与合并 | 0.45 | 0.2% |
| 距离分布头 | <0.01 | <0.1% |

11 次主干单次约 1.36–1.47 秒；扩散采样为明显主耗时。诊断运行日志 `~/bishe/logs/xfold_cpu_recycle11_noise_2jo9_stageprofile_t4.log`，标记 `CPU_STAGE_PROFILE`。下一步在独立副本中拆分扩散头的 conditioning、原子编码、Transformer 和解码耗时，避免仅凭模块名称预设优化对象。

## 扩散头与 Transformer 细分

再建独立计时副本 [prepare_diffusion_profile.py](prepare_diffusion_profile.py)、[prepare_transformer_profile.py](prepare_transformer_profile.py) 和 [prepare_block_profile.py](prepare_block_profile.py)。三次运行均退出码 0，5 个 CIF 可解析且坐标有限。计时版本每次多插入少量 `perf_counter` 调用，以下均为**单次诊断结果**，用于排序而非正式前后性能比较。

扩散头在 4 线程样本中有 5 样本 × 200 步 = 1000 次去噪调用。细分计时中，扩散阶段约 238.5 秒，Transformer 165.3 秒（69.3%），原子编码 39.7 秒（16.7%），原子解码 25.6 秒（10.7%），条件构造 6.4 秒（2.7%）。对应日志标记 `CPU_DIFFUSION_PROFILE`。

Transformer 的一次细分运行显示：1000 次调用中，自注意力模块累计 83.4 秒，过渡层累计 78.6 秒，pair 特征准备约 1.1 秒。更深的自注意力计时为：归一化 15.2 秒、Q/K/V 投影及整理 30.0 秒、点积注意力 8.0 秒、门控及整理 12.2 秒、输出投影 17.2 秒。日志标记分别为 `CPU_TRANSFORMER_PROFILE` 和 `CPU_BLOCK_PROFILE`。这说明在本输入上，单独替换点积注意力的潜在收益有限；Q/K/V 三次投影合并是更直接的实验候选。

`CPU_BLOCK_PROFILE` 中过渡层内部计数覆盖所有复用 `DiffusionTransition` 类的调用，包括 Transformer 外的条件构造；不能直接与 Transformer 的 78.6 秒相加比较。上述占比仅适用于当前 37 aa 输入、4 线程及当前 PyTorch CPU 版本，长输入可能改变热点排序。

## 107 aa 第二例

同一计时副本在 `107aa_1TCE.json` 上以 4 线程运行一次，退出码 0、未超时，5 个 CIF 各 854 个原子且坐标有限。模型阶段与计时得到的前向时间均为 513.59 秒，墙钟 548.21 秒、峰值 RSS 6,959,060 KiB。日志 `~/bishe/logs/xfold_cpu_recycle11_noise_1tce_stageprofile_t4.log`。

| 模块 | 37 aa，秒及占比 | 107 aa，秒及占比 |
| --- | ---: | ---: |
| 输入嵌入与初始化 | 1.01；0.4% | 1.07；0.2% |
| 11 次主干 | 15.28；5.9% | 78.84；15.4% |
| 扩散采样 | 243.63；93.6% | 431.40；84.0% |
| 置信度计算与合并 | 0.45；0.2% | 2.27；0.4% |

两个长度均以扩散为主，但主干占比随长度上升。本表每个长度只有一次带计时代码的诊断，不能据此推断更长序列的确定比例。正式优化首先关注扩散 Transformer，并在至少两种长度上验证；主干在长序列可能成为第二热点。
