# 2JO9 同输入结构对照与待查差异

记录时间：2026-11-09，北京时间。毕设主线仍为 CPU 推理。官方 GPU 结果只用于检查结构与计算语义，不用于计算 CPU 加速比。

## 来源与方法

- 输入：公开镜像中的 `37aa_2JO9.json`，SHA256 `8c1d06cf2108c818e785af5e84f2f0a8f46e660b03d5e366f4b292648246c3ce`。蛋白序列 `GAMGPLPPGWEKRTDSNGRVYFVNHNTRITQWEDPRS`，与 [PDB 2JO9](https://www.rcsb.org/structure/2JO9) 的链 A 序列一致。输入含 4 个模板，分别来自 5XMC、6J1X，各 2 个；模板并非 2JO9 本身。输入仍缺少官方竞赛原包哈希的独立核验。
- 官方参考：`google-deepmind/alphafold3` v3.0.0，在 `s2` 的 V100 GPU 1 运行，跳过数据库搜索，强制 `--flash_attention_implementation=xla`。首次运行只设 `XLA_FLAGS=--xla_gpu_enable_triton_gemm=false`，输出异常；日志 `~/bishe/logs/official_v3_37aa_2jo9_msa.log`，输出 `~/bishe/outputs/official_v3_37aa_2jo9_msa/37aa_2jo9/`。2026-11-09 18:44:15–18:46:00，模型阶段 74.99 秒。官方 v3.0.0 [性能文档](https://github.com/google-deepmind/alphafold3/blob/v3.0.0/docs/performance.md)明确说明 V100 配置未经数值准确度验证。
- V100 修正参考：依据 Google DeepMind **后续版本**的[性能文档](https://github.com/google-deepmind/alphafold3/blob/main/docs/performance.md)和[已知问题说明](https://github.com/google-deepmind/alphafold3/blob/main/docs/known_issues.md)，在相同 v3.0.0 源码中增加 `--xla_disable_hlo_passes=custom-kernel-fusion-rewriter`，保留原有 Triton GEMM 禁用标志；输出目录 `~/bishe/outputs/official_v3_37aa_2jo9_msa_v100fix/37aa_2jo9/`，日志同名 `.log`。2026-11-09 18:58:36–19:00:16，模型阶段 72.55 秒。两次运行均退出码 0、5 个 CIF 各 302 个原子、坐标及排名分数有限，但首次运行的结构结果不能作为可信参考。运行脚本 [run_official_candidate.sh](run_official_candidate.sh)按输出名称后缀启用修正参数。
- CPU 候选：同一输入的原始 xfold 10 次循环与独立 11 次循环副本；见 [循环对齐记录](recycle_alignment.md)。
- CPU 噪声修正：xfold 在生成 `noise_scale * torch.randn(...)` 后，紧接着用 `noise = noise_scale` 覆盖了随机噪声。在独立 `~/bishe/xfold-cpu-recycle11-noise` 副本中仅删除这一行，保留 11 次主干；[准备脚本](prepare_noise_fix.py)可重做，修改后 `xfold/alphafold3.py` SHA256 `67f480621ebb20684c8426d6f8c570b0bb1ed4ec9b817bc87248fd6e644135d1`。同输入、2 线程 CPU 运行退出码 0，墙钟 365.44 秒，模型阶段 333.25 秒，峰值 RSS 6,878,796 KiB；日志 `~/bishe/logs/xfold_cpu_recycle11_noise_2jo9_msa_t2.log`，输出 `~/bishe/outputs/xfold_cpu_recycle11_noise_2jo9_msa_t2/37aa_2jo9/`。此单次时间不作为速度结论。
- 实验结构：从 [RCSB 下载 2JO9](https://files.rcsb.org/download/2JO9.cif)，SHA256 `ff7f0f13f415c6065786643ba1c9b17bf2b18fd967cb868bab1ffe0c7bd`。该条目为**复合物的溶液 NMR 结构**，链 A 全长 37 个残基，但首个构象只建模了 31 个残基；因此比较只覆盖匹配的结构区域，不能把分数解释为全长单链的绝对准确度。
- 结构比对：[US-align 官方源码](https://seq2fun.dcmb.med.umich.edu/US-align/bin/module/USalign.cpp)，下载源码 SHA256 `e94a6929117e31c61175223ec40f6b2b4fa4e7407af3ead189bb96d232ffc086`，在 `s2` 用 `g++ -O3 -ffast-math` 编译。版本 `20260826`。使用默认单体比对；以下 `TM_ref` 均按第二个文件即参考结构长度归一化。脚本 [compare_2jo9.py](compare_2jo9.py)。

## 结果

| 模型及输入 | 5 个样本的 TM_ref，对 2JO9 链 A 首个 NMR 构象 | 样本间 TM-score 范围 |
| --- | --- | --- |
| xfold 原始 10 次、带 MSA | 0.65919, 0.65951, 0.65857, 0.65988, 0.65988 | 未在本轮计算 |
| xfold 对齐 11 次、带 MSA | 0.65724, 0.65891, 0.65808, 0.65727, 0.65940 | 0.99619–0.99984 |
| xfold 对齐 11 次且修复噪声覆盖、带 MSA | 0.66158, 0.67466, 0.66150, 0.67391, 0.65061 | 0.84776–0.92841 |
| 官方 AF3 v3.0.0、V100 未修正、带 MSA | 0.15090, 0.15216, 0.15685, 0.20852, 0.15102 | 0.14851–0.18730 |
| 官方 AF3 v3.0.0、V100 参数修正、带 MSA | 0.68446, 0.62613, 0.66239, 0.71069, 0.66938 | 0.78211–0.89897 |

xfold 11 次与未修正 V100 输出两两比较的 TM-score 为 0.14028–0.18942；**修复噪声覆盖的 xfold 与修正 V100 输出**两两比较为 0.78161–0.93945（均按官方 37 残基长度归一化）。xfold 噪声修正后 5 个排名分数为 0.65074–0.74336；V100 参数修正后官方的范围为 0.70667–0.74270。排名分数只是模型内置信度，不能代替真实结构准确度。

## 解释边界与下一步

输出文件合法并不意味着结果正确。未修正 V100 路径与 xfold 原始路径各有明确问题，分别是旧版本在 V100 上未经数值验证，以及 xfold 的扩散随机噪声被覆盖。两个修正版本在本例中恢复了相近的结构及样本多样性，但仍非逐样本一致；跨框架随机数本来不同。单个 NMR 复合物链 A 也不足以证明整体等价。下一步以修正后的独立 CPU 副本为候选基线，继续审计权重映射、模板特征和 dtype，并选择另一条结构样本复核；正式性能实验仍须重复测量、明确相同计算量与计时边界。不得用 GPU 与 CPU 的时间比声称优化收益。
