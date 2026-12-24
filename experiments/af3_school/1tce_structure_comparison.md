# 1TCE 第二例 CPU 与官方参考对照

记录：2026-11-09，北京时间。此例用于检验 [2JO9 对照](2jo9_structure_comparison.md)中的修正是否只适用于最短输入，不构成完整等价性证明。

## 固定条件

- 输入 `107aa_1TCE.json`，公开镜像候选，SHA256 `5503fb206c126db2a9a23228e34c8ffd238a95f11ee1827b9701d81fded1e7e0`；预计算 MSA 与模板，跳过数据库搜索。
- CPU：`s2`，2 线程，`xfold-cpu-recycle11-noise`，即 11 次主干和扩散随机噪声覆盖修正；程序退出码 0，墙钟 803.24 秒，模型阶段 768.52 秒，峰值 RSS 6,940,804 KiB。输出 `~/bishe/outputs/xfold_cpu_recycle11_noise_1tce_msa_t2/107aa_1tce/`，日志与指标在 `~/bishe/logs/` 同名前缀。
- 官方：AF3 v3.0.0，V100 GPU 1，XLA attention，加 `--xla_disable_hlo_passes=custom-kernel-fusion-rewriter` 规避 V100 数值问题。退出码 0，模型阶段 71.98 秒；输出 `~/bishe/outputs/official_v3_107aa_1tce_msa_v100fix/107aa_1tce/`，日志在 `~/bishe/logs/` 同名前缀。此 GPU 时间不用于 CPU 加速比。
- 实验结构：[RCSB 1TCE](https://www.rcsb.org/structure/1TCE) 的链 A，107 个残基；该条目是与磷酸化肽复合的溶液 NMR 结构。下载文件 `~/bishe/references/1TCE.cif`，SHA256 `aabf7d1747e3b849615ce25da56462fb275a8d0ee615a7ecd9b595cf9c57c0ee`。
- 比对：同一 US-align `20260826`，方法和源码哈希见 [2JO9 记录](2jo9_structure_comparison.md)；脚本 [compare_1tce.py](compare_1tce.py)。TM-score 按第二个文件即参考结构的 107 残基长度归一化。

## 结果

两种运行各产出 5 个可解析 CIF，每个 854 个原子，坐标和排名分数有限。

| 对照 | 五个样本的 TM-score 范围 | 其他 |
| --- | ---: | --- |
| 修复版 CPU 对实验结构链 A | 0.88190–0.88966 | 比对 103–104 残基，RMSD 1.58–1.77 Å |
| 修正 V100 官方对实验结构链 A | 0.87987–0.88600 | 比对 103–104 残基，RMSD 1.72–1.84 Å |
| CPU 与官方输出两两比较 | 0.96247–0.99660 | 25 对结构，按官方输出长度归一化 |
| CPU 内部五样本两两比较 | 0.96821–0.99541 | 10 对结构 |
| 官方内部五样本两两比较 | 0.96618–0.99685 | 10 对结构 |

CPU 排名分数范围 0.83492–0.84737；官方参考为 0.82227–0.84352。两者结构接近，分数范围也接近。该例结构属于蛋白与肽的复合物，本次只预测链 A；对原复合物中的链 A 比对不能评估肽结合界面。另因随机数实现和 dtype 不同，不要求样本编号一一对应，也不把高 TM-score 解读为所有中间张量等价。

## 结论及后续

在 37 aa 和 107 aa 两个不同输入上，11 次主干、噪声修正的 CPU 版本均产出有效结构，并与修正 V100 参考及实验结构表现出合理的一致性。下一阶段仍需审计关键模块和 dtype，随后在同一 CPU 上开展重复计时与热点分析。当前 803 秒是单次运行，不作为稳定性能基线。
