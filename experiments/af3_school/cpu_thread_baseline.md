# 修复版 xfold CPU 线程探索性基线

记录：2026-11-09，学校 `s2`。输入为公开镜像的 `37aa_2JO9.json`，SHA256 `8c1d06cf2108c818e785af5e84f2f0a8f46e660b03d5e366f4b292648246c3ce`；预计算 MSA 与模板、跳过数据库搜索。源码为独立 `xfold-cpu-recycle11-noise` 副本：11 次主干，修复扩散随机噪声覆盖。2JO9 和 1TCE 的结构对照见[记录](2jo9_structure_comparison.md)、[第二例](1tce_structure_comparison.md)。

运行脚本 [run_cpu_baseline_grid.sh](run_cpu_baseline_grid.sh)按 1、2、4 线程交错执行 3 轮，共 9 次，2026-11-09 19:18–20:18 CST。每次独立进程、独立输出目录，`OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS` 同时设置为目标线程数，JAX 限 CPU、禁用 GPU。每次输出均有 5 个非空 CIF 和排名文件，退出码 0、未超时。逐次指标及汇总在[机器可读 JSON](xfold_cpu_recycle11_noise_2jo9_grid.summary.json)；服务器控制日志 `~/bishe/logs/xfold_cpu_recycle11_noise_2jo9_grid.controller.log`，单次日志、指标和结构均保存在 `~/bishe/logs/` 与 `~/bishe/outputs/`。

| 线程 | 总耗时中位数（范围），秒 | 模型阶段中位数（范围），秒 | 模型阶段相对 1 线程 | 峰值 RSS 最大值 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 541.94（539.58–541.96） | 511.93（509.77–511.93） | 1.00× | 6,879,284 KiB |
| 2 | 365.35（364.12–365.77） | 333.34（332.33–333.65） | 1.54× | 6,878,680 KiB |
| 4 | 285.60（283.54–286.79） | 253.58（251.47–254.73） | 2.02× | 6,879,448 KiB |

这是**增加 CPU 资源的线程扩展性**，不是本人算子优化带来的加速。总时间包括模型加载、特征处理及写盘；模型阶段来自程序日志。共享服务器的背景负载未做独占控制，3 次仅用于探索；正式结论应扩至至少 5 次并记录负载。下一步用独立计时副本定位主干、扩散、置信度等模块的耗时，再选具体优化对象。
