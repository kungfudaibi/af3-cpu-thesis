# 早期 xfold CPU 实验（2026-10-06）

重要修订：这是第三方 PyTorch 移植版，不是官方 AF3 原版推理。当前 xfold 的 `num_recycles=10` 实际执行主干 10 次；官方 v3.0.0 对应默认配置执行 11 次。因此下列耗时不能作为与官方相同计算量的性能基线。详见[当前进展总览](../../README.md)。

## 范围与状态

目标已完成：在 `ssh cpu-runner` 的独立目录 `/home/researcher/af3-cpu-experiment` 完成了一次真实 CPU 推理，退出码 0。早期可以运行本次小样本实验；尚不能外推到比赛大样本。

## 实测结果

硬件：Intel Core i5-13500，14 核/20 逻辑 CPU，31 GiB RAM；此次限制总 CPU 时间配额为 200%（约 2 个逻辑 CPU），不是独占绑核。

| 指标 | 结果 |
| --- | --- |
| 输入 | 2JO9 链 A，37 aa，无 MSA、无模板，seed 1 |
| 模型计算量 | xfold 默认主干 10 次、200 diffusion steps、5 samples；不等同于官方默认主干 11 次 |
| 整个程序墙钟时间 | 199.049 秒（约 3 分 19 秒） |
| 模型推理阶段 | 192.21 秒 |
| 特征构造阶段（含初始化） | 1.90 秒 |
| 推理子进程峰值 RSS | 3,177,280 KiB，约 3.03 GiB |
| 整个实验 cgroup 峰值 | systemd 报告 3.9G，包含进程与文件缓存等，不等同于 RSS |
| 实验 cgroup swap | 0 B；不代表整机其他进程没有 swap |
| 输出 | 5 个 CIF 结构、各自置信度与总排名文件 |
| 输出检查 | 每个 CIF 成功解析，302 个原子，坐标和排名分数均有限 |

这是首次单次小样本测试，无独立结构精度验证、无完整比赛输入、无优化加速比结论。代码目录约占 6.3 GiB（含环境、源码、构建缓存与权重）；用户级 uv 缓存另计。未删除材料，未保留后台推理任务。

本目录保存 `logs/metrics.json`、`logs/inference.log`、`logs/resource_usage.log`、`logs/environment.txt`、`logs/verification.log` 及全部小样本输出。权重只保留在远程实验目录，不复制到本地资料库。

- 实验开始：31 GiB RAM，可用约 13 GiB，已有其他工作负载；不改公司业务仓库、不安装系统级软件。
- xfold：`https://github.com/lvjx04/xfold`，提交 `e53d83183070d7090b5acff4c7c5fce7e8065b9f`。
- AF3 辅助库：`https://github.com/lvjx04/alphafold3`，标签 `v3.0.0-thuscc25`，提交 `396a05c099f3967f835ceed4fc3f4830045aad09`。
- Python 3.11.16；torch 2.5.1+cpu；JAX/jaxlib 0.4.34；NumPy 2.1.3。
- 权重来自 Google 官方 `https://storage.googleapis.com/alphafold3/af3.bin.zst`。目前官方 README 已有直接下载，不再以申请审批为下载前提，仍受使用条款限制。仅用于学校毕业设计研究，不接入商业业务。
- 历史主机 精确文件名搜索 `/root /home /opt /mnt /srv` 未找到 `af3.bin*`、`af3*.zst`、`*alphafold*`、`fourier*.npy`；不排除改名文件、未挂载存储或其他位置。

## 输入和不可比较之处

清华竞赛指南的输入压缩包分享链接实际返回 `Link does not exist.`，因此不声称重现 ASC/清华比赛测例。

改用 [RCSB 2JO9 FASTA](https://www.rcsb.org/fasta/entry/2JO9/display) 中链 A 的 37 aa 序列；显式空 MSA、空模板，只执行单序列真实模型推理，不执行数据库搜索。输出名称 `2JO9_A_single_sequence_smoke`。

保持 xfold 仓库默认：主干 10 次，200 diffusion steps，5 samples，seed 1。我们没有主动减少该分支迭代数，但该分支循环语义与官方不同，不能声称计算量已对齐；未做量化、剪枝，不启用 autocast。Fourier 常量按 AF3 v3.0.0 `diffusion_head.py` 的 JAX `PRNGKey(42)` 和 256 维公式生成。

后续已将 12 个带 MSA/模板的候选比赛输入下载到远程 `asc25_candidate_inputs/processed/`，校验与元信息见 `logs/asc25_input_inventory.json`。尚未运行这些输入；此前 199 秒结果不变，不因下载新输入而成为原题基线。

## 隔离与复跑

编译限制 CPUQuota=200%、MemoryMax=6G、MemorySwapMax=0、Nice=10。系统缺少 zlib 开发文件，通过 `apt-get download zlib1g-dev zlib1g` 下载 Debian 包并 `dpkg-deb -x` 解包到实验目录 `sysroot`；不执行 apt install。必须同时解包运行库，否则开发包的动态链接指向缺失文件，CMake 会选择不能链接到 Python 扩展的静态库，报 `R_X86_64_PC32`。编译参数 `CMAKE_PREFIX_PATH=.../sysroot/usr`，并行数 2；通过 `--config-settings=build-dir=.../build` 保留中间构建结果。

### 已确认并解决的环境问题

1. C++ 构建最终成功，成功一次耗时 351.6 秒、cgroup 峰值 3.2 GiB（含下载等，不是推理时间）。
2. 官方 `build_data` 在 6 GiB 和 10 GiB 限额下均被 cgroup OOM 终止。独立的 `build_data_streaming.py` 改为逐 CIF data block 使用相同解析器，并共享重复字符串；保留全部 51,346 条记录和原字典结构、pickle 格式。前五个 block 与原方法解析结果完全一致。最终 17.6 秒、cgroup 峰值 1.8 GiB 完成。未声称对全部条目做过独立全量比对。
3. Triton 导入需要补装 setuptools==75.6.0。
4. JAX CPU wheel 无 GPU 支持，旧版 AF3 顶层导入 `jax_triton` 导致启动失败。`attention_cpu_compat.py` 将 `flash_attention` 导入延迟到明确使用 Triton 的分支；同时应用到源码和 venv 已安装文件，未改 CPU 计算表达式或 xfold 模型。修改可由远程 AF3 仓库的 `git diff` 查看。重装 AF3 后需要重新应用补丁。
5. 启动失败记录保留为 `logs/*attempt1*`、`logs/*attempt2*`。第三次成功完成权重加载、特征构造、模型推理和输出验证。

权重压缩包 SHA256：`74d0258616917cd122f5eab6d076afe4a8930e96823851e65e4f777dfb1f33ff`。

运行脚本 `run_cpu.py`：2 个 OMP/MKL/OpenBLAS 线程，CPU-only JAX/PyTorch，1800 秒超时；使用 `resource.getrusage` 记录子进程 peak RSS，日志写入远程 `logs/`。日志使用独占创建，复跑须先归档原日志，不能静默覆盖。

```sh
cd /home/researcher/af3-cpu-experiment
systemd-run --user --unit=af3-inference-20261006 --wait --pipe \
  -p MemoryMax=8G -p MemorySwapMax=0 -p CPUQuota=200% -p Nice=10 \
  -p RuntimeMaxSec=1900 \
  --working-directory=/home/researcher/af3-cpu-experiment \
  /home/researcher/af3-cpu-experiment/.venv/bin/python run_cpu.py
```

即使小样本成功，也不代表可承担长序列、多链复合物、完整数据库搜索或比赛吞吐。首次单次测量不是优化前后的统计基线。

## 主要来源

- [清华 CPU 竞赛指南](https://lab.cs.tsinghua.edu.cn/scc/Applications/AlphaFold3/)
- [AF3 官方参数获取说明](https://github.com/google-deepmind/alphafold3#obtaining-model-parameters)
- [权重使用条款](https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md)
