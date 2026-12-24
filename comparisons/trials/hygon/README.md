# 海光 BW1101 · FP16 fused-add RMSNorm 输出写回

在单张 BW1101（gfx938），对 1×4096 FP16 输入、FP32 累加的独立 HIP 原型，将每个线程两趟输出合计的四条 8 字节写回改为两条 16 字节写回。三次独立启动进程，算子耗时中位数分别降低 **7.50%、7.84%、7.57%**。每次测试的 24 对样本中，候选都更快。

| 进程 | 基线中位数，µs | 候选中位数，µs | 候选胜出 |
|---|---:|---:|---:|
| 1 | 4.885 | 4.518 | 24/24 |
| 2 | 4.891 | 4.507 | 24/24 |
| 3 | 4.868 | 4.499 | 24/24 |

## 正确性与计时

夜间原型对第二次写回重复叠加了 8 字节偏移，且原设备校验分支漏填随机输入。补齐随机输入并用 NaN 预填输出后，在四个种子的 16,384 个元素中，原基线有 16,258 个超出误差阈值。修复后的基线使用同一基址和指令偏移 0、8。[初次设备校验](rejected-baseline.json)

每个新进程中两端的结果均与 FP64 主机参考对照，容许误差为 atol=0.01、rtol=0.002。两个版本最大绝对误差都为 0.00048828125，彼此逐位相同。每个版本分别预热 128 次。24 对样本按 AB、BA 交替，每个计时窗口以 HIP event 同步并除以 256 次启动数，记录稳态均摊耗时。[三次原始测量](measured.json)

## 框架和指令

定位线索来自 AITER 的 1×4096 fused-add RMSNorm 二进制。环境有 vLLM 0.24.0+empty、AITER 0.1.2 厂商构建、DTK 26.04 和 DCC 26.02.0-0。实测原型只产生归一化输出，没有实现部署内核的 residual 写回。下一步需对实际 gfx938 框架分派、完整输出和端到端指标单独验收。

编译参数为 `--offload-arch=gfx938 -O3 -std=c++17`。对同源文件再加 `--cuda-device-only -S`，从两个 kernel 的汇编分别观察到如下输出存储。[实测源码](store_merge.hip)

~~~asm
; baseline, two passes
global_store_dwordx2 v[23:24], v[0:1], off offset:0
global_store_dwordx2 v[23:24], v[2:3], off offset:8
global_store_dwordx2 v[6:7], v[0:1], off offset:0
global_store_dwordx2 v[6:7], v[2:3], off offset:8
; candidate
global_store_dwordx4 v35, v[0:3], s[8:9]
global_store_dwordx4 v[4:5], v[0:3], off
~~~

## 设备接入和复跑

BW1101 专家容器保留 UID 1000、默认 seccomp、单个 render 节点和 /dev/kfd。为 UID 1000 补充容器内 passwd 项，并将宿主驱动匹配的 HyHAL 的 lib、hsa、asic_bin 用户态文件复制到容器的 /opt/hyhal。加载 `. /opt/dtk/env.sh` 后，HIP 可见单卡，PCI 为 0000:05:00.0。三次测量前设备利用率均为 0%，已用显存约 2 MiB。容器重建后需重新配置上述运行时文件。

在调度 Mac 的仓库根目录运行 `python3 trials/hygon/hygon_replay.py` 可通过固定 SSH 动作取得相同格式的三轮 JSON。执行前检查设备映射、利用率、显存及固定源码和可执行文件的 SHA-256；回传后再次核对源码、实际架构、逐元素正确性和样本数。[Mac 校验器](hygon_replay.py) · [容器回放入口](device_replay.py)
