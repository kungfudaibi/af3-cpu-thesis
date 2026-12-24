# 昆仑 P800 单请求 GDN prefill 定位与融合实验

在单张昆仑 P800 上，Qwen3.5-35B-A3B 的 128-token prefill 有一个可重复的 GDN 初态处理热点。实验性融合把热请求的首 token 中位延迟从 737 ms 降到 597 ms，恢复原版后回到 733 ms。模型输出一致性尚未通过，补丁仅供复现。

## 整模型结果

| 每组 8 次，取中位数 | 原版 A | 融合 B | 恢复原版 A |
|---|---:|---:|---:|
| TTFT | 737.1 ms | 596.9 ms | 733.4 ms |
| TPOT | 571.9 ms | 570.9 ms | 570.0 ms |
| 6-token 请求端到端 | 3596.3 ms | 3450.7 ms | 3583.9 ms |
| 与首个 A 逐 token 完全相同 | — | 5/8 | 5/8 |

每组正式测量前用两个提示各预热一次，之后在两条不同的 128-token 合成中文提示间交替，单请求、temperature=0、强制生成 6 个 token。三个组使用同一个镜像和模型，分别启动服务，在各自的正式测量期间关闭 trace 采集。原版 A 在正式测量前还采过 profile，恢复组从新进程启动。TTFT 为到达首个含 token 的流消息，TPOT 为首 token 至响应结束的时间除以 5。启动时都配置了相同的 profiler 环境。没有生产请求、业务 SLO 或峰值吞吐数据。

B 对首个 A 的 TTFT 降低 19.0%，端到端降低 4.0%。B 的 8 次 TTFT 范围为 594.5–605.6 ms，两个 A 的范围分别为 735.1–738.5 ms 和 729.2–735.6 ms。每组仅一次独立启动，两种提示，结论限于这个负载。

## 从 trace 到候选

沿用 DGX 实验中分开比较采集窗口与关闭采集回放的做法。这里使用 PyTorch Profiler 和昆仑的 CUPTI 兼容接口，同时采集 CPU op、运行时 API、vLLM 调度步标记和设备 kernel。先预热，采两次纯 prefill（128 输入、1 输出）和两次含 decode 的请求（128 输入、5 输出）。后者各有 1 个 prefill 标记和 4 个 decode 标记。按工作线程、调度步和 launch correlation 联结事件，重叠的设备区间取并集。标为 decode 的原始文件包含整个请求，应按 execute 标记选取阶段。

- **Prefill**。两个原版纯 prefill 窗口内，GDN 外层 CPU 范围分别约 244 和 242 ms。该范围内的索引读取及写入 kernel 设备时间合计约 112 ms。沿实际加载的昆仑插件找到 prefill 初态处理逻辑：从 SSM 缓存取行，再把无历史状态的行清零。只在实验容器内将两步合并成一个 Triton kernel，保留已有的状态写回路径。候选在每次 prefill 中执行融合 kernel 30 次，设备时间合计约 4.5 ms。全步的通用索引读取由 45 次降到 15 次，写入由 31 次降到 1 次。
- **Decode**。8 个原版 decode 步的标记时长中位数约 605 ms，设备 kernel 忙时并集约 32 ms，每步关联到 5342 次 kernel 启动。第一条 decode trace 的首个 decode 步中，提交线程有 5365 条 runtime API 事件，API 内时间并集约 22.5 ms，相邻 API 间隙中位数 100 微秒，最大约 0.75 ms。数据支持优先检查大量小算子的提交与派发开销。API 外时间还可包括未采集的运行时工作，仅凭此 trace 无法将它全部归给 Python。未激活采集的原版控制请求里，服务端 prefill 约 732–733 ms，decode 约 572–573 ms/token。
- **正确性**。融合与 CPU 参考在 24 组组合上逐元素一致，包括 FP32/BF16、32/64 位索引、无历史和有历史状态、混合掩码、重复有效行和负索引。整模型比较仍有 3/8 请求的输出不完全一致，原版恢复组同样有 3/8 不一致。不能将差异直接归因于补丁，也不能据此确认质量等价。下一次验收应在相同输入及强制相同 token 前缀下对齐实际 GDN 中间状态和 logits，并测更长提示及分块续写。

## 资源和专家参与

设备映射为 /dev/xpu1，对应宿主机 xpu-smi 的 3 号 P800，96 GiB；容器内逻辑设备为 0。原有 0 号卡服务持续运行。模型采用 BF16、TP1、eager、纯文本，关闭前缀缓存，vLLM 为 0.32.0+flagos。测试容器累计存续 32.4 分钟，约 0.54 卡时，包含最初取消的并发实验准备和空闲时间。

昆仑专家先参与并发方案规划，调整方向后评审了 trace 和验收判据。采集、算子实现与回测由 Codex 完成。两次 DeepSeek 任务的 Harness 事件合计报告 101125 个 totalTokens，含缓存相关用量。未采集 GPT 账单和人工计时，无法从本轮估算专家系统的独立投入产出。

## 复现与原始数据

在具有 lab-p800 管理别名的环境运行，确认同一 /dev/xpu1 在 xpu-smi 中的映射和空闲状态。脚本复用已有只读模型与插件挂载；测试容器名称应可用。将本目录的 .py 文件复制到空的结果目录，再按顺序执行以下命令，以保留已发布的原始记录。

~~~sh
python3 launch-profile.py
python3 collect_baseline.py
python3 experiment.py
python3 summary_profile.py .
~~~

- [整模型和 profile 汇总](summary.json)、[环境及模型配置哈希](provenance.json)、候选实现（原项目文件）、集成位置（原项目文件）
- [原版 Kineto trace 和请求记录](traces/)、[候选 Kineto trace 和请求记录](candidate-traces/)、[提交线程 API 间隙](decode-submit.json)
- [原版输出和延迟](original-quality.json)、[融合输出和延迟](candidate-quality.json)、[恢复原版输出和延迟](reversal-quality.json)、[张量对照](kernel-correctness.json)
- [容器运行时间](card-time.json)、[专家用量](expert-cost.json)、[DGX 对照方法](https://github.com/JingLong-AI/inference-performance-baselines/blob/main/runs/2026-11-19-dgx-unprofiled-warmup-prefill/README.md)
