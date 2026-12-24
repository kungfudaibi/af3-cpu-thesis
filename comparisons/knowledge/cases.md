# 实测案例索引

| 状态与平台 | 经验 | 验证范围 |
|---|---|---|
| 已复现 · 海光 BW1101 / DTK HIP | 一个写回优化要同时核对正确基线和生成指令。将四条 8 B 写回并为两条 16 B，FP16 1×4096 原型在三个进程中的中位耗时下降约 7.50%–7.84%。 | 完整 AITER residual 写回及端到端影响待测。[代码、反汇编、复测](../trials/hygon/README.md) |
| 已复现 · 紫霄 ZIXIAOC200 / vLLM FlagOS | 两条不同宽度的 Q/KV 归约分支应独立选宽度，并分别测设备核和已安装框架真实入口。 | 已测 BF16 宽度 3072/512；框架入口含输出分配。[设备实验](../trials/gcu/README.md) · [框架入口数据](../trials/gcu/framework-replay-8.json) |
| 已复现 · 昆仑 P800 / XRE | 先测拷贝批量大小和调用次数。1 MiB 工作负载由 16 次调用合为 4 次，16 组交替对照的中位数从 263.33 降至 134.46 µs，字节完整性通过。 | 该拷贝路径的收益，模型端效果待测。[拷贝对照](../reports/kunlun/p800/xre/grouped-copy/) |
| 单次探索 · 昆仑 P800 / vLLM FlagOS | 做模型级干预时保留回退对照。GDN prefill 融合在记录的单卡小请求上将 TTFT 中位数从 737.1 降至 596.9 ms，撤掉改动后回到 733.4 ms。 | 算子 24 组一致，模型输出语义仍需验证。[完整案例及 trace](../reports/kunlun/p800/vllm-flagos/gdn-prefill/) |
| 单次探索 · 海光 BW1100 / AF3 CPU | 先确认编译器是否已经完成优化。显式 SwiGLU 打包与原 JAX 路径生成相同 HLO；PyTorch FP32 预打包的两种形状局部耗时下降约 43%–48%，端到端收益仍需重复对照。 | 两边原生 padding 不同，正式横向对照需要重新配平核心与背景负载。[双实现记录](../../experiments/research/dual-implementation/) |
