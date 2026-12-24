# 加速卡对照

这些是独立的算子或其他模型实验，供比较优化方法。不能将下面的收益归入 AF3 CPU 基线。

- [海光 DCU BW1101](trials/hygon) 的 HIP 原型只写归一化输出，三次局部降幅在 7.50% 到 7.84% 之间。
- [GCU 对照](trials/gcu) 包含算子与框架入口回放。
- [昆仑 P800 FlagOS](reports/kunlun/p800/vllm-flagos/gdn-prefill) 保存原版、候选、恢复原版及八份压缩追踪。输出一致性未通过。追踪保留 CPU 算子、设备内核、运行时事件、关联编号及数字参数，移除了设备标识、文本参数和主机元数据。
- [分设备实验](night) 共 170 份 evidence.json 和对应评审，涵盖 810E、BI-V150、S60、C550、P800、BW1000、BW1100。核实具体实验时请先查看 correctness、limitations 及测量范围。另见 [后续探索](adaptive) 和 [方法记录](knowledge)。

原项目的第三方补丁、部署凭据及业务日志未随附。文档里对实现文件的引用仅用于标识当时的实验。
