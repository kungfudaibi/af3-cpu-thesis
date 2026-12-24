# 从实验得到的方法

每条记录限定在对应设备、运行时、算子和输入。独立复测记录附有原始配对计时与正确性对照。

初筛门槛为至少 8 对、逐对降幅中位数达到 5%、胜率达到 75%。这是工程调度默认值。

查看各厂商的下一步（原项目文件）

## 海光 BW1101 / DTK HIP gfx938 / fused residual RMSNorm · validated

Output stores per kernel: 4 x 8 bytes versus 2 x 16 bytes. 128 warmup launches per arm, alternating AB/BA over 24 HIP-event pairs of 256 launches each, repeated in three fresh processes.

有效配对 24 组，逐对耗时降幅中位数 7.6%，胜率 100%

Standalone HIP prototype, one shape. Framework dispatch and end-to-end inference remain unmeasured.

[原始数据与复现命令](bw1100/replay-923a800139780b86/record.json)

## ZIXIAOC200 / Triton GCU / DeepSeek-V4 fused Q-KV RMSNorm · validated

针对 BF16 Q/KV 分支分别使用 4096/512 归约宽度

有效配对 48 组，逐对耗时降幅中位数 70.6%，胜率 100%



[原始数据与复现命令](s60/replay-46d31fce370f6bf2/record.json)

## ZIXIAOC200 / Triton GCU / DeepSeek-V4 fused Q-KV RMSNorm · integrated

针对 BF16 Q/KV 分支分别使用 4096/512 归约宽度

有效配对 48 组，逐对耗时降幅中位数 70.4%，胜率 100%



[原始数据与复现命令](s60/wrapper-46d31fce370f6bf2/record.json)

燧原框架算子在其他输入形状下的复核（原项目文件）
