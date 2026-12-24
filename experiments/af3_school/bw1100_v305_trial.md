# AlphaFold 3 v3.0.5 CPU 实验

官方 fork 位于 [kungfudaibi/alphafold3](https://github.com/kungfudaibi/alphafold3)。首次试验固定官方发布版 `v3.0.5` 和提交 `78618da18df7caddc017e3f1ddfb7f876e8c764c`，使用公开的 1TCE 候选输入。Docker 在 `lab-bw1100` 绑定 NUMA 0 的 10 个物理核心，内存上限 32 GiB。

 DeepSeek V4.1 Flash 和 GLM 5.3 分别提出首轮实验建议。两份建议都要求分开测编译冷启动与热缓存，并在固定 CPU 核的条件下比较 XLA CPU Eigen 线程配置。执行脚本安排 `5/10` 核和 Eigen 开关四种配置，各运行一次冷缓存和三次热缓存，总计 16 次。热缓存首轮以磁盘存在编译缓存文件为启动条件，缓存目录独立于其他配置。每次保存端到端耗时、模型阶段耗时、特征构造耗时、CPU 时间、峰值 RSS、缓存文件数，并检查五个样本的坐标和排名分数相对首轮的差异。

在 Windows 终端查询远程状态。

```powershell
ssh lab-bw1100 'cd /data/researcher-af3-thesis-v305; tail -c 2500 launch-verified.log; docker ps -a --filter name=researcher-af3-1tce; find results -maxdepth 2 -name summary.json -print'
```

挂载给容器的输入和权重都是只读的，运行期容器没有联网。每轮启动前采样相应核心及其 SMT 线程，要求最低空闲率达到 60% 且宿主可用内存至少 20 GiB。构建与下载由后台进程推进，镜像和输入校验成功后才会进入推理。`results/<容器名>/summary.json` 每次试验完成后刷新。

Windows 后台复核程序读取最终汇总后，只向模型服务提交性能指标和数值偏差统计。DeepSeek 和 GLM 各生成一份复核，写入工作区 `tmp/af3-v305-review-*.json`。远程推理可独立于 Windows 运行，模型复核依赖 Windows 保持在线。

首个容器为 `researcher-af3-1tce-20261119-133552`。容器内已验证 JAX 0.10.2 的 CPU 后端和化学组分字典构建。合成矩阵烟测覆盖了四种核数和 Eigen 配置，每种都生成了编译缓存，冷、热两次输出哈希一致。

## 自主研究试运行

BW1100 上的 `researcher-af3-autonomy.service` 执行三轮以内的 CPU 研究。它先测量 1TCE 两组热缓存配对，再根据两份 DeepSeek 专项回执选择冷缓存编译诊断或 5 核复测。回执超时后按已登记的规则选择。第三轮在预算和输入就绪时对 2JO9 做两组冷缓存配对。总预算为 12 次推理尝试，含失败。按轮验收的原始记录和汇总保留在服务器上。

```powershell
ssh lab-bw1100 'cat /data/researcher-af3-thesis-v305/autonomy/status.json'
ssh lab-bw1100 'journalctl -u researcher-af3-autonomy.service -n 30 --no-pager'
```

现有 Windows 模型中转领取两个专项回执请求。独立的 Windows 归档进程在用户登录时运行，将已验收汇总写入[私有研究分支](https://github.com/kungfudaibi/accelerator-inference-optimization-reports/tree/research/af3-cpu-pilot/research/af3-cpu)。服务器测量继续由 systemd 推进，集成模型复核与 Git 归档需要 Windows 中转在线。

### 官方 JAX 模型阶段诊断

第二次采集尝试用 `jit_apply_fn` 过滤器，并从已编译执行对象另存优化后 HLO。固定 10 核，在隔离容器上各采集一次 1TCE 的 Eigen 开关配置。单独记录编译准备和同步执行时间。CPU trace 的算子名与优化 HLO 的作用域配对，阶段统计给出归因覆盖率。事件时长可能嵌套或并行，汇总时长不能当作各模块的独占墙钟时间。

```powershell
ssh lab-bw1100 'cat /data/researcher-af3-thesis-v305/stage-profile/results-2/summary.json'
ssh lab-bw1100 'cat /data/researcher-af3-thesis-v305/stage-profile/results-2/phase-events.json'
```

主任务两侧的诊断产物通过检查后，现有模型中转会收到两个专项分析请求。原始 HLO 与 XProf trace 留在服务器。

### 1TCE trace 覆盖复核

两侧独立执行窗口分别为 307.607 秒和 224.338 秒。包含 `hlo_op` 的事件分别只到相对起点的 64.734 秒和 30.911 秒，后续约 243 秒和 193 秒缺少这类事件。事件按名称匹配的比例不能替代执行时间覆盖率。这份 trace 不支持完整的扩散与主干相对耗时比较。

在已捕获段，优化 HLO 将 `ynn_fusion.181` 和 `ynn_fusion.170` 分别指向主干 Pairformer 的 `pair_attention1` 与 `pair_attention2`。两项在 Eigen 开启一侧的已捕获事件各累计约 15.59 秒，关闭一侧各累计约 1.64 秒。执行事件数量及覆盖窗口有差异，累计量只能用于确定后续调查对象。

复核产物在 BW1100 的 `/data/researcher-af3-thesis-v305/dual-research/eigen-{true,false}-trace-windows.json`。新版汇总脚本同时报告最后一个 HLO 事件的时间位置与缺失的尾部长度。双实现实验口径见[论文研究方案](../research/dual-implementation/README.md)。
