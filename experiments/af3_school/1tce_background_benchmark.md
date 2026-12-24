# s2 上的 1TCE 后台性能实验

第一批检验独立随机流的五样本并行方案在相同 CPU 核数下的收益。用已有的 107 aa 1TCE 输入，在 5 核和 10 核下分别进行三轮配对对照，共 12 次推理。每个配对使用相同的 CPU affinity，串行工作线程数分别为 5、10，并行每个采样 worker 使用 1、2 个线程。第二轮反转运行顺序。CPU affinity 约束进程可运行的核心，共享节点上的其他任务仍可能影响计时。

脚本逐次检查输入版本、试验资源和输出。每次推理开始前要求相应物理核心及其 SMT 线程在五秒采样中至少有 60% 空闲、宿主可用内存至少 20 GiB、输出文件系统至少剩余 8 GiB。推理串行排队，每次超时 30 分钟，任务最多等待到启动后 24 小时再提交新推理。每轮校验五个 CIF、比较坐标和置信度排名，汇总各核数下的模型耗时、端到端耗时、CPU 时间和 RSS。

从 Codex 的 Windows 工作区运行以下命令，通过现有反向 SSH 入口上传脚本并在 `s2` 后台启动。校内直连时把 `-SshAlias s2` 加到命令结尾。

```powershell
& '/opt/thesis/experiments/af3_school/start_1tce_benchmark.ps1'
```

启动命令打印 PID 和控制器日志路径。日志第一行给出增量更新的 `*.summary.json` 路径。每次推理的日志、指标和结构仍分别写到 `~/bishe/logs/` 和 `~/bishe/outputs/`。检查时可在 `s2` 执行以下命令。

```bash
ls -lt ~/bishe/logs/1tce_benchmark_*.summary.json | head
```

如需停止，先通过 `ps -p PID -o pid,pgid,args` 核对启动时返回的 PID 和命令，随后用 `kill -TERM -- -PID` 停止任务进程组。进程结束后，可用同一个启动命令提交新一批实验，每批使用独立日志和输出名。
