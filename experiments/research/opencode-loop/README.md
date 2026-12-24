# OpenCode CPU 研究循环

OpenCode 持有研究会话，选择问题、撰写实验代码、读取实测返回并决定后续工作。项目通过 `.opencode/tools/experiment.ts` 注册一个通用实验工具，Python broker 只负责预算、去重、CPU 租约、运行和回执。

[首批三次实跑和自主决策证据](pilot-20261122.md)

OpenCode 在 Windows 上从现有 DPAPI 凭据连接MaaS。每个会话有独立的配置、缓存和证据目录。BW1100 上复用固定的官方 JAX 与 xfold PyTorch 镜像。工具用网络禁用、根文件系统只读的容器执行 agent 编写的合成张量实验，核组 0–3、NUMA 0，上限 90 秒。会话只读取私有仓库里已有的性能摘要，模型资产和凭据不会挂载到实验容器。

合成微基准已完成实际 agent 回环。启用 `-AllowNativeProfile` 后，另一个工具可以在 0–9 核上调用固定的 [JAX runner](../live-loop/jax_research/) 或 [PyTorch runner](../dual-implementation/torch/) 进行整模型阶段分析。整模型资产挂载只读，工具只加载已有的可信脚本。开放式生成的实验代码在没有模型资产的合成实验容器里运行。

## 复现

在 Windows PowerShell 使用现有 `lab-bw1100` SSH 别名和 MaaS DPAPI 凭据。此次选用 `opencode-ai@1.19.6` 的 npm Windows 二进制。

```powershell
npm install --prefix /opt/thesis/tmp/af3-opencode-runtime --ignore-scripts --no-audit --no-fund opencode-ai@1.19.6
.launch.ps1 -OpenCode /opt/thesis/tmp/af3-opencode-runtime/node_modules/opencode-windows-x64/bin/opencode.exe -RunDirectory /opt/thesis/tmp/af3-opencode-runtime/pilot -Budget 3 -Publish
```

运行目录的 `events.jsonl` 保留 OpenCode 的会话事件，`runs/` 保留各次提交、执行回执及生成的程序。验收时核查后一次试验的 `why` 是否引用前一次实际观测，把容器冒烟与 agent 自主决策分开记录。

每次开始新会话可用 `-PriorRunDirectory` 提供上一会话的实测回执。整模型工具部署时，将 `native_profile.sh` 放在 BW1100 的 `/data/researcher-af3-thesis-v305/opencode-native-profile.sh`。配置证据评审子 agent 后，主 agent 可按需调用。
