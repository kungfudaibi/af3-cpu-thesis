# 自动优化系统

scnet 和 kunpeng 是两个独立的 Linux 控制器。各自从本机的 study.json 和已结束的 lab/round-*.json 读取事实。现有归档位于 results 目录，不会自动触发新实验。history 保存更早的 grid、study 和 daily 控制逻辑，其路径和接口属于历史版本。

## 从证据追到代码

1. 先读 [规划器](scnet/iteration.py) 与 [回执判定](scnet/council.py)。数学、编译器、内存和性能专家分别提案，复核者读到方案后再选择。四个角色使用同一模型，意见可能相关。超时、候选不可执行和重复提案均可在回执中查到。
2. [程序语法与实现](worker/lab/programs.py) 限制可组合的操作和后端。系统从上一轮反例、成功与失败计数、未试的变换中修正策略。超出指令集的想法只进入研究记录，模型不能直接执行任意命令、修改阈值或更新自身权重。
3. [计算节点](worker/lab/node_lab.py) 按任务 ID 对账，使用文件锁、CPU 选择和内存保护。两个种子各测 12 对。每组至少 10 胜且耗时降幅中位数达到 2%，当前版本还要求预估整模型收益达到 2%。早期版本使用过不同预筛门槛。
4. 先验证短输入，再用原版、候选、候选、原版顺序测长输入。各对耗时下降至少 2% 且峰值 RSS 增加不超过 2%，或各对 RSS 降低至少 10% 且耗时增加不超过 2%。首对失败会提前结束。CSV 中 first_pair_gain_pct 仅为首对对比，只有 confirmed 表示两对都合格。
5. [精度分析](worker/lab/audit64.py) 与 [第 53 轮归因代码](worker/lab/trace53.py) 用于诊断。kunpeng-overlay 中的两个文件是拟部署的 ARM 版本，原机停用前没有执行第 74 轮。

## 离线测试

在 Linux 使用 Python 3.11+，控制端编译测试需要 g++ 和 OpenMP，执行端的合成测试需要 PyTorch CPU。以下命令从仓库根目录分别运行，无需模型权重或联网调用模型。

```sh
(cd system/scnet && python3 -B -m unittest discover)
(cd system/kunpeng && python3 -B -m unittest discover)
(cd system/worker/lab && python3 -B -m unittest discover)
(cd system/worker/study && python3 -B -m unittest discover)
```

## 公开版与运行环境

这是实验源码快照，未附带作者的远程账户、SSH 密钥、专用桥接配置、私有模型客户端、模型参数、输入数据库、预测结构或容器镜像。公开适配器 planner_api.py 使用 AF3_CHAT_URL 指定完整的兼容 HTTPS 接口，AF3_CHAT_KEY 由运行环境提供，AF3_MODEL 可覆盖模型名。启用在线规划会把实验摘要发送至指定的服务。AF3_CPU_HOST 对应用户自己的 SSH 配置别名。默认通知仅打印到本地。

运行端参考目录为 thesis-cpu/xfold-env。scnet 下的 full_eval.py、instrument.py、build_scnet.sh 和 CPU 选择等模块与 worker/study、worker/lab 一起使用。ARM 构建差异见 worker/kunpeng/make_worker.py。需按本机配置路径、依赖和合法获得的模型资产。历史文档中的绝对路径和入口是实验记录，不能直接用于连接原主机。

[上游 AlphaFold 3](https://github.com/google-deepmind/alphafold3) 和各依赖保留原有许可及参数使用条款。保留上游署名的兼容文件包含 CPU 适配修改。
