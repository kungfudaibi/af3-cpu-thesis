# 官方 JAX CPU 实验线

基线为官方 AF3 推理镜像 `researcher/af3-v305-cpu:78618da`（`v3.0.5`、JAX 0.10.2）。首轮用经过哈希校验的 2JO9 预计算输入，固定 seed、10 recycles、5 个样本、200 扩散步、CPU `0-9` 和 NUMA 0，Eigen 关闭。额外测量在独立容器完成。

## 全模型计时边界

| 阶段 | 官方入口 | 本轮字段 |
| --- | --- | --- |
| 预计算输入与特征准备 | `run_alphafold.predict_structure`、`featurise_input` | 官方 CLI 日志，另记录设备数组准备和模型对象内已加载权重的读取时间 |
| 特征嵌入与 trunk | `Model.__call__` 的 target 特征和 11 次 `Evoformer` 主干计算，包含模板嵌入、4 层 MSA stack 和 48 层 Pairformer | `trunk.*` |
| 扩散去噪 | `diffusion_head.sample`，5 样本向量化和 200 步 scan，每步包含原子编码器、24 层 token Transformer、原子解码器 | `diffusion.*` |
| 置信度 | `ConfidenceHead` 对各样本的估计，包含 4 层 Pairformer | `confidence.*` |
| Distogram | `DistogramHead` | `distogram.*` |
| 后处理、写盘 | 移回主机、结构提取和输出 | `results_to_host`、官方 CLI 日志、整段墙钟时间 |

`lower`、`compile_or_cache`、`execute` 独立计时。执行计时等 JAX 数组完成，并逐阶段写出优化后 HLO。分段调用使用相同的官方计算代码、Haiku 参数路径和跨阶段随机状态，每个阶段单独编译。整图基线仍调用官方 `Model`。整图与分段输出比较样本坐标、排序和刚体对齐 RMSD。分段可能改变 XLA 融合、数据保留和浮点顺序，因此分段耗时是诊断测量。把分段总执行时间与整图相比，再结合数值差异决定能否用它排序热点。

## 2JO9 首轮结果

| 分段执行 | 秒 | 分段总执行占比 |
| --- | ---: | ---: |
| Trunk | 63.729 | 28.64% |
| 扩散去噪 | 156.628 | 70.39% |
| 置信度 | 2.156 | 0.97% |
| Distogram | 0.006 | <0.01% |
| 合计 | 222.519 | 100% |

37 个有效 token 填充到 128 的编译桶。整图同步执行 220.808 秒，分段合计高 0.77%。两条路径各执行一次。5 个样本的导出坐标与排序均一致，6 个 CIF 仅有运行时间戳差别，置信度 JSON 与 ranking CSV 字节一致。次序、机器负载和编译桶泛化还需重复测试。

## 原始 XProf 证据的边界

旧 `1TCE` 记录中，CPU 算子事件在约前 65 秒（Eigen 开）或 31 秒（Eigen 关）就结束，但同步执行窗口分别为约 308 秒与 224 秒。两个早期 yNN fusion 映射到主干 Pairformer 的两条 pair attention 路径，值得沿着主干继续归因。旧记录对较晚执行时段覆盖不足，不能用它判定扩散阶段只耗时毫秒，或作为全模型算子排名。

对同两份优化后 HLO 和 2JO9 整图 HLO，`inspect_conditioning_hlo.py --counts <hlo>` 从 50 次迭代的 `while.2281` 追踪其循环体及被调用的计算。`pair_cond_initial_projection` 和 `single_cond_initial_projection` 均有入口 fusion，循环体调用图内均无对应标记。`noise_embedding_initial_projection` 的 8 条 HLO 指令标记均在该循环体调用图内，`pair_logits_projection` 的标记同时出现在入口和循环内。上述计数是 HLO 元数据覆盖，不能换算为动态调用数或时间。对于预计算扩散条件的改动，优先确认目标子图在优化后 HLO 仍留在循环内。

## 整图扩散短窗与 SwiGLU 移植试验

BW1100 第二次运行的 `jax-research-02/results/refined-windows.json` 汇总实际 trace 和同一次编译产物。两个短窗分别覆盖约 3.997 和 3.998 秒，导出 136,466 与 131,295 条记录。整图同步执行 223.375 秒，较首轮整图高 1.16%。两次整图的导出坐标与排序一致。

| HLO 来源 | +95 秒附近，事件时长合计 | +160 秒附近，事件时长合计 |
| --- | ---: | ---: |
| Token Transformer 注意力 | 1.378 秒 | 1.370 秒 |
| Token Transformer transition | 1.042 秒 | 1.023 秒 |
| Token Transformer 其他 | 1.251 秒 | 1.185 秒 |
| 原子编码器 Transformer | 0.813 秒 | 0.873 秒 |
| 原子解码器 Transformer | 0.808 秒 | 0.814 秒 |

事件时长会跨线程重叠，表中省略未解析和其他作用域。热事件 `ynn_fusion.127/.70/.89/.108` 的源标记来自 AV contraction。检查 `.127` 的计算体可见同一个 fusion 同时包含 QK 点积、缩放遮罩归一化和 AV 点积。该事件时长描述整个融合计算。

`gated_unit_probe.py` 把 xfold CPU 的 packed matmul、split、SiLU 和乘法写法移到 JAX，在原热点形状上与 Tokamax CPU fallback 对比。输入 f32 `[5,128,768]`，权重 f32 `[768,2,1536]`，随机生成，先预热再做 16 对交替测量，每臂每对同步执行 12 次。BW1100 结果保存在 `jax-research-glu-01/results`。两种写法逐元素一致，最大差 0，耗时中位数 3.08153 与 3.08233 ms，配对耗时比 1.00026。优化后 HLO 的计算体相同，都是将输入和权重 bitcast 为 `[640,768]`、`[768,3072]`，用同一形状的 yNN 点积和随后的 SiLU/门控点乘 fusion。该改写在此次微基准未观察到稳态加速。

下一项待验证的假设是让 Q/K/V 投影保持 head-major 布局，看看能否减少 `.127` 的三处 `transpose_copy_fusion` 输入。构造完整 QK、bias、mask、softmax、AV 和后继输出 projection 的试验，固定 f32 Q/K/V `[5,128,16,48]`、bias `[1,16,128,128]`、key mask `[128]` 与最终逻辑布局。先比对输出和编译后复制次数，再决定是否做配对计时。由于这些操作已经融合，单独改 AV 的结果不足以推断整模型收益。

## 查看结果和进入优化的条件

BW1100 的首轮目录为 `/data/researcher-af3-thesis-v305/jax-research-01/results`。`summary.json` 保存状态、分段和整图的测量、输出对照。两个运行目录保留 `run.log` 和 `*.optimized-hlo.txt`。

1. 先核对分段和整图的输出偏差及时间开销。两者偏差过大时，以整图为真实性能基线，只将分段视为提示。
2. 对整图用低干扰的多个时间窗或事件采集上限可核实的 trace，覆盖扩散循环中段和后段。沿同一个阶段核对 HLO 的算子来源、循环不变量和实际调用。后续以第二输入及跨编译桶输入检查热点稳定性。
3. 优化候选必须对应实测，保持输入、种子、权重、循环与采样设置。在独立补丁中做输出验证与固定核数的配对测试，保留失败和负结果。

`run_pair.py 2jo9 --window-reference /reference` 运行整图诊断。在同步执行开始后约 95 秒和 160 秒，各采 4 秒 runtime trace。分析脚本核对记录的时间跨度和 token Transformer 的 HLO 标记，再按源作用域统计。事件时长为各线程上的计时之和，可能重叠。融合事件归到 HLO 元数据中记录的作用域，可能包含其他模块的操作。

## 在 BW1100 重跑

在 Linux checkout 里保留本目录和上一级现有的 `run_v305_1tce.py`。服务器需要本地镜像 `researcher/af3-v305-cpu:78618da` 及资产目录中的 `inputs/37aa_2JO9.json`、`models/af3.bin.zst`、`ccd/components.cif`。启动脚本将权重、输入和 CCD 以只读方式挂载，先复制本次执行所用的代码，再启动独立容器。

```bash
bash launch.sh /data/researcher-af3-thesis-v305 03 2jo9
bash launch.sh /data/researcher-af3-thesis-v305 04 2jo9 /data/researcher-af3-thesis-v305/jax-research-03/results/baseline/output
```

第一条跑完且 `summary.json` 中的输出核验通过后启动第二条。整图、分阶段、短窗测量均使用同一镜像和输入。为运行保留的模型资产、输出和原始 trace 位于服务器运行目录。

独立重跑 SwiGLU 微基准时，在 Linux checkout 的本目录中执行以下命令。该任务仅生成随机张量。

```bash
out=/data/researcher-af3-thesis-v305/jax-research-glu-02
mkdir -m 700 "$out"
docker run --rm --init --network=none --cap-drop=ALL \
  --cpuset-cpus=0-9 --cpuset-mems=0 --memory=4g \
  --env XLA_FLAGS=--xla_cpu_multi_thread_eigen=false \
  --env OMP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env MKL_NUM_THREADS=1 \
  --mount "type=bind,src=$PWD/gated_unit_probe.py,dst=/probe/gated_unit_probe.py,readonly" \
  --mount "type=bind,src=$(realpath ../run_v305_1tce.py),dst=/probe/run_v305_1tce.py,readonly" \
  --mount "type=bind,src=$out,dst=/results" \
  --entrypoint /opt/af3-venv/bin/python researcher/af3-v305-cpu:78618da \
  -u /probe/gated_unit_probe.py /results
```
