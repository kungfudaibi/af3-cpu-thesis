"""Evidence retrieval and lowering of planner-authored attention programs."""
import json
from native_kernel import parse

MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1214"
LIBRARY=[
    ("flash attention copy cat bandwidth pack", "https://arxiv.org/abs/2205.14135",
     "IO-aware tiling. Account for copying and temporary scores. GPU results do not establish CPU speedups."),
    ("parallel threads core native", "https://arxiv.org/abs/2307.08691",
     "Vary task partition across query rows and heads. Measure scheduling overhead on CPU."),
    ("flash attention kernel query pack", "https://github.com/pytorch/pytorch/blob/v2.11.0/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp#L363",
     "ATen already tiles Q and KV internally. Outer chunks can multiply dispatch and concatenation costs."),
]


def retrieve(diag):
    prev=diag.get("previous") or {}
    tokens=str(diag["hotspot"]).lower()+" "+str(prev).lower()
    def score(item):
        return sum(word in tokens for word in item[0].split())
    return [dict(url=url, note=note) for _,url,note in sorted(LIBRARY,key=score,reverse=True)[:2]]


def design(plan, records):
    from search_loop import diagnose, feedback
    from recipes import BASE
    # Periodically open a new native branch. Stop spending cycles on consistently slow kernels.
    native=[r for r in records if r["decision"]["axis"]=="native"]
    if not records or records[-1]["decision"]["outcome"]=="screen_pass":
        return None
    if native and records[-1]["decision"]["axis"]=="native" and plan:
        return None
    if len(records)<4 or len(native)>=12:
        return None
    tried={r["key"] for r in records}
    for n in (128,384,583):
        prev=[r for r in native if r["decision"]["length"]==n]
        if len(prev)>=4 or any(r["decision"]["outcome"]=="confirmed" for r in prev):
            continue
        if len(prev)>=2 and all(r["decision"].get("holdout",{}).get("gain_pct",-100)<-25 for r in prev):
            continue
        choices=[f"{n}-{BASE}-k{tile}.{order}.{norm}.{sched}-0"
                 for tile in (8,16,32,4,64,2,1) for order in (0,1) for norm in (0,1)
                 for sched in (0,1)]
        key=next(k for k in choices if k not in tried)
        return dict(key=key,source="native_rule",hypothesis="行内融合 QK、softmax 和 PV，验证 SIMD 与任务切分开销")
    return None


def author(plan, records):
    from planner_api import MaaSClient
    from search_loop import feedback
    diag=plan["diagnosis"]
    n=diag["length"]
    evidence=dict(diagnosis=diag,research=plan["research"],
                  prior_native=[feedback(r) for r in records if r["decision"]["axis"]=="native"][-4:])
    prompt="""设计CPU FP32 SDPA C++融合算子，用受限IR编写程序。输入64批4头D32，非连续布局，广播偏置。
返回JSON {"program":"k8.0.1.0","hypothesis":"热点证据、程序设计、预测和证伪条件"}。
k后的整数指定每任务查询行数1/2/4/8/16/32/64。后三个指令各取0或1，第1位0=batch外循环 1=head外循环，第2位0=输出端归一化 1=softmax权重预归一化，第3位0=OpenMP静态 1=动态调度。编译器自动生成向量化点积及PV。
仅修改一个完整算子，不能改测试条件。避免本长度重复程序。区分实测和理论，不能推断缺失的硬件计数器。"""
    try:
        client=MaaSClient(read_timeout=40)
        raw=client._call_once(MODEL,[dict(role="system",content=prompt),
            dict(role="user",content=json.dumps(evidence))],.25,650,
            extra_body={"chat_template_kwargs":{"enable_thinking":False}})
        obj=json.loads(raw.strip().removeprefix("```json").removesuffix("```"))
        code=obj["program"]
        parse(code)
        key=f"{n}-8.0.0.0-{code}-0"
        if key in {r["key"] for r in records} or not isinstance(obj["hypothesis"],str) or not obj["hypothesis"].strip():
            raise ValueError("invalid or repeated program")
        plan.update(key=key,source="native_planner",model=MODEL,hypothesis=obj["hypothesis"][:600])
    except Exception as exc:
        plan["fallback"]=type(exc).__name__

