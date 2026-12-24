"""One private MaaS council per node, with deterministic eligibility and evidence checks."""
import base64,json,time,statistics,math,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from design import eligible,candidates,identity,valid,estimate,FORM
from evidence import save_json
from model_queue import PREFIX
MODEL="deepseek-ai/DeepSeek-V4.1-Flash-1214"
D=Path("lab")
P=D/"job.json"
IN=D/"reply.json"

def read(p):return json.loads(p.read_text())
def call(role,prompt,facts):
    from planner_api import MaaSClient
    try:
        text=MaaSClient(read_timeout=22)._call_once(MODEL,[dict(role="system",content=prompt),
            dict(role="user",content=json.dumps(facts,ensure_ascii=False))],.22,850,
            extra_body={"chat_template_kwargs":{"enable_thinking":False}})
        data=json.loads(text.strip().removeprefix("```json").removesuffix("```").strip())
        if not isinstance(data,dict):raise ValueError()
        return dict(role=role,model=MODEL,response=data)
    except Exception as e:return dict(role=role,model=MODEL,error=type(e).__name__)

NOTES="""仅研究CPU FP32运行时性能，选择allowed里一个新实验。禁止再调合成SDPA。区分估计、局部样本和实测整模型。
优先查未试的矩阵后端，区分算子峰值与端到端收益。另返回 pick，填入 menu 中推荐的一个候选编号。给出可证伪假设。不可虚构PMU数据。输出单个JSON {"target":"...","reason":"中文分析","prediction":"可测结果及否决标准"}。"""
AUTHOR="""你是CPU性能研究负责人兼编译器前端。根据两位专家和现场数据独立选择一项未做过的研究，综合预计整模型省时、峰值RSS、精度风险与实验成本。不能选择allowed之外的方向，不重复recent。仅返回JSON
{"hypothesis":"中文证据和可证伪预测","spec":{"target":"softmax","formula":"x exp","mode":"reuse","threads":8,"block":16}}。
写出与目标FP32数学等价的后缀表达式，可组合 x 0 1 exp neg tanh abs + - * /，至多22个词。softmax输入x已减行最大值，你写指数权重，后端提供稳定归一化，mode=reuse或recompute。sigmoid、silu写完整激活公式，mode=static或dynamic。以上threads仅4/6/8，block仅1/4/16/64。layout表示批量矩阵乘的转置视图与连续化改写，formula=none，mode为view/left/right/both，threads=8，block=1。海光的gemm用于条件计算中线性投影，bmm用于注意力批矩阵乘法，mode可为onednn、openblas、simd，formula固定none、block固定1，onednn只允许8线程。未证实精度的后端必须通过原门槛。只可使用allowed内目标，禁止重复used里的程序。优先直接返回 {"pick":"menu中的编号","hypothesis":"推理与证伪条件"}，也可写新的合规spec。不返回命令或源码。"""

def choose(study,history,legacy):
    used={r["id"] for r in history}
    scores=estimate(study)
    allowed=[k for k in eligible(history) if any(identity(p) not in used for p in candidates(k))]
    if study["arch"]!="x86_64":
        allowed=[k for k in allowed if k not in ("gemm","bmm")]
    if not allowed:return None
    allowed.sort(key=lambda k:-(scores[k]["approx_wall_pct"] or 0)/(1+sum(r["spec"]["target"]==k for r in history)))
    hw=study["hardware"]
    # New matrix families get a first screen ahead of more pointwise trials.
    fresh=[k for k in ("gemm","bmm") if k in allowed and not any(r["spec"]["target"]==k for r in history)]
    if fresh and study["arch"]=="x86_64":allowed=fresh
    menu={}
    for k in allowed:
        free=[v for v in candidates(k) if identity(v) not in used]
        if k in ("gemm","bmm"):
            free.sort(key=lambda v:(v["threads"]!=8,v["mode"]!="simd"))
        for v in free[:6]:menu[str(len(menu)+1)]=v
    facts=dict(allowed=allowed,arch=study["arch"],torch=hw["torch"],hardware=hw["curve"],
        units="threads / GFLOPS FP32 / GBps logical copy",ridge=study["plan"]["ridge_flops_per_byte"],
        time_s=study["baseline"]["elapsed_s"],rss_gib=study["plan"]["baseline_rss_gib"],limit=study["plan"]["limit_gib"],
        evidence=scores,menu=menu,used=[r["spec"] for r in history if r["spec"]["target"] in allowed],
        runtime=read(D/"runtime.json") if (D/"runtime.json").exists() else {},
        micro_gate="both groups >=2%, 10/12 wins, weighted benefit >=2%, same precision",
        samples={k:v[:5] for k,v in study["profile"]["samples"].items() if isinstance(v,list)},
        rejected_or_tested=study["plan"]["ranking"],legacy_sdpa_trials=legacy,examples=FORM,
        recent=[dict(spec=r["spec"],status=r["status"],result=r.get("outcome"),compiler=r.get("compiler"),
                     reason=r.get("reason")) for r in history[-6:]])
    if history and history[-1].get("receipt",{}).get("investigation"):
        facts["runtime"]["in_situ_replay"]=history[-1]["receipt"]["investigation"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(call,"math","你是数学与数值稳定性专家。分析代数重排、归约误差与Amdahl收益上限，说明估算假设和边界测试。"+NOTES,facts),
              pool.submit(call,"compiler","你是编译器专家。结合本机向量指令证据、生成报告、步长和缓存行为提出代码变换。缺少汇编时先提出假设。"+NOTES,facts)]
        advice=[j.result() for j in jobs]
    def pick(data):
        if "pick" in data:
            key=str(data["pick"]).strip()
            if key not in menu:raise ValueError("not_in_menu")
            return valid(menu[key])
        return valid(data["spec"])
    errors=[]
    prompts=[AUTHOR,"请修正上一轮错误。只回答一个JSON，使用menu现存的编号pick以及非空的hypothesis，不再生成spec。"]
    chosen=None
    for i,prompt in enumerate(prompts):
        a=call("author" if i==0 else "revision",prompt,dict(**facts,experts=advice,errors=errors))
        advice.append(a)
        try:
            if a.get("error"):raise ValueError(a["error"])
            data=a["response"]
            candidate=pick(data)
            if candidate["target"] not in allowed:raise ValueError("blocked")
            if identity(candidate) in used:raise ValueError("duplicate")
            if not isinstance(data.get("hypothesis"),str) or not data["hypothesis"].strip():raise ValueError("missing reason")
            chosen=candidate
            source="author" if i==0 else "revised"
            break
        except (KeyError,TypeError,ValueError,AttributeError) as exc:errors.append(str(exc)[:70])
    if chosen is None:
        for expert in advice[:2]:
            data=expert.get("response",{})
            if str(data.get("pick")) in menu and data.get("reason"):
                chosen=pick(data)
                source="expert_pick"
                break
    if chosen is None:
        votes=[a.get("response",{}).get("target") for a in advice[:2]]
        chosen=max(menu.values(),key=lambda v:votes.count(v["target"]))
        source="fallback"
    return dict(id=identity(chosen),spec=chosen,source=source,agents=advice,facts=facts,repair_errors=errors,
                study=study["after"],arch=study["arch"],created=time.time())

def screen(receipt):
    groups=receipt["micro"]["groups"]
    if len(groups)!=2 or [g["seed"] for g in groups]!=[173,409]:raise ValueError("holdout")
    rates=[]
    for g in groups:
        pairs=g["pairs"]
        if len(pairs)!=12 or any(len(x)!=2 or not all(math.isfinite(v) and v>0 for v in x) for x in pairs):
            raise ValueError("timings")
        rates.append(statistics.median(1-b/a for a,b in pairs))
        if sum(b<a for a,b in pairs)<10 or not g["quality"]:return False,rates
    return min(rates)>=.02,rates

def audit_full(full,key):
    if not full.get("verified") or not full.get("verdict",{}).get("both_pass"):return False
    rows=full.get("rows",[])
    short=full.get("short",{})
    if not (short.get("verified") and short.get("program")==key and short.get("calls",0)>0):return False
    if [r.get("program") for r in rows]!=["stock",key,key,"stock"]:return False
    if not all(r.get("verified") and r.get("torch")==short.get("torch") for r in rows):return False
    if not all(r.get("calls",0)>0 for r in rows[1:3]):return False
    if not all(math.isfinite(r[k]) and r[k]>0 for r in rows for k in ("elapsed_s","peak_rss_kib")):return False
    ratios=[(b["elapsed_s"]/a["elapsed_s"],b["peak_rss_kib"]/a["peak_rss_kib"]) for a,b in (rows[:2],rows[2:][::-1])]
    return all(t<=.98 and m<=1.02 for t,m in ratios) or all(t<=1.02 and m<=.90 for t,m in ratios)

def finish(job,reply,study):
    if reply["id"]!=job["id"] or reply["arch"]!=job["arch"] or reply["study"]!=job["study"]:
        raise ValueError("wrong host or task")
    if reply["status"] not in ("done","failed"):return False
    row=dict(job,status="failed",receipt=reply,compiler=reply.get("compiler"),reason=reply.get("error"))
    if reply["status"]=="done" and job["spec"]["mode"]=="audit":
        from iteration import diagnosis
        row.update(status="diagnosed",outcome=dict(diagnosis=diagnosis(reply)))
    elif reply["status"]=="done":
        passed,rates=screen(reply)
        if job["spec"]["mode"]=="compose" and job["arch"]=="aarch64" and passed:
            rates=[min(rate,*(statistics.median(1-b/a for a,b in path) for path in g["by_path"]))
                   for rate,g in zip(rates,reply["micro"]["groups"])]
            passed=min(rates)>=.02
        coverage=job["facts"]["evidence"][job["spec"]["target"]]["approx_wall_pct"]
        forecast=min(rates)*coverage if coverage!=None else None
        row.update(outcome=dict(local_change=rates,estimated_wall_saving_pct=forecast),status="rejected")
        if not all(g["quality"] for g in reply["micro"]["groups"]):
            row.update(status="rejected_quality",reason="FP32 mismatch; timings not eligible")
        threshold=2 if reply["micro"].get("version")==2 else 1
        if passed and forecast is not None and forecast>=threshold:
            row["status"]="screen_only"
            if "full" in reply:
                full=reply["full"]
                row["outcome"]["full"]=full.get("verdict",{})
                row["status"]="confirmed" if audit_full(full,job["id"]) else "rejected_full"
    if reply.get("stop_reason") or reply.get("error")=="memory pressure":
        row["status"]="resource_guard"
    if reply.get("status")=="failed" and ("AssertionError" in reply.get("trace","") or "not close" in reply.get("trace","")):
        row.update(status="rejected_quality",reason=reply["trace"][-300:])
    target=D/("round-%05d.json"%job["round"])
    save_json(target,row)
    print(row["id"],row["spec"]["target"],row["status"],flush=True)
    return True

def tick(arch,study,remote=None):
    if Path("STOP").exists() or not study or study["phase"]!="complete" or study["arch"]!=arch:return
    D.mkdir(exist_ok=True)
    if P.exists():
        job=read(P)
        target=D/("round-%05d.json"%job["round"])
        if not target.exists():
            if remote:
                token=base64.urlsafe_b64encode(json.dumps(job["wire"]).encode()).decode()
                r=remote(PREFIX+"lab "+token)
                if r.returncode==75:return
                if r.returncode:raise RuntimeError("lab transport")
                reply=json.loads(r.stdout)
                save_json(D/"status.json",reply)
            elif IN.exists():reply=read(IN)
            else:return
            if not finish(job,reply,study):return
        IN.unlink(missing_ok=True)
        P.unlink()
    hist=[read(p) for p in sorted(D.glob("round-*.json"))]
    if len(hist)>=3 and all(r["status"]=="failed" for r in hist[-3:]):
        print("Three infrastructure failures, inspect lab receipts")
        return
    if Path("lab/rsi.enabled").exists():
        from iteration import plan as research_plan
        plan=research_plan(study,hist,call,save_json)
        if not plan:return
    else:plan=choose(study,hist,len(list(Path("explore").glob("round-*.json"))))
    if not plan:print("No untried bounded designs");return
    plan["round"]=len(hist)+1
    plan["wire"]={k:plan[k] for k in ("id","study","spec","arch")}
    save_json(P,plan)
    print("queued",plan["spec"]["target"],plan["id"],plan["source"],flush=True)
    if remote and not Path("STOP").exists():
        token=base64.urlsafe_b64encode(json.dumps(plan["wire"]).encode()).decode()
        r=remote(PREFIX+"lab "+token)
        if r.returncode==0:save_json(D/"status.json",json.loads(r.stdout))

