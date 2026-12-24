"""Evidence-directed iteration. Agents can change programs and hypotheses, never gates."""
import time,json,math,statistics
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from design import estimate,valid,identity
from programs import OPS,LEAVES
from attribution import explain

ROLES={"math":"数值分析。按FP64误差、消去和结合顺序推断，保留原逐元素门槛。",
       "compiler":"编译器。分析向量化、库派发和循环重排，禁止无证据声称指令命中。",
       "memory":"体系结构。研究缓存、布局、内存放大及线程竞争。",
       "profile":"性能归因。检查代表性与外推偏差，优先证伪上一轮预测。"}
def diagnosis(reply):
    d=reply["diagnosis"]
    if "rows" in d:
        a,b=d["rows"]
        if a["calls"]!=b["calls"] or not a["calls"]:raise ValueError("coverage")
        return dict(**explain(d["rows"]),calls=a["calls"],original_op_s=a["op"],
            candidate_op_s=b["op"],measured_pct=100*a["op"]/a["wall"],matched_53=a["calls"]==1184)
    data=d["samples"]
    if len(data)!=12 or {(x["backend"],x["seed"],x["k"]) for x in data}!={(b,s,k) for b in ("onednn","simd","openblas") for s in (173,409) for k in (128,267)}:raise ValueError("incomplete fp64")
    return [dict(backend=x["backend"],seed=x["seed"],k=x["k"],gain=x["gain"],
                stock_rms=x["stock"]["rms"],rms=x["candidate"]["rms"],mismatch=x["mismatches"],
                closer=x["closer_on_mismatch"]) for x in data]

def coverage(study,hist):
    scores=estimate(study)
    for r in reversed(hist):
        diag=(r.get("outcome") or {}).get("diagnosis")
        if isinstance(diag,dict) and diag.get("matched_53"):
            scores["softmax"]["approx_wall_pct"]=diag["measured_pct"]
            break
    return scores

def summarize(r):
    reply=r["receipt"]
    result=r.get("outcome") or {}
    return dict(round=r["round"],program=r["spec"]["formula"],status=r["status"],
        gain=result.get("local_change"),predicted=result.get("estimated_wall_saving_pct"),
        full=[x["elapsed_s"] for x in reply.get("full",{}).get("rows",[])],
        max_abs=[x.get("max_abs") for x in reply.get("micro",{}).get("groups",[])],
        reason=r.get("reason"),hypothesis=r.get("hypothesis"),lesson=r.get("lesson"))

def cooldown(hist):
    recent=[r for r in hist if r["spec"]["mode"]=="compose"][-4:]
    # A failed implementation family must give way to another implementation.
    if len(recent)<2:return []
    def leaf(r):return r["spec"]["formula"].split()[-1]
    last=recent[-2:]
    if leaf(last[0])==leaf(last[1]) and all(r["status"]!="confirmed" for r in last):
        return [leaf(last[-1])]
    return []

def lessons(history):
    # Use observed results only. A fast mismatch never counts as a win.
    stats={}
    for r in history:
        if r["spec"]["mode"]!="compose":continue
        for token in r["spec"]["formula"].split():
            bucket=stats.setdefault(token,dict(tested=0,mismatch=0,passed_screen=0,confirmed=0))
            bucket["tested"]+=1
            bucket["mismatch"]+=int(r["status"]=="rejected_quality")
            bucket["passed_screen"]+=int(r["status"] in ("screen_only","confirmed","rejected_full"))
            bucket["confirmed"]+=int(r["status"]=="confirmed")
    return stats

def plan(study,hist,call,save):
    arm=study["arch"]=="aarch64"
    target="softmax" if arm else "gemm"
    probe="trace53" if arm else "fp64"
    archive=Path("lab/research")
    archive.mkdir(parents=True,exist_ok=True)
    now=time.time()
    if (archive/"retry").exists() and float((archive/"retry").read_text())>now:return
    history=[r for r in hist if r["spec"]["mode"] in ("audit","compose")]
    audit=next((r for r in history if r["spec"]["mode"]=="audit"),None)
    if audit and audit["status"]!="diagnosed":
        print("Diagnostic needs inspection",audit["id"])
        return
    used={r["spec"]["formula"] for r in history}
    facts=dict(arch=study["arch"],target=target,evidence=coverage(study,hist),
        diagnosis=audit["outcome"]["diagnosis"] if audit else None,
        runtime=json.loads(Path("lab/runtime.json").read_text()) if Path("lab/runtime.json").exists() else {},
        recent=[summarize(r) for r in ([x for x in hist if x["spec"]["target"]==target and x["spec"]["mode"] not in ("audit","compose") and (not arm or x["round"]==53)][:4]+history[-5:])],
        used=sorted(used)[-80:],ops=OPS[target],leaves=LEAVES[target])
    if arm:facts["case53"]=dict(stock_s=7348.317,candidate_s=7389.921,local=.434205,predicted=.0732096,calls=1184)
    blocked=cooldown(history)
    facts["blocked_leaves"]=blocked
    facts["empirical_counts"]=lessons(history)
    facts["extension_backlog"]=[str(a.get("response",{}).get("extension",""))[:320]
        for r in history[-2:] for a in r.get("agents",[]) if a.get("response",{}).get("extension")]
    recent_attempts=sorted(archive.glob("*.json"))[-3:]
    facts["recent_declines"]=[str(x.get("response",{}).get("program"))[:100]
        for p in recent_attempts for past in [json.loads(p.read_text())] if not past["choice"] for x in past["agents"]]
    facts["transform_semantics"]="rows=4096,cols=128,pack=contiguous both,transpose=(B^T @ A^T)^T,residual=double recalc abs(out)<1"

    if arm:facts["case53"].update(micro_mib=18.21875,actual_output_mib=3023.61,sampled_calls=1)
    def spec(word):
        if not isinstance(word,str) or not word.strip() or word.split()[-1] in blocked:raise ValueError("cooldown")
        return valid(dict(target=target,mode="audit" if not audit else "compose",threads=8,block=1,formula=word))
    prompt="""仅研究固定 CPU FP32 基准。独立提出可证伪假设，不猜测结果。只返回JSON对象，字段 hypothesis, prediction, falsifier, program, extension。extension是超出当前指令集的具体新算法。program是未试过的空格分隔字符串，1至5个不重复ops加一个leaf，左外右内。rows分行，cols分列，pack连续化，transpose交换转置，k32/k64分段双精度累加，residual对小值高精度重算且紧邻leaf，wide双精度只配aten/stable/logsumexp，四种精度策略互斥。flatten展平，center减最大值，renorm再归一。严格使用当前target所列ops与leaves，禁止blocked_leaves，禁止调整线程数或门槛。依据empirical_counts及上轮反例修订自己的策略，尝试将extension_backlog中的新算法分解为可执行子实验，避免recent_declines。gain是比例，负值为变慢。错误的数值结果不能转化为速度收益。"""
    def ask(k):return call(k,prompt+ROLES[k],facts)
    with ThreadPoolExecutor(max_workers=4) as pool:agents=list(pool.map(ask,ROLES))
    def response(a):return a.get("response",{})
    options={}
    for a in agents:
        x=response(a)
        try:
            if not audit:continue
            word=x["program"]
            if not all(isinstance(x.get(k),str) and x[k].strip() for k in ("hypothesis","prediction","falsifier","program")):continue
            if word in used:continue
            options[word]=spec(word)
        except (ValueError,KeyError,TypeError):continue
    choice=None
    chosen_by="probe"
    if audit:
        # Generate counterfactuals from previous programs, require reviewer approval.
        mutations=[]
        for r in reversed(history[-6:]):
            parent=r["spec"]["formula"].split()
            if r["spec"]["mode"]!="compose":continue
            for op in OPS[target]:
                trial=([op]+parent if op not in parent else [v for v in parent if v!=op])
                child=" ".join(trial)
                if child in used or child in options:continue
                try:spec(child)
                except ValueError:continue
                mutations.append(dict(parent=r["round"],program=child))
        facts["untried_mutations"]=mutations[:18]
        chosen_by="review"
        review=call("review","独立验证者。检查预测与实测偏差，说明上一轮假设如何修正。从可执行options、untried_mutations选择有新证据的方案，或写新合法program。只返回JSON含 program, hypothesis, prediction, lesson, falsifier。"+prompt.split("extension。")[-1],
                    dict(facts=facts,proposals=agents,options=list(options)))
        agents.append(review)
        x=response(review)
        try:
            if x.get("program") not in used and x.get("hypothesis") and x.get("falsifier"):choice=spec(x["program"])
        except (KeyError,ValueError,TypeError):pass
        if not choice and options:
            # Prefer least failed outer transform among independently valid proposals.
            def cost(word):
                return sum(r["status"]!="confirmed" and r["spec"]["formula"].split()[0]==word.split()[0] for r in history[-10:])
            chosen_by='expert_after_review_failure'
            choice=options[min(options,key=cost)]
            x=next(response(a) for a in agents if response(a).get("program")==choice["formula"])
        lesson=response(review).get("lesson")
        if choice and choice["formula"] not in options and not x.get("prediction"):
            x["prediction"]="待实测，复核者未提供独立的定量预测"
    else:
        choice=spec(probe)
        x=dict(hypothesis="按调用分解第53轮外推差额" if arm else "双种子对照FP64并配对计时，区分库间差异与真实误差")
        lesson=None
    save(archive/("%d.json"%time.time_ns()),dict(agents=agents,history=facts["recent"],choice=choice))
    if not choice:
        (archive/"retry").write_text(str(time.time()+1800))
        print("No original valid program. Research retry in 30 min")
        return
    return dict(id=identity(choice),spec=choice,chosen_by=chosen_by,agents=agents,source="independent" if audit else "diagnostic",
        facts=facts,study=study["after"],arch=study["arch"],created=now,lesson=lesson,
        hypothesis=x.get("hypothesis"),falsifier=x.get("falsifier"),prediction=x.get("prediction"))
