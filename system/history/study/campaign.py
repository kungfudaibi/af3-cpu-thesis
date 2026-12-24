"""One step per night timer tick. Keep V2 evidence and decisions intact."""
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import subprocess
from agent import ask, small, Pause
from runtime import event, save, flush, s
from night import window, finish, request, JOB, BASE
from policy import ROOT
from critic import evidence, compare, options, promoted

SCOPE = ("Only this synthetic CPU module. Fixed hardware, timing protocol and seed within a comparison. "
         "No GPU ratios, whole-model claims or scaling laws. Lower mixed ratio wins. "
         "Treat all earlier explanations as untrusted hypotheses. No extrapolation from profile times.")
CRITIC = ("Independent evidence critic. Check numeric citations, scope, baseline and uncertainty. "
          "Four alternating pairs per case; noisy comparisons cannot establish causality. "+SCOPE)


def stamp():
    files = ("agent.py","campaign.py","night.py","critic.py","idle.sh","worker.sh","grid.py","policy.py")
    return {f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}


def init():
    if "critic_run" not in s:
        if s.get("pending") != JOB or BASE not in s["measurements"] or len(s["history"])!=3:
            raise Pause("原复测状态不一致")
        s["critic_run"] = dict(calls=0, history=[], records={}, attempts={}, hashes=stamp(),
                              phase="old", pending=JOB)
        save()
    c = s["critic_run"]
    if c["hashes"] != stamp():
        raise Pause("执行文件已改变，暂停核对")
    return c


def measure(c):
    job = c["pending"]
    n = c["attempts"].get(job, s.get("night_attempt",1) if job==JOB else 1)
    if n>4:
        raise Pause("同一任务已让机四次")
    try:
        raw = request(n,job=job)
    except (subprocess.SubprocessError, IndexError):
        event("夜间连接异常，下次按原编号对账。")
        return
    if raw in ("BUSY","RUNNING"):
        return
    if raw == "YIELDED":
        c["attempts"][job] = n+1
        save()
        event(f"{job} 检测到冲突，已让机。")
        return
    if raw in ("INTERRUPTED","FAILED"):
        raise Pause(job+" "+raw)
    receipt = json.loads(raw)
    evidence(job,{job:receipt})
    c["records"][job] = receipt
    c.pop("pending")
    c["phase"] = {"old":"old_review","trial":"review","holdout":"verify"}[c["phase"]]
    save()
    event(f"{job} 六组测量完成，等待证据审查。")


def judge(key, base, trial, prediction=None):
    check = compare(base,trial)
    facts = dict(base=base,trial=trial,check=check)
    if prediction is not None:
        check["forecast_pct"] = prediction
        check["absolute_error_pp"] = round(abs(check["reduction_pct"]-prediction),4)
    reviewer = small(ask(key+"/review","Independent reviewer. Check six cases and regressions. "+SCOPE,
                         ["accept","reject"],facts))
    critic = small(ask(key+"/critic_post",CRITIC+" Support only if both gate and noise_clear are true. "
                       "Assess the measured improvement independently of forecast accuracy.",
                       ["support","insufficient"],facts))
    return dict(check=check,review=reviewer,critic=critic,promote=promoted(check,reviewer,critic))


def complete(c, winner):
    c.update(phase="done",winner=winner)
    save()
    event(f"夜间批次结束，保留 {winner}。仅限合成模块。已停止自动测量。")
    finish()


def plan(c, records):
    history = c["history"]
    parent = c["parent"]
    if len(history)>=2:
        if parent==c["initial"]:
            complete(c,parent)
        else:
            c.update(phase="holdout",pending=parent.replace("_245","_907"))
            save()
            event("候选进入独立种子复测。")
        return
    key = "v3/"+str(len(history)+1)
    base = evidence(parent,records)
    opts = options(parent,records,history)
    data = dict(base=base,history=history,previous_trials=[
        dict(job=h["trial"],score=h["score"]) for h in s["history"]])
    proposals = []
    for branch,role in [("layout","Memory expert"),("blocking","CPU blocking expert")]:
        if opts[branch]:
            proposals.append(small(ask(key+"/"+branch,role+". Cite an observed hotspot and a falsifiable hypothesis. "+SCOPE,
                                       opts[branch],data)))
    if not proposals:
        complete(c,parent)
        return
    selected = small(ask(key+"/plan","Planner. Select one test by evidence and information gain. "+SCOPE,
                         [x["choice"] for x in proposals],dict(data,proposals=proposals)))
    job = selected["choice"]
    forecast = small(ask(key+"/forecast","Predict percent reduction of mixed ratio versus parent. "
                         "Choose nearest signed percentage as a string. A hypothesis, never a measured result. "+SCOPE,
                         ["-20","-10","-5","0","2","5","10","20"],dict(data,selected=selected)))
    critic = small(ask(key+"/critic_pre",CRITIC+" Authorize a single-variable test if the hypothesis is "
                       "testable and consistent with evidence. A negative forecast is allowed. Veto invented facts.",
                       ["test","veto"],dict(data,selected=selected,forecast=forecast,proposals=proposals)))
    entry = dict(parent=parent,job=job,forecast=forecast,critic_pre=critic,plan=selected)
    if critic["choice"]=="veto":
        history.append(dict(entry,promote=False,status="veto"))
        save()
        event(f"Critic 否决 {job}，本轮不占计算节点。")
    else:
        c.update(phase="trial",pending=job,entry=entry)
        save()
        event(f"Critic 同意测试 {job}，预测耗时比下降 {forecast['choice']}%，待验证。")


def step(c):
    if c.get("pending"):
        measure(c)
        return
    records = {**s["measurements"],**c["records"]}
    phase = c["phase"]
    if phase=="plan":
        plan(c,records)
    elif phase=="old_review":
        report = judge("v3/original",evidence(BASE,records),evidence(JOB,records))
        initial = JOB.replace("_907","_245") if report["promote"] else ROOT
        s["measurements"][JOB] = records[JOB]
        s.pop("pending",None)
        s.update(finished=True,holdout_pass=report["promote"],winner=initial)
        c.update(initial=initial,parent=initial,original=report,phase="plan")
        save()
        event(f"原复测审查结束，下一批起点 {initial}。")
    elif phase=="review":
        entry = c["entry"]
        job = entry["job"]
        report = judge("v3/"+str(len(c["history"])+1),evidence(c["parent"],records),
                       evidence(job,records),int(entry["forecast"]["choice"]))
        if report["promote"]:
            c["parent"] = job
        c["history"].append(dict(c.pop("entry"),**report))
        c["phase"]="plan"
        save()
        event(f"{job} 实测耗时比下降 {report['check']['reduction_pct']:.2f}%，"
              + ("晋级。" if report["promote"] else "未晋级。"))
    elif phase=="verify":
        a,b = [evidence(c[k].replace("_245","_907"),records) for k in ("initial","parent")]
        c["verification"] = judge("v3/verify",a,b)
        complete(c,c["parent"] if c["verification"]["promote"] else c["initial"])
    else:
        raise Pause("未知阶段")


def main():
    flush()
    if s.get("night_halt") or s.get("critic_run",{}).get("phase")=="done":
        finish()
        return
    if window(datetime.now(ZoneInfo("Asia/Shanghai"))):
        step(init())


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        s["night_halt"]=True
        save()
        event("夜间批次暂停核查。"+(str(exc) if isinstance(exc,Pause) else type(exc).__name__))
        finish()
        raise

