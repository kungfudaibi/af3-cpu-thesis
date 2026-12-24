"""Build a baseline from verified CPU originals and archived accelerator pairs."""
import json,math,statistics,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def collect(root):
    result={}
    for label,folder in (("海光","thesis-scnet"),("鲲鹏","thesis-kunpeng")):
        for path in sorted((root/folder/"explore/model").glob("*.json"),key=lambda p:p.stem[-16:]):
            s=read(path)
            for case,rows in s["cases"].items():
                for r in rows:
                    if r["program"]!="stock" or r.get("verified") is not True or not r.get("elapsed_s"): continue
                    ident=(label,case)
                    if ident not in result:
                        result[ident]=(r,s)
    return result

def generate(root):
    rows=collect(root)
    now=datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    lines=["# xFold FP32 基线记录","",f"北京时间 {now} 更新。CPU 记录每台机器首份通过输出检查的原版回执。待测项不以历史异机结果填充。","",
           "| CPU | 输入 | 原版秒 | 峰值 RSS GiB | Torch | 任务 |",
           "|---|---|---:|---:|---|---|"]
    for label in ("海光","鲲鹏"):
        for case in ("37aa_2JO9","583aa_1CF3"):
            if (label,case) not in rows:
                lines.append(f"| {label} | {case} | 待完成 | — | — | — |")
                continue
            r,s=rows[(label,case)]
            lines.append(f"| {label} | {case} | {r['elapsed_s']:.3f} | {r['peak_rss_kib']/1048576:.2f} | {r['torch']} | {s['job']} |")
    lines+=["","## CPU 整模型在途与配对结果","",
            "两次正反序计时全部完成并通过数值检查后，才列出正式降幅。每台机器以自身原版为对照。"]
    for label,folder in (("海光","thesis-scnet"),("鲲鹏","thesis-kunpeng")):
        files=list((root/folder/"explore/model").glob("*.json"))
        if not files:continue
        for s in sorted(map(read,files),key=lambda x:x["updated"],reverse=True):
            rs=s["cases"].get("583aa_1CF3",[])
            status=s["status"]
            if status=="running":status+=f" {s.get('case')} {s.get('active')}"
            if (status=="complete" and len(rs)==4 and all(x["verified"] for x in rs)
                and [x["program"] for x in rs]==["stock",s["program"],s["program"],"stock"]
                and all(x["calls"]>0 for x in rs[1:3])):
                a,b,c,d=[x["elapsed_s"] for x in rs]
                status+=f"  A1/B1/B2/A2 秒 {a:.2f}/{b:.2f}/{c:.2f}/{d:.2f}，总耗时降幅 {100*(1-(b+c)/(a+d)):.2f}%，两对耗时达标 {b<=.98*a and c<=.98*d}"
                if all(x.get("peak_rss_kib") for x in rs):
                    ma,mb,mc,md=[x["peak_rss_kib"] for x in rs]
                    status+=f"，平均峰值 RSS 降幅 {100*(1-(mb+mc)/(ma+md)):.2f}%"
                if "objectives" in s.get("verdict",{}):
                    status+="，双向达标目标 "+str(s["verdict"]["objectives"])
            lines+=["",f"- {label} `{s['job']}` {status}，长输入有效回执 {sum(x['verified'] for x in rs)} 份。"]
    lines+=["","## 鲲鹏 SDPA 微基准","","固定 8 线程，64 批、4 头、头维 32，两个种子各取 12 次中位数。计时不含 Profile。","",
            "| 长度 | 初筛 ms | 复测 ms |","|---:|---:|---:|"]
    for h in read(root/"thesis-kunpeng/measurements/calibration.json")["history"]:
        a,b=[statistics.median(h[x]["samples_ms"]["8"]) for x in ("initial","holdout")]
        lines.append(f"| {h['initial']['length']} | {a:.3f} | {b:.3f} |")
    lines+=["","## 2026-12-14 加速卡历史回放","","原版和候选各两次，A1、B1、B2、A2。原始文件摘要不全，只作历史证据，不纳入本轮排名。","",
            "| 设备 | A1 / A2 秒 | B1 / B2 秒 | 加速比 | 耗时降幅 |","|---|---:|---:|---:|---:|"]
    for name in ("bw1100","biv150"):
        r=read(root/f"thesis-kunpeng/history/{name}.json")
        (a,b),(d,c)=[(p["native"],p["candidate"]) for p in r["pairs"]]
        speed=(a+d)/(b+c)
        assert r["timing_gate"] and math.isclose(speed,r["speedup"],rel_tol=.001)
        lines.append(f"| {r['device']} | {a:.2f} / {d:.2f} | {b:.2f} / {c:.2f} | {speed:.3f}× | {100*(1-1/speed):.2f}% |")
    lines+=["","这两项结果对应 FlagTrain Evoformer Attention FP32 补丁和 Triton norm16 联合优化。FlagGems 仅作为微基准对照。"]
    lines+=["","## 硬件实测、独立 Profile 与优化选择",""]
    for name,node in (("海光","thesis-scnet"),("鲲鹏","thesis-kunpeng")):
        p=root/node/"study.json"
        if not p.exists():continue
        s=read(p)
        lines+=["",f"### {name} · {s['phase']}","",f"等待或衔接任务 `{s['after']}`。最近阶段更新时间 {s['utc']}。"]
        if s.get("error"):lines.append(s["error"])
        if s.get("hardware"):
            lines+=["","|线程|FP32 GF/s|复制 GB/s|","|---:|---:|---:|"]
            for t,m,b in s["hardware"]["curve"]:lines.append(f"|{t}|{m:.1f}|{b:.1f}|")
        if s.get("profile"):
            f=s["profile"]
            lines+=["","阶段和目标模块存在嵌套，按各自窗口统计。局部回放在前向计时结束后进行。",""]
            for k,d in {**{k:f["stages"][k] for k in ("model","trunk","diffusion","confidence")},**f["targets"]}.items():
                lines.append(f"- {k} 共 {d['calls']} 次，{d['seconds']:.2f} 秒")
            lines+=["","|候选|覆盖率|预计节约秒|预计减少 RSS GiB|入围|","|---|---:|---:|---:|---|"]
            for r in s["plan"]["ranking"]:
                mem="未知" if r["rss_proxy_gib"] is None else str(round(r["rss_proxy_gib"],2))
                lines.append(f"|{r['code']}|{r['covered_pct']:.1f}%|{r['forecast_wall_s_saved']:.1f}|{mem}|{r['eligible']}|")
            for e in s["results"]:
                lines+=["",f"**{e['code']}**  已完成 {len(e['rows'])} 次长输入。"]
                for r in e["rows"]:lines.append(f"- {r['program']} {r['elapsed_s']:.2f} 秒，{r['peak_rss_kib']/1048576:.2f} GiB，输出通过 {r['verified']}")
                if "rejected" in e:lines.append(e["rejected"])
                if "decision" in e:lines.append(f"通过双向复测 {e['decision']['confirmed']}，目标 {e['decision']['objective']}")
    lines+=["","## 多专家算子实验","",
            "每台独立选题。同一方向两次未通过后，后续两轮改测其他方向。局部预测不计作整模型收益。"]
    for cpu,node in (("海光","thesis-scnet"),("鲲鹏","thesis-kunpeng")):
        directory=root/node/"lab"
        if not (root/node/"lab.enabled").exists():continue
        archives=sorted(directory.glob("round-*.json"))
        lines+=["",f"### {cpu} · 已归档 {len(archives)} 轮",""]
        p=directory/"job.json"
        if not p.exists():
            lines.append("未发出下个新任务。调度器先检查当前实验与 Profile 回执。")
        else:
            task=read(p)
            progress=directory/"status.json"
            current=read(progress) if progress.exists() else {}
            phase=current["status"] if current.get("id")==task["id"] else "已计划"
            lines+=[f"第 {task['round']} 轮 · {task['spec']['target']} · {phase} · {task['source']} · `{task['id']}`",""]
            for a in task["agents"]:
                note=a.get("response",{})
                text=note.get("reason",note.get("hypothesis",a.get("error","未返回建议")))
                title={"memory":"体系结构","profile":"性能归因","review":"独立复核","math":"数学与数值","compiler":"编译器","author":"规划与实现","revision":"修订"}[a["role"]]
                lines.append(f"- {title} · {str(text)[:420]}")
            if task["source"]=="fallback":lines.append("- 作者方案未通过约束，已用专家投票和去重规则替代。")
        for p in reversed(archives[-8:]):
            r=read(p)
            info=r.get("outcome") or {}
            values=info.get("local_change",[])
            rates=" / ".join(f"{100*v:+.2f}%" for v in values)
            lines+=["",f"第 {r['round']} 轮 · {r['spec']['target']} · {r['status']} · 局部耗时降幅 {rates or '无'}"]
            if r.get("compiler"):
                lines.append(f"- 编译证据 `{r['compiler'].get('opcodes',r['compiler'].get('backend'))}`")
            if r.get("reason"):lines.append(f"- {r['reason']}")
            if info.get("full"):lines.append(f"- 整模型 `{info['full']}`")
    return "\n".join(lines)+"\n"

if __name__=="__main__":
    dst=Path.home()/"thesis-kunpeng/baselines.md"
    tmp=dst.with_suffix(".tmp")
    tmp.write_text(generate(Path.home()),encoding="utf8")
    tmp.replace(dst)

