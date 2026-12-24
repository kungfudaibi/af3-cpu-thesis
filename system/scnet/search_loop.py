"""Profile-guided, single-variable CPU SDPA search, one dispatch per timer tick."""
import json
import statistics
from pathlib import Path

from evidence import refresh, save_json
from recipes import BASE, GRID, LENGTHS, assess, decode, permitted

ROOT = Path("explore")
PREFIX = "/usr/bin/python3 -I /root/private_data/thesis-cpu/gate.py explore "


def feedback(entry):
    d = entry["decision"]
    info = dict(key=entry["key"], axis=d["axis"], length=d["length"], outcome=d["outcome"])
    if "holdout" in d:
        from diagnosis import analyze
        info["bottlenecks"] = analyze(entry)
        h = entry["receipt"]["history"][1]
        if "base_hardware" in h:
            info.update(base_hw=h["base_hardware"], candidate_hw=h["candidate_hardware"],
                        copy_gbps=entry["receipt"]["calibration"]["copy_gbps"])
        if d["axis"]=="native":
            from native_kernel import parse
            tile,order,norm,dynamic=parse(entry["key"].split("-")[2])
            info["actual"]=dict(tile=tile,outer="head" if order else "batch",
                                normalization="weights" if norm else "output",
                                schedule="dynamic" if dynamic else "static")
        info.update(gain_pct=d["holdout"]["gain_pct"], wins=d["holdout"]["wins"],
                    baseline=h["base_profile"][:3], candidate=h["candidate_profile"][:3])
    return info


def diagnose(reports, records, n, parent):
    i = LENGTHS.index(n)
    times = [r[i][2]["8"] for r in reports]
    hot = reports[-1][i][1]
    prior = []
    for entry in records:
        d = entry["decision"]
        if d["length"] != n:
            continue
        key = entry["key"]
        _, left, right, _ = key.split("-")
        prior.append([key, d["outcome"], d.get("holdout", {}).get("gain_pct")])
        if "holdout" in d and parent in (left, right):
            side = "base" if parent == left else "candidate"
            hot = entry["receipt"]["history"][1][side+"_profile"][0]
    return dict(length=n, parent=parent, baseline_range_ms=[min(times), max(times)],
                hotspot=hot, recent=prior[-6:], previous=feedback(records[-1]) if records else None)


def propose(reports, records):
    parents = dict.fromkeys(LENGTHS, BASE)
    seen = set()
    for entry in records:
        key, d = entry["key"], entry["decision"]
        seen.add(key)
        if d["outcome"] == "confirmed" and d["axis"]!="native":
            parents[d["length"]] = key.split("-")[2]
    if records and records[-1]["decision"]["outcome"] == "screen_pass":
        last = records[-1]["key"]
        n, a, b, _ = last.split("-")
        return dict(key=last[:-1]+"1", diagnosis=diagnose(reports, records, int(n), a),
                    hypothesis="更换进程和输入种子后复验上一轮收益", source="confirm")
    costs = {n: statistics.median(r[i][2]["8"] for r in reports) for i, n in enumerate(LENGTHS)}
    counts = {n: sum(e["decision"]["length"] == n for e in records) for n in LENGTHS}
    for n in sorted(LENGTHS, key=lambda n: (counts[n], -costs[n])):
        parent = parents[n]
        diag = diagnose(reports, records, n, parent)
        hot = diag["hotspot"][0]
        axes = [3, 1, 2] if "copy" in hot or "contiguous" in hot else [1, 2, 3]
        if parent != BASE:
            axes.append(0)
        reasons = ["更改线程数检验新布局下的并行开销", "批次分块缩小工作集，检验能否抵消拼接成本",
                   "查询分块提高 K/V 复用，检验多次派发开销", "连续化输入降低跨步访问，计入重排时间"]
        candidates = {}
        used = [e["decision"]["axis"] for e in records if e["decision"]["length"] == n]
        for i in sorted(axes, key=lambda i: used.count(("threads","batch","query","pack")[i])):
            for v in GRID[i]:
                parts = parent.split(".")
                if str(v) == parts[i] or (i == 2 and v >= n):
                    continue
                parts[i] = str(v)
                child = ".".join(parts)
                key = f"{n}-{parent}-{child}-0"
                if key in seen or f"{n}-{child}-{parent}-0" in seen:
                    continue
                candidates[key] = reasons[i]
        # Refine tiles near measured contenders only. No blind fine sweep.
        for axis, i in (("batch", 1), ("query", 2)):
            contenders = [e for e in records if e["decision"]["axis"] == axis
                          and e["key"].startswith(f"{n}-{parent}-")
                          and e["decision"].get("holdout", {}).get("gain_pct", -100) > -5]
            if not contenders:
                continue
            best = max(contenders, key=lambda e: e["decision"]["holdout"]["gain_pct"])
            center = int(best["key"].split("-")[2].split(".")[i])
            step = (2 if i == 1 else 8)
            for v in (center-step, center+step):
                if v not in permitted(n)[i] or str(v) == parent.split(".")[i]:
                    continue
                parts = parent.split(".")
                parts[i] = str(v)
                child = ".".join(parts)
                key = f"{n}-{parent}-{child}-0"
                if key not in seen and f"{n}-{child}-{parent}-0" not in seen:
                    candidates[key] = f"根据 {best['key']} 细化邻近分块，验证局部最优"
        if len(records) >= 3 and all(e["decision"]["outcome"] == "rejected" for e in records[-3:]):
            recent_axes = {e["decision"]["axis"] for e in records[-3:]}
            fresh = {k: v for k, v in candidates.items() if decode(k)[-1] not in recent_axes}
            if fresh:
                diag["rotate"] = sorted({decode(k)[-1] for k in fresh})
                candidates = fresh
        if candidates:
            key = next(iter(candidates))
            return dict(key=key, diagnosis=diag, hypothesis=candidates[key],
                        source="profile", choices=candidates)
    return None


def allowed(key, plan, seen):
    n, a, b, t, axis = decode(key)
    _, parent, child, _ = key.split("-")
    if axis not in plan["diagnosis"].get("rotate", [axis]):
        return False
    if key in plan["choices"]:
        return True
    return (n == plan["diagnosis"]["length"] and parent == plan["diagnosis"]["parent"]
            and axis in ("batch", "query") and t == 0 and key not in seen
            and f"{n}-{child}-{parent}-0" not in seen)


def review(plan, seen):
    choices = plan.get("choices")
    if not choices:
        return
    try:
        from planner_api import MaaSClient
        client = MaaSClient(read_timeout=35)
        prompt = ("分析 CPU 合成 SDPA 热点与近期反例，选一个有信息增量的单变量实验。"
                  "编码为长度-父配置-候选配置-轮次，配置为线程.批块.查询块.连续化"
                  "（0原样 1仅Q 2仅KV 3全部）。hotspot为CPU自耗时ms，非墙钟，近期收益正值为更快。"
                  "previous.axis为上次实测变量，batch批块，query查询块，pack连续化。跨长度只作参考。若有rotate则只能选choices内方向。严格按以下字段输出一个JSON对象，优先取choices，也可自行设计新块大小，只改一个变量，批块4至62偶数，查询块32至长度以下的8倍数，0表示不切分，不改父配置和轮次。示例格式：{\"key\":\"候选完整编码\",\"hypothesis\":\"中文瓶颈假设、预测及证伪条件\"}。")
        context = dict(research=plan.get("research"),evidence=plan["diagnosis"], choices=list(choices))
        reply = client._call_once('deepseek-ai/DeepSeek-V4.1-Flash-1214', [dict(role="system", content=prompt),
            dict(role="user", content=json.dumps(context))], .15, 500,
            extra_body={"chat_template_kwargs":{"enable_thinking":False}})
        obj = json.loads(reply.strip().removeprefix("```json").removesuffix("```"))
        if not allowed(obj["key"], plan, seen) or not isinstance(obj["hypothesis"], str) or not obj["hypothesis"].strip():
            raise ValueError("invalid proposal")
        plan.update(key=obj["key"], hypothesis=obj["hypothesis"][:500], source="planner", model="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    except Exception as error:
        plan["fallback"] = type(error).__name__


def tick(remote):
    import fcntl
    ROOT.mkdir(exist_ok=True)
    with (ROOT/"lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        import model_queue
        if Path("STOP").exists() or model_queue.occupied(remote):
            return
        records = [json.loads(p.read_text()) for p in sorted(ROOT.glob("round-*.json"))]
        if Path("lab.enabled").exists() and not (ROOT/"pending.json").exists():
            from council import tick
            return tick("x86_64",json.loads(Path("study.json").read_text()),remote)
        if not model_queue.promote(remote,records):
            return advance(remote)


def advance(remote):
    if Path("STOP").exists():
        return
    reports, _ = refresh(Path("."))
    records = [json.loads(p.read_text()) for p in sorted(ROOT.glob("round-*.json"))]
    pending = ROOT/"pending.json"
    if pending.exists() and any(r["key"] == json.loads(pending.read_text())["key"] for r in records):
        pending.unlink()
    if not pending.exists():
        plan = propose(reports, records)
        from research import design, retrieve, author
        native = design(plan, records)
        if native:
            plan = native
            plan["diagnosis"] = diagnose(reports,records,int(plan["key"].split("-")[0]),BASE)
        if not plan:
            print("All bounded neighbors evaluated. Further mechanisms require a new recipe.")
            return
        from model_queue import history
        plan["diagnosis"]["full_model"]=history(ROOT)
        plan["diagnosis"]["architecture"]=dict(cpu="Hygon C86 Family 24 Model 7",
            isa="x86_64 AVX2 AVX512F AVX512BW",host_numa_nodes=8,quota_cores=15,
            full_model_threads=8,full_model_numa_nodes=1,full_model_torch="2.5.1+cpu",
            warning="Micro and full runtimes differ. Confirm each gain in the full runtime.")
        plan["research"] = retrieve(plan["diagnosis"])
        from source_lookup import enrich
        enrich(plan)
        if native:
            author(plan,records)
        else:
            review(plan, {r["key"] for r in records})
        plan.pop("choices", None)
        decode(plan["key"])
        save_json(pending, plan)
    plan = json.loads(pending.read_text())
    key = plan["key"]
    n, _, _, trial, axis = decode(key)
    print(key, plan["hypothesis"], flush=True)
    if Path("STOP").exists():
        return
    reply = remote(PREFIX+key)
    if reply.returncode == 75:
        print("Resource busy or STOP. Retain proposal.")
        return
    if reply.returncode:
        raise RuntimeError(f"remote exit {reply.returncode}, retained {key}")
    state = json.loads(reply.stdout)
    if state.get("experiment") != key:
        raise ValueError("wrong experiment")
    if state["status"] == "failed":
        d = dict(length=n, axis=axis, outcome="failed")
    else:
        d = assess(state, key)
        d["outcome"] = ("confirmed" if trial else "screen_pass") if d["passed"] else (
            "not_reproduced" if trial else "rejected")
    entry = dict(**plan, receipt=state, decision=d)
    save_json(ROOT/f"round-{len(records)+1:05d}.json", entry)
    pending.unlink()
    print(json.dumps(d), flush=True)
    return entry

