import base64
import hashlib
import json
from pathlib import Path
import subprocess
import time
from planner_api import MaaSClient
send = print

grid = Path("grid.py").read_bytes()
digest = hashlib.sha256(grid).hexdigest()
state = Path("state.json")
s = json.loads(state.read_text()) if state.exists() else dict(history=[], queue=[], attempts=0, digest=digest)
assert digest == s["digest"]


def save():
    tmp = state.with_suffix(".tmp")
    tmp.write_text(json.dumps(s, ensure_ascii=False, indent=2))
    tmp.replace(state)


def flush():
    while s["queue"]:
        try:
            if not send("【毕设 CPU】" + s["queue"][0]):
                raise RuntimeError()
        except Exception as e:
            print("QQ", type(e).__name__, flush=True)
            return
        print("QQ accepted", flush=True)
        s["queue"].pop(0)
        save()


def event(msg):
    if msg != s.get("last"):
        print(msg, flush=True)
        s["last"] = msg
        s["queue"].append(msg)
        save()
    flush()


def remote(rows):
    body = f"rows={rows}\ndigest={digest}\npayload={base64.b64encode(grid).decode()}\n" + Path("worker.sh").read_text()
    directory = f"/data/af3-cpu/results/grid-v3-{digest}-{rows}"
    script = f"""set -eu
umask 077
mkdir -p {directory}
cd {directory}
if test -f result; then cat result; exit; fi
if test -f launched; then
    if test -e started && flock -n ../../run.lock true; then cat result 2>/dev/null || echo INTERRUPTED
    elif ! test -e started && find launched -mmin +2 | grep -q .; then echo INTERRUPTED
    else echo RUNNING; fi
    exit
fi
cat > worker.sh <<'END_SCRIPT'
{body}
END_SCRIPT
touch launched
nohup bash -c 'bash worker.sh > status 2> error || echo FAILED > status
if grep -qxE "BUSY|RUNNING" status; then echo YIELDED > result; elif ! test -f result; then echo FAILED > result; fi' </dev/null >/dev/null 2>&1 &
echo SUBMITTED
"""
    p = subprocess.run(["ssh","-T","-oBatchMode=yes","-oConnectTimeout=12","lab-biv150","bash -s"],
                       input=script, text=True, capture_output=True, timeout=40, check=True)
    return p.stdout.strip().splitlines()[-1]


def plan():
    available = sorted({32,64,128,256} - {x["rows"] for x in s["history"]})
    prompt = ("Select next CPU flash SDPA block rows for synthetic 583 grid attention. "
              "Prior mixed mask 128 took 479ms vs 727 baseline. Minimize mixed candidate/base ratio across both axes. "
              "Only mixed depends on rows. Return JSON only with rows (integer) and reason (short Chinese). "
              f"Options {available}. Measurements {json.dumps(s['history'])}")
    s["attempts"] += 1
    save()
    response = MaaSClient(read_timeout=60).chat("planner", [dict(role="user", content=prompt)], max_tokens=1600)
    raw = response["content"]
    choice = json.loads(raw[raw.index("{"):raw.rindex("}")+1])
    assert type(choice["rows"]) is int and choice["rows"] in available
    s["pending"] = dict(rows=choice["rows"], reason=str(choice["reason"])[:500], model=response["model"])
    save()


def main():
    if not s.get("last"):
        event("云电脑 Agent 已启动。准备进行 3 轮合成模块对照，检测到资源冲突会让出机器。")
    while len(s["history"]) < 3:
        if not s.get("pending"):
            if s["attempts"] >= 6:
                event("模型调用预算用完，已暂停。")
                return
            try:
                plan()
            except Exception as e:
                event("公司模型请求或决策校验失败，稍后重试 " + type(e).__name__)
                time.sleep(60)
                continue
        rows = s["pending"]["rows"]
        try:
            status = remote(rows)
        except (subprocess.SubprocessError, IndexError):
            event("云电脑到 BI-V150 连接或远程命令异常，保留任务编号，60 秒后重新核对。")
            time.sleep(60)
            continue
        if status in ("RUNNING", "SUBMITTED"):
            event(f"第 {len(s['history'])+1}/3 轮，分块 {rows}，已连接计算节点，等待回执。")
            time.sleep(25)
            continue
        if status in ("INTERRUPTED", "FAILED", "YIELDED"):
            event(f"分块 {rows} " + {"INTERRUPTED":"执行中断","FAILED":"执行或校验失败","YIELDED":"检测到资源冲突，已让出机器"}[status] + "，暂停实验。")
            return
        result = json.loads(status)
        assert result["rows"] == rows and len(result["cases"]) == 6
        ratios = [x["ratio"] for x in result["cases"] if x["mask"] == "mixed"]
        score = sum(ratios)/2
        s["history"].append(dict(**s.pop("pending"), score=score, result=result))
        save()
        event(f"分块 {rows}，6 组数值和派发检查通过，混合掩码双方向平均耗时变化 {score-1:+.1%}。")
    best = min(s["history"], key=lambda x:x["score"])
    event(f"3 轮完成，混合掩码最低耗时分块 {best['rows']}，相对原模块 {best['score']-1:+.1%}。仅合成模块。")


try:
    main()
except Exception as exc:
    event("控制器异常，暂停核查 " + type(exc).__name__)
    raise
finally:
    while s["queue"]:
        time.sleep(120)
        flush()

