"""Read a saved controller snapshot without loading any credentials."""
import json
from pathlib import Path
from policy import summarize, ROOT

def render(state, v1):
    data = {k:summarize(k,v) for k,v in state.get("measurements",{}).items()}
    lines = ["# CPU 合成模块实验记录","",
             f"V2 测试脚本 SHA-256 为 `{state['digest']}`。",
             f"本次控制器累计发起 {state['attempts']} 次模型请求。已复核 {len(state['history'])} 轮。",
             "", "## 第一版归档","",
             "| 分块行数 | 混合耗时相对原模块 |","|---:|---:|"]
    for h in v1["history"]:
        lines.append(f"| {h['rows']} | {h['score']:.2%} |")
    lines += ["","## 第二版实测","",
              "| 任务 | 混合耗时相对原模块 | 混合两个方向的候选中位数 ms | 主要自耗时 ms |",
              "|---|---:|---:|---|"]
    for job,d in data.items():
        ms = " / ".join(f"{d['cases'][k]['ms']:.2f}" for k in ("mixed0","mixed1"))
        hot = "、".join(f"{k} {v:.1f}" for k,v in list(d["hotspots"].items())[:3])
        lines.append(f"| {job} | {d['score']:.2%} | {ms} | {hot} |")
    lines += ["","## 决策路径",""]
    for i,h in enumerate(state["history"],1):
        change = data[h["trial"]]["score"]/data[h["parent"]]["score"]-1
        lines += [f"### 第 {i} 轮", "", f"`{h['parent']}` → `{h['trial']}`，耗时比变化 {change:+.2%}，"
                  + ("晋级" if h["promote"] else "未晋级")+"。",""]
        for branch,label in [("profile","热点"),("layout","内存方案"),("blocking","分块方案"),
                             ("plan","规划"),("review","审查")]:
            d = state["decisions"][str(i)+"/"+branch]
            lines.append(f"- {label}选择 `{d['choice']}`。{d['reason']}")
        lines.append("")
    if state.get("finished"):
        lines.append(f"最终保留 `{state['winner']}`。")
    else:
        lines.append(f"当前待处理 `{state.get('pending','决策中')}`。")
    lines += ["","模型理由只代表当时判断。数值以回执为准。两版搜索空间、执行顺序及基准实现有差异，不能据此推断多 Agent 的因果收益或整模型收益。"]
    campaign = state.get("critic_run")
    if campaign:
        lines += ["","## 夜间 Critic 实验","",
                  f"阶段为 `{campaign['phase']}`，本批模型请求 {campaign['calls']}/24 次，"
                  f"待测任务为 `{campaign.get('pending','无')}`。",""]
        for row in campaign["history"]:
            lines.append(f"- {row['job']}  对照 {row['parent']}。实验前审查 {row['critic_pre']['reason']}")
            if 'check' in row:
                check = row['check']
                lines.append(f"  预测耗时比降幅 {check['forecast_pct']}%，实测 {check['reduction_pct']}%，"
                             f"绝对误差 {check['absolute_error_pp']} 个百分点。审查 {row['critic']['reason']}")
        for label,key in [('旧批次复测','original'),('新批次复测','verification')]:
            if key in campaign:
                lines.append(f"- {label}审查意见为 {campaign[key]['critic']['reason']}")
        if 'winner' in campaign:
            lines.append(f"\n本批最终保留 `{campaign['winner']}`。")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    load = lambda p: json.loads(Path(p).read_text(encoding="utf8"))
    Path("report.md").write_bytes(render(load("state.json"),load("v1.json")).encode())

