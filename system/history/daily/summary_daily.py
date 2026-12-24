"""Read-only nightly evidence summary. Use --cloud to refresh a local archive."""
import argparse
from pathlib import Path
from statistics import mean
import json
import subprocess
from ledger import migrate


def render(s):
    migrate(s)
    rows=s['history']
    lines=['# 夜间实验记录','',
           '| 夜晚 | 改动 | 正式计时 | 首对耗时变化 | 结果 | 冲突或异常 |',
           '|---|---|---:|---:|---|---|']
    labels={'first_pair_below_gate':'首对不达标','veto':'提案被否决','incomplete':'未完成','failed':'执行失败'}
    for x in rows:
        v=x['outcome']
        if isinstance(v,dict):
            label='晋级' if v.get('accepted') else '未晋级'
            if v.get('cross_night'): label+='（跨夜）'
        else:
            label=labels.get(v,v)
        ratio=x.get('ratio_AB')
        diff='—' if ratio is None else f'{ratio-1:+.3%}'
        lines.append(f"| {x.get('date','旧记录')} | {x.get('toggle') or '—'} | {x.get('completed','—')} | {diff} | {label} | {', '.join(x.get('interruptions',[])) or '—'} |")
    sources={d["date"]:d.get("resumed",d["date"]) for d in
             [*s.get("archive",{}).values(),s.get("day")] if d}
    errors=list({x.get("source_id",sources.get(x["date"],x["date"])):x["error_pp"]
                 for x in rows if "error_pp" in x}.values())
    lines+=['','正值表示耗时增加。首对数据仅供筛选，跨夜复用的配对不能重复计入独立样本。','',
            f'有预测且可核对的记录共 {len(errors)} 条。']
    if errors:
        lines.append(f'预测平均绝对误差为 {mean(errors):.2f} 个百分点。')
    for day in [*s.get('archive',{}).values(),s.get('day')]:
        if not day: continue
        events=[e['response'] for e in day['log']]
        lost=[e for e in events if e['status']=='yielded']
        durations=[e['elapsed_s'] for e in lost if 'elapsed_s' in e]
        cost=f"有时长记录的 {len(durations)} 次让机合计 {sum(durations):.1f} 秒。" if durations else '没有可汇总的中断时长。'
        lines+=['',f"## {day['date']}",'',
                f"模型调用 {day['calls']} 次，启动前拒绝 {sum(e['status']=='busy' for e in events)} 次，运行中让机 {len(lost)} 次。{cost}"]
        if day.get('resumed'): lines.append(f"首对沿用 {day['resumed']} 的结果。")
    lines+=["","## 自迭代记录",""]
    for date,r in sorted(s.get("reflections",{}).items()):
        lines.append(f"- {date} · {r['category']} · 依据 {', '.join(r['evidence'])}。待验证假设 {r['lesson']}")
    for date,item in sorted(s.get("hypotheses",{}).items()):
        lines.append(f"- {date} · {item['status']} · {item['text']}")
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cloud',action='store_true')
    args=parser.parse_args()
    data=subprocess.check_output(['ssh','-T','-oBatchMode=yes','-oConnectTimeout=10','af3-controller',
                                  'cat ~/thesis-daily/daily.json'],timeout=45) if args.cloud else Path('daily.json').read_bytes()
    state=json.loads(data)
    out=Path(__file__).resolve().parent/'summary'
    out.mkdir(exist_ok=True)
    (out/'latest.md').write_text(render(state),encoding='utf8')
    print(out/'latest.md')
