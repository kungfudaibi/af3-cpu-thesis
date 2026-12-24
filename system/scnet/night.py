import json, os, subprocess, sys
from datetime import datetime
from evidence import audit, refresh, save_json
from pathlib import Path

ssh=["ssh","-T","-oConnectTimeout=12","-oStrictHostKeyChecking=yes","-oBatchMode=yes",os.environ.get("AF3_CPU_HOST","af3-worker")]
def remote(cmd):
    return subprocess.run(ssh+[cmd],capture_output=True,text=True,timeout=660)
def plan(tag):
    import re
    reports, choices = refresh(Path('.'))
    if not any(choices):
        print("Thread screening complete.")
        return None
    choices=[x or '357' for x in choices]
    pick=''.join(x[0] for x in choices)
    with open(tag+'.review','w') as log:
        try:
            from planner_api import MaaSClient
            client=MaaSClient(read_timeout=35)
            context=json.dumps(reports)
            for role in ['Planner','Critic']:
                prompt=f'{role}: CPU synthetic attention. Records [length,hotspot,screen_ms,holdout_ms,decision]. Use decision.selected only. original is unverified. Positive gain_pct is a latency reduction. Do not pool runs across core sets. Fixed threads 8,4,6,2. Choose one extra per length 128,384,583 from 3,5,7. Review proposal {pick}, favor faster neighbors and untried counts, discount noisy wins. Return three digits then one short reason in Chinese.'
                prompt+=f' Allowed digits by position: {choices}.'
                reply=client._call_once('deepseek-ai/DeepSeek-V4.1-Flash-1214',[dict(role='system',content=prompt),dict(role='user',content=context)],.15,350,extra_body={'chat_template_kwargs':{'enable_thinking':False}})
                print(role,reply,file=log,flush=True)
                match=re.match(r'([357]{3})\b',reply.strip())
                if match and all(x in pool for x,pool in zip(match[1],choices)): pick=match[1]
        except Exception as exc:
            print(type(exc).__name__,file=log)
        print('selected',pick,file=log)
    return pick
def main():
    action='test' if '--test' in sys.argv else 'run'
    tag=action+'-'+datetime.now().strftime('%Y%m%d-%H%M%S')
    pick=plan(tag)
    if not pick: return False
    prefix='/usr/bin/python3 -I /root/private_data/thesis-cpu/gate.py '
    result=remote(prefix+action+' '+pick)
    if result.returncode==75: return False
    if result.returncode==255:
        raise ConnectionError('SSH 连接或认证失败')
    if result.returncode:
        raise RuntimeError('任务让出资源或执行失败，请检查 runner.log')
    s=json.loads(result.stdout)
    if s['status']!='complete' or s.get('extras')!=pick:
        raise RuntimeError('未获取本轮完整结果')
    decisions = audit(s)
    save_json(Path(tag+'.json'), s)
    refresh(Path('.'))
    lines=['【毕设 SCNet】CPU 合成注意力单轮复测，非整模型']
    for d in decisions:
        line = f"长度 {d['length']} 选 {d['selected']} 线程，复测 {d['ms']:.2f} ms"
        if d['candidate'] != 8:
            line += (f"，候选 {d['candidate']} 线程较 8 线程耗时降幅 {d['gain_pct']:+.2f}%"
                     f"，胜 {d['wins']}/{d['pairs']}，p={d['p']:.4g}")
        if d['reason'] == 'uncertain':
            line += '，配对证据不足'
        elif d['reason'] == 'median_gate':
            line += '，初筛或复测未达 2%'
        lines.append(line)
    msg='\n'.join(lines)
    print(msg)
    send(msg)
    return True

if __name__ == '__main__':
    os.umask(0o077)
    os.chdir(Path(__file__).resolve().parent)
    if '--audit' in sys.argv:
        reports, choices = refresh(Path('.'))
        print(f"{len(reports)} receipts, remaining {choices}")
        sys.exit(0)
    if '--test' not in sys.argv and not Path("STOP").exists():
        _, remaining = refresh(Path('.'))
        if not any(remaining):
            from search_loop import tick
            tick(remote)
            sys.exit(0)
    send = print
    try:
        while not Path('STOP').exists() and main():
            if '--test' in sys.argv: break
    except Exception as exc:
        send('【毕设 SCNet】任务异常 '+str(exc)[:130])
        raise
