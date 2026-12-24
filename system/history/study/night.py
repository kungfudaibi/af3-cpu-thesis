"""Cloud-side idle scheduler for the single interrupted synthetic holdout."""
import base64
import json
from pathlib import Path
import subprocess
from datetime import datetime
from zoneinfo import ZoneInfo

from runtime import grid, digest, event, flush, s, save
from policy import summarize, gate

JOB = '16_reuse_907'
BASE = '256_where_907'
TIMER = 'thesis-night.timer'


def window(now):
    return now.hour >= 23 or now.hour * 60 + now.minute <= 345


def script(attempt, probe=False, job=JOB):
    from policy import ROWS, MODES
    if job not in {f'{n}_{m}_{seed}' for n in ROWS for m in MODES for seed in (245,907)}:
        raise ValueError('invalid job')
    worker = Path('worker.sh').read_text()
    checks = Path('idle.sh').read_text()
    worker = worker.replace('r=results/study-v2b-$digest-$rows',
                            f'r=results/night-$digest-$rows-{int(attempt)}')
    worker = worker.replace('if other; then echo BUSY; exit; fi', checks)
    worker = worker.replace('if other; then docker stop', 'if ! in_window || other; then docker stop')
    if probe:
        worker = worker.split('echo "$payload"')[0] + 'echo PROBE_OK\nexit\n'
    if 'for i in {1..10}' not in worker or 'if ! in_window || other; then docker stop' not in worker:
        raise ValueError('missing idle guard')
    return (f'rows={job}\ndigest={digest}\nprobe={int(probe)}\n'
            f'payload={base64.b64encode(grid).decode()}\n' + worker)


def request(attempt, probe=False, job=JOB):
    p = subprocess.run(['ssh','-T','-oBatchMode=yes','-oConnectTimeout=12',
        '-oServerAliveInterval=15','-oServerAliveCountMax=3','lab-biv150','bash -s'],
        input=script(attempt,probe,job), text=True, capture_output=True, timeout=780, check=True)
    return p.stdout.strip().splitlines()[-1]


def finish():
    if not s.get('queue'):
        subprocess.run(['systemctl','--user','disable','--now',TIMER],check=True)


def main():
    flush()
    if s.get('finished') or s.get('night_halt'):
        finish()
        return
    if not window(datetime.now(ZoneInfo('Asia/Shanghai'))):
        return
    if s.get('pending') != JOB or BASE not in s['measurements'] or len(s['history']) != 3:
        raise ValueError('unexpected run state')
    n = s.get('night_attempt',1)
    try:
        result = request(n)
    except (subprocess.SubprocessError, IndexError):
        event('夜间连接或远程命令异常，下次先核对原编号。')
        return
    print('night',n,result[:24],flush=True)
    if result in ('BUSY','RUNNING'):
        return
    if result == 'YIELDED':
        s['night_attempt'] = n+1
        save()
        event('夜间复测已让机，等空闲后再试。')
        return
    if result in ('FAILED','INTERRUPTED'):
        raise RuntimeError(result)
    receipt = json.loads(result)
    trial = summarize(JOB,receipt)
    base = summarize(BASE,s['measurements'][BASE])
    passed = gate(base,trial)
    s['measurements'][JOB] = receipt
    s.pop('pending')
    s.update(finished=True,holdout_pass=passed,winner=('16_reuse_245' if passed else '256_where_245'))
    event(f"夜间独立复测完成，混合耗时相对原模块 {trial['score']-1:+.1%}，"
          + ('通过复测。' if passed else '未达标，保留基准。'))
    finish()


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        s['night_halt'] = True
        save()
        event('夜间复测暂停核查 '+type(exc).__name__)
        finish()
        raise

