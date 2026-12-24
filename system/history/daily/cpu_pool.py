"""Read-only inventory. A snapshot is not a reservation."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
from datetime import datetime,timezone,timedelta

HOSTS="lab-810e lab-biv150 lab-910b4 lab-p800 lab-bw1000 lab-bw1100 lab-c550 lab-s60 spark-5bb5 spark-a93a".split()
PROBE="""import os,time,json,platform,importlib.util,shutil
def sample():
    return {int(k[3:]):(sum(map(int,x[:8])),int(x[3])) for k,*x in map(str.split,open('/proc/stat')) if k.startswith('cpu') and k[3:].isdigit()}
allowed=os.sched_getaffinity(0)
a=sample()
time.sleep(4)
b=sample()
loads=[1-(b[i][1]-a[i][1])/max(1,b[i][0]-a[i][0]) for i in allowed if i in a and i in b]
mem=int(open('/proc/meminfo').read().split('MemAvailable:')[1].split()[0])
print(json.dumps(dict(cpus=len(loads),busy_pct=round(100*sum(loads)/len(loads),2),idle_threads=sum(x<.1 for x in loads),free_gib=mem//1048576,arch=platform.machine(),load=os.getloadavg()[0],torch=bool(importlib.util.find_spec('torch')),gcc=bool(shutil.which('gcc')),runner=os.path.isfile('/data/af3-cpu/daily-v4/node_daily.py'))))
"""


def probe(host):
    try:
        p=subprocess.run(["ssh","-T","-oBatchMode=yes","-oConnectTimeout=8",host,"python3 -"],
                         input=PROBE,capture_output=True,text=True,encoding="utf8",errors="replace",timeout=22,check=True)
        return dict(host=host,**json.loads([x for x in p.stdout.splitlines() if x.startswith("{")][-1]))
    except (subprocess.SubprocessError,ValueError,IndexError) as e:
        return dict(host=host,error=type(e).__name__)


def inventory():
    with ThreadPoolExecutor(max_workers=5) as pool:
        data=list(pool.map(probe,HOSTS if platform_is_windows() else HOSTS[:7]))
    return dict(time=datetime.now(timezone(timedelta(hours=8))).isoformat(),nodes=data)


def platform_is_windows():
    import sys
    return sys.platform=="win32"


if __name__=="__main__":
    print(json.dumps(inventory()))
