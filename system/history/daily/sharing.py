"""Linux cgroup v2 sharing policy. CPU consumption in logical-core equivalents."""
from pathlib import Path
import os
import re
import time


def reserve():
    mem=int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if mem<64*1024*1024:
        return "memory"
    if os.getloadavg()[0]>0.75*os.cpu_count():
        return "load"
    return ""


def sample(cid=""):
    sums={}
    for line in Path("/proc/stat").read_text().splitlines():
        f=line.split()
        if f[0].startswith("cpu") and f[0][3:].isdigit():
            sums[int(f[0][3:])]=sum(int(f[i]) for i in (1,2,3,6,7,8))
    own=None
    if re.fullmatch("[0-9a-f]{64}",cid):
        p=Path("/sys/fs/cgroup/system.slice")/("docker-"+cid+".scope")/"cpu.stat"
        if p.exists():
            try:
                own=int(dict(x.split() for x in p.read_text().splitlines())["usage_usec"])/1e6
            except FileNotFoundError:
                pass
    return time.monotonic(),sums,own


def pressure(a,b,running):
    dt=b[0]-a[0]
    if dt<=0 or len(a[1])!=128 or a[1].keys()!=b[1].keys():
        return "topology",{}
    hz=os.sysconf("SC_CLK_TCK")
    use={i:max(0,(v-a[1][i])/(hz*dt)) for i,v in b[1].items()}
    total=sum(use.values())/len(use)
    local=sum(use[i] for i in range(10))
    siblings=max(use[i] for i in range(64,74))
    report=dict(host_pct=round(total*100,2),sibling_max_pct=round(100*siblings,2))
    if total>.70: return "host_cpu",report
    if siblings>(.35 if running else .12): return "SMT",report
    if not running:
        return ("target_cpu" if max(use[i] for i in range(10))>.12 else ""),report
    if a[2] is None or b[2] is None: return "accounting",report
    external=max(0,local-(b[2]-a[2])/dt)
    report["external_cores"]=round(external,3)
    return ("target_cpu" if external>.45 else ""),report
