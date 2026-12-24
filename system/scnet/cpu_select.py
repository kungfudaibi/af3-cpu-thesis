import os,time
from pathlib import Path


def choose():
    def sample():
        return {int(k[3:]):(sum(map(int,x[:8])),int(x[3])) for k,*x in
                map(str.split,Path('/proc/stat').read_text().splitlines())
                if k.startswith('cpu') and k[3:].isdigit()}
    def usage():
        return int(dict(x.split() for x in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())['usage_usec'])
    a=sample()
    u=usage()
    time.sleep(4)
    b=sample()
    if usage()-u>20000000:
        raise InterruptedError('busy cgroup')
    groups={}
    for i in os.sched_getaffinity(0):
        cpu=Path(f"/sys/devices/system/cpu/cpu{i}")
        node=next(cpu.glob("node*"),cpu.parent).name
        siblings=(cpu/"topology/thread_siblings_list").read_text().strip()
        load=1-(b[i][1]-a[i][1])/max(1,b[i][0]-a[i][0])
        if load<.35:
            groups.setdefault(node,{}).setdefault(siblings,(load,i))
    pools=[sorted(g.values())[:8] for g in groups.values() if len(g)>=8]
    if not pools:
        raise InterruptedError('no idle NUMA group')
    return [i for _,i in min(pools,key=lambda g:sum(x for x,_ in g))]

