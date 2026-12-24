"""Bounded, data-free OpenMP probe. Never used for full-task acceptance."""
import json
import subprocess
import time
from cpu_pool import inventory, HOSTS
from policy_daily import SETTINGS

PROGRAM = r"""
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(void){
    int n=262144;
    double *x=calloc(n,sizeof(double));
    if (!x) return 1;
    double start=omp_get_wtime();
    for(int step=0;step<96;step++){
        #pragma omp parallel for schedule(static)
        for(int i=0;i<n;i++) x[i]+=i%7;
        usleep(500);
    }
    double end=omp_get_wtime();
    long sum=0;
    for(int i=0;i<n;i++) sum+=x[i];
    printf("%.8f %ld\n",end-start,sum);
    return 0;
}
"""
REMOTE = r"""
import os,json,subprocess,tempfile,time,statistics,shutil
def snapshot():
    return {int(k[3:]):(sum(map(int,x[:8])),int(x[3])) for k,*x in map(str.split,open('/proc/stat')) if k.startswith('cpu') and k[3:].isdigit()}
allowed=os.sched_getaffinity(0)
a=snapshot()
time.sleep(2)
b=snapshot()
idle=[i for i in sorted(allowed) if b[i][1]-a[i][1]>.95*(b[i][0]-a[i][0]) and b[i][0]>a[i][0]]
if len(idle)<8 or os.getloadavg()[0]>.4*len(allowed): raise SystemExit(3)
os.sched_setaffinity(0,idle[:2])
os.nice(15)
with tempfile.TemporaryDirectory(prefix="jl-cpu-") as folder:
    exe=folder+"/probe"
    subprocess.run(["gcc","-O2","-fopenmp","-x","c","-","-o",exe],input=program,text=True,timeout=8,check=True)
    times={}
    for key in ["default",*settings,*reversed(list(settings)),"default"]:
        env=dict(PATH=os.environ["PATH"],OMP_NUM_THREADS="2",OMP_THREAD_LIMIT="2",OMP_DYNAMIC="FALSE")
        if key!="default":
            k,v=settings[key].split("=",1)
            env[k]=v
        t,checksum=subprocess.check_output([exe],env=env,text=True,timeout=3).split()
        if int(checksum)!=96*sum(i%7 for i in range(262144)): raise ValueError("checksum")
        times.setdefault(key,[]).append(round(float(t)*1000,3))
    print(json.dumps(dict(ms=times,cores=idle[:2],runtime="gcc OpenMP",checksum=True)))
"""


def shortlist(data):
    return sorted([x for x in data if x["host"] in HOSTS and "error" not in x and x["gcc"]
                   and x["arch"]=="x86_64" and x["busy_pct"]<30 and x["free_gib"]>16
                   and x["idle_threads"]>=8 and x["load"]<x["cpus"]*.4],
                  key=lambda x:(x["runner"],-x["idle_threads"],x["busy_pct"]))


def screen():
    start=time.monotonic()
    data=inventory()
    data["skipped"]=[]
    for x in shortlist(data["nodes"])[:2]:
        source="program="+repr(PROGRAM)+"\nsettings="+repr({k:SETTINGS[k] for k in ("pin","wait")})+"\n"+REMOTE
        try:
            p=subprocess.run(["ssh","-T","-oBatchMode=yes","-oConnectTimeout=8",x["host"],
                              "timeout 22 python3 -"],input=source,text=True,capture_output=True,
                             timeout=33,check=True)
            data["probe"]=dict(host=x["host"],**json.loads(p.stdout.splitlines()[-1]))
            break
        except (subprocess.SubprocessError,ValueError,IndexError):
            data["skipped"].append(x["host"])
    data["cost_s"]=round(time.monotonic()-start,2)
    return data


if __name__=="__main__":
    print(json.dumps(screen()))
