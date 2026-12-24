"""Separate experiment receipts. All CPU work goes through existing run.lock and guard."""
import os,sys,fcntl,platform,subprocess,time,json,base64,traceback,statistics
from pathlib import Path
D=Path(__file__).resolve().parent
H=D.parent
ROOT=H.parent
sys.path[:0]=[str(D),str(H/"study"),str(H),str(ROOT)]
from design import valid,identity,estimate
import runner as study
from evidence import save_json
fe=study.fe
read=study.read
ARCH=platform.machine()
os.umask(0o077)

def check(job):
    if job["arch"]!=ARCH or identity(job["spec"])!=job["id"]:raise ValueError("target")
    report=read(H/"study/receipt.json")
    if report["phase"]!="complete" or report["after"]!=job["study"] or report["arch"]!=ARCH:raise InterruptedError("study")
    if read(H/"full/latest.json")["status"] in ("preflight","running"):raise InterruptedError("busy")
    return report

def deliver(job):
    state=dict(id=job["id"],arch=ARCH,study=job["study"],status="busy")
    d=D/identity(job["spec"])
    with open(D/"dispatch.lock","a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        try:check(job);fe.guard()
        except InterruptedError:return state
        d.mkdir(exist_ok=True)
        if (d/"result.json").exists():return read(d/"result.json")
        if (d/"pid").exists():
            pid=int((d/"pid").read_text())
            if Path(f"/proc/{pid}").exists() and Path(f"/proc/{pid}/stat").read_text().split()[2]!="Z":
                return dict(state,status="running")
            if (d/"started").exists():return dict(state,status="failed",error="process interrupted, no repeat")
        save_json(d/"request.json",job)
        with open(d/"log","ab") as log:
            proc=subprocess.Popen(["nice","-n","15","/usr/bin/python3","-B",str(D/"node_lab.py"),"run",d.name],
              cwd=H,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        (d/"pid").write_text(str(proc.pid))
        return dict(state,status="running")

def validate_full(d,report,r):
    trace=read(d/"spec.json")["mode"]=="audit"
    prior=H/"full"/report["after"]
    meta=read(prior/"state.json")
    for key,sig in meta["signature"].items():
        if fe.digest(ROOT/key)!=sig:raise ValueError("signature")
    if fe.digest(H/"weights/af3.bin")!="df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b":
        raise ValueError("weights")
    short,long=fe.CASES
    ref=Path(meta["cases"][short][0].get("quality_fixture",prior/(short+"-0")))
    invoke=fe.invoke
    def redirect(args,log,timeout):
        if args[1]==d.name:args[0]=D/("trace53.py" if trace else "kernels2.py")
        return invoke(args,log,timeout)
    fe.invoke=redirect
    original_guard=fe.guard
    def trace_guard():
        mem=Path("/sys/fs/cgroup/memory")
        if (mem/"memory.stat").exists():
            stat=dict(l.split() for l in (mem/"memory.stat").read_text().splitlines())
            current=int((mem/"memory.usage_in_bytes").read_text())
            with (d/"pressure.jsonl").open("a") as f:
                print(json.dumps(dict(t=time.time(),rss=int(stat["total_rss"]),cache=int(stat["total_cache"]),
                    usage=current,guard_bytes=current-int(stat["total_inactive_file"]))),file=f)
        original_guard()
    fe.guard=trace_guard
    data=r["full"]=dict(verified=False,rows=[])
    data["short"]=study.run_one(short,d.name,d/"short",ref)
    if not data["short"]["verified"] or not data["short"]["calls"]:return
    if trace:
        rows=[]
        for arm in ("base","candidate"):
            save_json(d/"progress.json",dict(r,active=arm,status="running"))
            row=study.run_one(long,d.name,d/arm,prior/(long+"-0") if arm=="base" else d/"base")
            if not row["verified"] or not row["calls"]:raise ValueError("trace verification")
            data["rows"].append(row)
            rows.append(dict(read(d/arm/"metrics/dispatch.json"),wall=row["elapsed_s"],peak_kib=row["peak_rss_kib"]))
        if rows[0]["calls"]!=rows[1]["calls"] or {k:v[0] for k,v in rows[0]["shapes"].items()}!={k:v[0] for k,v in rows[1]["shapes"].items()}:raise ValueError("coverage changed")
        r["diagnosis"]=dict(rows=rows)
        return
    for i,key in enumerate(("stock",d.name,d.name,"stock")):
        save_json(d/"progress.json",dict(r,active=i,status="running"))
        row=study.run_one(long,key,d/str(i),prior/(long+"-0") if not i else d/"0")
        data["rows"].append(row)
        if not row["verified"] or (key!="stock" and not row["calls"]):return
        if i==1 and not any(fe.objectives(data["rows"][0],row).values()):return
    data.update(verified=True,verdict=fe.judge(data["rows"]))

def run(d):
    job=read(d/"request.json")
    r=dict(id=job["id"],arch=ARCH,study=job["study"],status="failed")
    lock=open(ROOT/"run.lock","a")
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fe.guard()
        report=check(job)
        cores=study.cpu_select.choose()
        os.sched_setaffinity(0,cores)
        if study.ARM:
            import resources_arm
            q,t=resources_arm.quota()
        else:q,t=Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if q not in ("-1","max") and int(q)/int(t)<12:raise InterruptedError("quota")
    except (InterruptedError,BlockingIOError):return
    (d/"started").touch(exist_ok=False)
    try:
        os.environ.update(JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="",HIP_VISIBLE_DEVICES="",
           ROCR_VISIBLE_DEVICES="",OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",
           PYTHONPATH=str(H/"src/xfold"),XDG_CACHE_HOME=str(H/"cache"))
        r.update(cores=cores,started=time.time(),scripts={k.name:fe.digest(k) for k in D.glob("*.py")})
        if study.ARM:
            r["investigation"]={k:read(D/"investigation"/(k+".json")) for k in ("old","bounded","stride")
                                if (D/"investigation"/(k+".json")).exists()}
        save_json(d/"spec.json",job["spec"])
        if job["spec"]["mode"]=="audit":
            if study.ARM:
                if job["spec"]["target"]!="softmax":raise ValueError("host")
                validate_full(d,report,r)
            else:
                if job["spec"]["target"]!="gemm":raise ValueError("host")
                fe.invoke([D/"audit64.py",d/"audit.json"],d/"micro.log",420)
                r["diagnosis"]=read(d/"audit.json")
                if r["diagnosis"]["torch"]!=report["baseline"]["torch"]:raise ValueError("runtime")
            if not r.get("diagnosis"):raise ValueError("missing diagnostic")
            r.update(status="done",ended=time.time())
            save_json(d/"result.json",r)
            return
        fe.invoke([D/"kernels2.py",d.name,"micro"],d/"micro.log",420)
        r["micro"]=read(d/"micro.json")
        if r["micro"]["torch"]!=report["baseline"]["torch"]:raise ValueError("wrong runtime")
        if not all(g["quality"] for g in r["micro"]["groups"]):
            r.update(status="done",error="elementwise mismatch",compiler=read(d/"compile.json"),ended=time.time())
            save_json(d/"result.json",r)
            return
        rates=[]
        for g in r["micro"]["groups"]:
            ratios=[1-b/a for a,b in g["pairs"]]
            rates.append(statistics.median(ratios) if g["quality"] and sum(v>0 for v in ratios)>=10 else 0)
        if job["spec"]["mode"]=="compose" and study.ARM:
            rates=[min(rate,*(statistics.median(1-b/a for a,b in path) for path in g["by_path"]))
                   for rate,g in zip(rates,r["micro"]["groups"])]
        coverage=estimate(report)[job["spec"]["target"]]["approx_wall_pct"] or 0
        if study.ARM and job["spec"]["mode"]=="compose":
            from design import identity as key_for
            diag=D/key_for(dict(target="softmax",mode="audit",formula="trace53",block=1,threads=8))/"result.json"
            old=read(diag)
            if old["study"]!=job["study"] or old["status"]!="done":raise ValueError("unmatched audit")
            base=old["diagnosis"]["rows"][0]
            if base["calls"]==1184:coverage=100*base["op"]/base["wall"]
        r["projection_pct"]=coverage*min(rates)
        if len(rates)==2 and min(rates)>=.02 and coverage*min(rates)>=2:validate_full(d,report,r)
        r["status"]="done"
    except Exception as e:
        traceback.print_exc()
        r["error"]=str(e)[:240]
        if isinstance(e,InterruptedError):r["stop_reason"]=str(e)[:100]
        if (d/"micro.log").exists():r["trace"]=(d/"micro.log").read_text(errors="replace")[-400:]
    if (d/"compile.json").exists():r["compiler"]=read(d/"compile.json")
    r.update(ended=time.time())
    save_json(d/"result.json",r)

def relay():
    assert ARCH=="aarch64"
    lease=open(D/"relay.lock","a")
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    response=None
    while True:
        try:
            res=subprocess.run([str(H/"link.sh"),"lab"],input=json.dumps(dict(arch=ARCH,reply=response)),
                capture_output=True,text=True,timeout=45,check=True)
            job=json.loads(res.stdout)
            response=deliver(job) if job else None
        except Exception as e:print(time.ctime(),type(e).__name__,str(e)[:100],flush=True)
        time.sleep(15 if response else 40)

if __name__=="__main__":
    os.chdir(H)
    if sys.argv[1]=="relay":relay()
    elif sys.argv[1]=="run" and len(sys.argv[2])==16 and all(c in "0123456789abcdef" for c in sys.argv[2]):run(D/sys.argv[2])
    elif sys.argv[1]=="poll":print(json.dumps(deliver(json.loads(base64.urlsafe_b64decode(sys.argv[2])))))

