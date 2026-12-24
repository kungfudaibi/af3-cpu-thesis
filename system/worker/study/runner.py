"""Independent CPU study, queued behind the whole incumbent ABBA, never altering full/latest.json."""
import fcntl,json,os,platform,sys,time,subprocess,traceback
from datetime import datetime,timezone
from pathlib import Path
from policy import recommend,verdict,OPTIONS

D=Path(__file__).resolve().parent
H=D.parent
ROOT=H.parent
sys.path.insert(0,str(H))
import full_eval as fe
from evidence import save_json
import cpu_select
ARM=platform.machine()=="aarch64"
CASE=fe.CASES[1]
STATE=D/"receipt.json"

def read(p):return json.loads(p.read_text())

def emit(phase,**kw):
    state.update(kw,phase=phase,utc=datetime.now(timezone.utc).isoformat())
    save_json(STATE,state)
    print(state["utc"],phase,flush=True)
    if ARM:
        try:
            r=subprocess.run([str(H/"link.sh"),"study"],input=json.dumps(state),capture_output=True,
                             text=True,timeout=25,check=True)
            return json.loads(r.stdout).get("accepted",False)
        except (ValueError,subprocess.SubprocessError,OSError):
            return False
    return True

def reserve():
    while True:
        fe.guard()
        try:
            fcntl.flock(runlock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            time.sleep(45)
            continue
        current=read(H/"full/latest.json")
        if current["job"]!=state["after"]:raise RuntimeError("incumbent changed")
        if current["status"] in ("running","preflight","interrupted","yielded"):
            raise InterruptedError("incomplete incumbent")
        rows=current["cases"].get(CASE,[])
        if not rows or rows[0]["program"]!="stock" or not rows[0]["verified"]:
            raise RuntimeError("long original unavailable")
        try:
            cores=cpu_select.choose()
        except InterruptedError:
            fcntl.flock(runlock,fcntl.LOCK_UN)
            time.sleep(120)
            continue
        os.sched_setaffinity(0,cores)
        return current,rows,cores

def ready(phase):
    fe.guard()
    while not emit(phase):
        time.sleep(90)
        fe.guard()

def run_one(case,code,out,ref):
    out.mkdir()
    program=H/"instrument.py" if code=="stock" else D/"observe.py"
    fe.invoke([program,code,"stages" if code=="profile" else "baseline",out/"metrics","--threads","8",
        "--json_path="+str(H/"processed"/(case+".json")),"--model_dir="+str(H/"weights"),
        "--norun_data_pipeline","--output_dir="+str(out/"structures"),"--fastnn=false",
        "--num_diffusion_samples=5"],out/"run.log",21600)
    args=[fe.PY,H/"assets/verify_output.py",out/"structures","--baseline",ref/"structures"]
    with (out/"verification.json").open("w") as fp:
        subprocess.run(list(map(str,args)),check=True,stdout=fp,timeout=300)
    data=read(out/"metrics/elapsed.json")
    dispatch=read(out/"metrics/dispatch.json")
    if (dispatch["program"]!=code or (code in OPTIONS and dispatch["calls"]<=0)
        or data["elapsed_s"]<=0 or data["peak_rss_kib"]<=0):raise ValueError("measurement")
    return dict(**data,program=code,calls=dispatch["calls"],verified=fe.verified(read(out/"verification.json")))

def study():
    current,rows,cores=reserve()
    base=rows[0]
    prior=H/"full"/current["job"]
    long_ref=prior/(CASE+"-0")
    short=fe.CASES[0]
    short_ref=Path(current["cases"][short][0].get("quality_fixture",prior/(short+"-0")))
    state.update(cores=cores,baseline=base,results=[],signature=current["signature"])
    for name,digest in current["signature"].items():
        if fe.digest(ROOT/name)!=digest:raise RuntimeError("fixture drift "+name)
    if fe.digest(H/"weights/af3.bin")!="df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b":
        raise RuntimeError("weight drift")
    if ARM:
        import resources_arm
        quota,period=resources_arm.quota()
        limit=int(Path("/sys/fs/cgroup/memory/memory.limit_in_bytes").read_text())/2**30
    else:
        quota,period=Path("/sys/fs/cgroup/cpu.max").read_text().split()
        limit=int(Path("/sys/fs/cgroup/memory.max").read_text())/2**30
    if quota not in ("max","-1") and int(quota)/int(period)<12:raise InterruptedError("quota")
    os.environ.update(JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="",HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",OPENBLAS_NUM_THREADS="1",
        PYTHONPATH=str(H/"src/xfold"),XDG_CACHE_HOME=str(H/"cache"))
    ready("ceilings")
    fe.invoke([D/"ceilings.py",D/"ceilings.json"],D/"hardware.log",600)
    hw=read(D/"ceilings.json")
    if hw["torch"]!=base["torch"] or set(hw["cores"])!=set(cores):raise ValueError("runtime")
    state["hardware"]={k:v for k,v in hw.items() if k!="rows"}
    state["hardware"]["curve"]=[(r["threads"],r["sgemm_gflops"]["median_rate"],r["copy_gbs"]["median_rate"]) for r in hw["rows"]]
    ready("profile")
    result=run_one(CASE,"profile",D/"profile",long_ref)
    if not result["verified"] or result["torch"]!=base["torch"]:raise ValueError("profile quality")
    profile=read(D/"profile/metrics/profile.json")
    state["profile"]=profile
    plan=recommend(hw,profile,base,rows[1] if len(rows)>1 else None,limit)
    state["plan"]=plan
    ready("ranked")
    # At most two new full directions per profile. Use independent clean processes.
    picks=[p for p in plan["ranking"] if p["eligible"]]
    selected=[]
    for p in picks:
        if p["scope"] not in [q["scope"] for q in selected]:selected.append(p)
    for pick in selected[:2]:
        code=pick["code"]
        entry=dict(code=code,rows=[])
        state["results"].append(entry)
        ready("short_"+code)
        try:
            entry["short"]=run_one(short,code,D/(code+"-short"),short_ref)
            if not entry["short"]["verified"]:
                entry["rejected"]="short_quality"
                continue
            for i,which in enumerate(("stock",code,code,"stock")):
                ready(code+"_"+str(i))
                path=D/(code+"-"+str(i))
                r=run_one(CASE,which,path,long_ref if i==0 else D/(code+"-0"))
                entry["rows"].append(r)
                if not r["verified"]:
                    entry["rejected"]="long_quality"
                    break
                if i in (1,3):
                    entry["decision"]=verdict(entry["rows"])
                    if not entry["decision"]["continue_test"]:break
        except (RuntimeError,ValueError,subprocess.CalledProcessError,TimeoutError) as e:
            entry["rejected"]=str(e)[:240]
    return "complete"

if __name__=="__main__":
    os.chdir(H)
    os.umask(0o077)
    once=open(D/"supervisor.lock","a")
    fcntl.flock(once,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if STATE.exists() and read(STATE)["phase"]!="queued":sys.exit("Already launched")
    runlock=open(ROOT/"run.lock","a")
    state=dict(pid=os.getpid(),arch=platform.machine(),after=sys.argv[1],
        scripts={p.name:fe.digest(p) for p in D.glob("*.py")})
    emit("queued")
    try:phase=study()
    except Exception as e:
        traceback.print_exc()
        phase="yielded" if isinstance(e,InterruptedError) else "failed"
        state["error"]=str(e)[:240]
    finally:fcntl.flock(runlock,fcntl.LOCK_UN)
    while not emit(phase):time.sleep(90)

