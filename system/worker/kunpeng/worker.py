"""Kunpeng pull worker. Accept experiment IDs only, never shell commands."""
from pathlib import Path
import fcntl,json,os,platform,subprocess,sys,time
from recipes import decode
from evidence import save_json

ROOT=Path(__file__).resolve().parent
HOME=ROOT/"xfold-env"
os.chdir(ROOT)
os.umask(0o077)
PY=HOME/".venv/bin/python"


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


def dispatch(key):
    if key=="calibrate":
        target=ROOT/"calibration.json"
        if not target.exists():
            subprocess.run(["nice","-n","15",str(PY),"bench.py"],env=dict(os.environ,EXTRAS="357"),timeout=900,check=True)
            state=load(Path(Path("latest").read_text())/"state.json")
            if state["status"]!="complete" or state["extras"]!="357":raise ValueError("calibration")
            state.update(experiment=key)
            save_json(target,state)
        return load(target)
    decode(key)
    r=subprocess.run([sys.executable,"-B","-c","import gate_loop,sys;gate_loop.dispatch(sys.argv[1])",key],
                     capture_output=True,text=True,timeout=700)
    if r.returncode==75:return None
    if r.returncode:raise RuntimeError("worker exit "+str(r.returncode))
    return json.loads(r.stdout)


def run_model(code):
    marker=HOME/("launch-"+code+".json")
    if marker.exists():return
    if code!="chunk32":
        from recipes import assess
        for i in (0,1):
            k=f"583-8.0.0.0-{code}-{i}"
            if not assess(load(Path("experiments")/(k+".json")),k)["passed"]:
                raise ValueError("unverified")
    with open(HOME/"logs"/(code+".log"),"a") as log:
        p=subprocess.Popen(["nice","-n","15",sys.executable,"-B","full_eval.py",code],cwd=HOME,
                           stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    save_json(marker,dict(pid=p.pid))


def tick():
    if Path("STOP").exists():return 60
    state=load(HOME/"full/latest.json") or {"status":"ready"}
    if state["status"] in ("running","preflight") and not Path(f"/proc/{state['pid']}").exists():
        state["status"]="interrupted"
    pending=Path("outbox.json")
    payload=dict(arch=platform.machine(),status=state,receipt=load(pending))
    res=subprocess.run([str(HOME/"link.sh"),"poll"],input=json.dumps(payload),text=True,
                       capture_output=True,timeout=90,check=True)
    job=json.loads(res.stdout)
    if payload["receipt"] and not job:
        pending.unlink()
    if state["status"] in ("running","preflight") or not job or Path("STOP").exists():return 90
    key=job["key"]
    if key.startswith("full:"):
        code=key[5:]
        if code!="chunk32":
            from native_kernel import parse
            parse(code)
        run_model(code)
        return 30
    receipt=dispatch(key)
    if receipt:
        receipt["arch"]="aarch64"
        save_json(pending,receipt)
        return 1
    return 90


if __name__=="__main__":
    assert platform.machine()=="aarch64"
    lock=open("worker.lock","a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while True:
        try:
            delay=tick()
        except Exception as e:
            print(time.ctime(),type(e).__name__,str(e)[:100],flush=True)
            delay=90
        time.sleep(delay)

