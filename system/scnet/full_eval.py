"""Run pre-existing fixed CPU benchmarks, serialize with the SCNet microbenchmarks."""
from pathlib import Path
import hashlib, json, os, signal, subprocess, sys, time
from datetime import datetime, timezone
from contextlib import contextmanager

HOME=Path(__file__).resolve().parent
ROOT=HOME.parent
sys.path.insert(0,str(ROOT))
from evidence import save_json
from native_kernel import parse

PY=HOME/".venv/bin/python"
OUT=HOME/"full"
CASES=("37aa_2JO9","583aa_1CF3")
LIMITS=dict(coordinate_rmsd_angstrom=.02,max_coordinate_delta_angstrom=.1,ranking_delta=.001)


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024**2),b""):
            h.update(block)
    return h.hexdigest()


def verified(result):
    diffs=result["differences"]
    return (len(result["ranking"])==len(diffs)==5 and diffs.keys()==result["ranking"].keys()
            and all(all(0<=d[k]<=v for k,v in LIMITS.items()) for d in diffs.values()))


def guard():
    if (ROOT/"STOP").exists() or (HOME/"STOP").exists():
        raise InterruptedError("STOP")
    if int(Path("/sys/fs/cgroup/memory.current").read_text())>45*2**30:
        raise InterruptedError("memory pressure")


def invoke(args,log,timeout):
    guard()
    start=time.monotonic()
    with log.open("ab") as stream:
        p=subprocess.Popen([str(PY),"-u",*map(str,args)],stdout=stream,stderr=subprocess.STDOUT,
                           start_new_session=True)
        try:
            while p.poll() is None:
                guard()
                if time.monotonic()-start>timeout:
                    raise TimeoutError(str(log))
                time.sleep(2)
            if p.returncode:
                raise RuntimeError(f"exit {p.returncode}: {log}")
        finally:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGTERM)
                try: p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid,signal.SIGKILL)
                    p.wait()


def single(case,program,path,reference):
    path.mkdir()
    invoke([HOME/"instrument.py",program,"baseline",path/"metrics","--threads","8",
            "--json_path="+str(HOME/"processed"/(case+".json")),
            "--model_dir="+str(HOME/"weights"),"--norun_data_pipeline",
            "--output_dir="+str(path/"structures"),"--fastnn=false","--num_diffusion_samples=5"],
           path/"run.log",21600 if case==CASES[1] else 10800)
    args=[HOME/"assets/verify_output.py",path/"structures"]
    if reference:
        args+=["--baseline",reference/"structures"]
    with (path/"verification.json").open("w") as stream:
        subprocess.run([str(PY),*map(str,args)],stdout=stream,check=True,timeout=300)
    check=json.loads((path/"verification.json").read_text())
    valid=verified(check) if reference else len(check["ranking"])==5
    data=json.loads((path/"metrics/elapsed.json").read_text())
    dispatch=json.loads((path/"metrics/dispatch.json").read_text())
    if not data["elapsed_s"]>0 or dispatch["program"]!=program:
        raise ValueError("wrong measurement")
    if program!="stock" and not dispatch["calls"]:
        raise ValueError("no dispatch")
    return dict(**data,program=program,calls=dispatch["calls"],verified=valid,folder=path.name)


def objectives(a,b):
    import math
    for r in (a,b):
        if not all(math.isfinite(r[k]) and r[k]>0 for k in ("elapsed_s","peak_rss_kib")):
            raise ValueError("invalid measurement")
    t=b["elapsed_s"]/a["elapsed_s"]
    m=b["peak_rss_kib"]/a["peak_rss_kib"]
    return {"speed":t<=.98 and m<=1.02,"rss":m<=.90 and t<=1.02}


def judge(rows):
    if len(rows)!=4 or not all(r["verified"] for r in rows):
        raise ValueError("requires verified ABBA")
    a,b,c,d=rows
    if (a["program"]!=d["program"] or a["program"]!="stock" or b["program"]!=c["program"]
            or b["program"]=="stock" or not b["calls"] or not c["calls"]
            or len({r["torch"] for r in rows})!=1):
        raise ValueError("dispatch/order mismatch")
    ratios=[b["elapsed_s"]/a["elapsed_s"],c["elapsed_s"]/d["elapsed_s"]]
    f,r=objectives(a,b),objectives(d,c)
    wins=[name for name in f if f[name] and r[name]]
    return dict(reductions_pct=[100*(1-v) for v in ratios],both_pass=bool(wins),objectives=wins,
                rss_reductions_pct=[100*(1-b["peak_rss_kib"]/a["peak_rss_kib"]),100*(1-c["peak_rss_kib"]/d["peak_rss_kib"])])


def main(program):
    import fcntl
    if program not in ("sdpa","chunk32"):
        parse(program)
    os.chdir(HOME)
    os.umask(0o077)
    OUT.mkdir(exist_ok=True)
    os.environ.update(JAX_PLATFORMS="cpu",CUDA_VISIBLE_DEVICES="",HIP_VISIBLE_DEVICES="",
                      ROCR_VISIBLE_DEVICES="",OMP_NUM_THREADS="8",MKL_NUM_THREADS="8",
                      OPENBLAS_NUM_THREADS="1",PYTHONPATH=str(HOME/"src/xfold"),
                      XDG_CACHE_HOME=str(HOME/"cache"))
    lock=(ROOT/"run.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    guard()
    fixtures=sorted(OUT.glob("sdpa-*/state.json"))
    job=OUT/(program+"-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    job.mkdir()
    state=dict(job=job.name,program=program,pid=os.getpid(),cases={},status="preflight")
    def save():
        state["updated"]=datetime.now(timezone.utc).isoformat()
        save_json(job/"state.json",state)
        save_json(OUT/"latest.json",state)
    save()
    try:
        if digest(HOME/"weights/af3.bin")!="df8bbf2621f17dd3ee21c2a921e84a50bc2b80cdc0c7971cb915c2826fee1f9b":
            raise ValueError("weights")
        quota,period=Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota!="max" and int(quota)/int(period)<12:
            raise InterruptedError("quota")
        import cpu_select
        cores=cpu_select.choose()
        os.sched_setaffinity(0,cores)
        state.update(cores=cores,signature={str(p.relative_to(ROOT)):digest(p) for p in [
            HOME/"instrument.py",HOME/"requirements-resolved.txt",HOME/"assets/run_xfold_research.py",
            ROOT/"native_kernel.py",*(HOME/"processed"/(case+".json") for case in CASES)]})
        for case in CASES:
            rows=state["cases"][case]=[]
            reference=None
            if case==CASES[0] and program=="chunk32" and fixtures:
                # Reuse only the verified short quality fixture. Never reuse timing for 583.
                prior=fixtures[-1].parent
                meta=json.loads((prior/"state.json").read_text())
                if all(meta["signature"].get(k)==v for k,v in state["signature"].items()
                       if not k.endswith("instrument.py")):
                    ref=prior/"37aa_2JO9-0"
                    if meta["cases"].get(case) and meta["cases"][case][0]["verified"] and (ref/"verification.json").exists():
                        reference=ref
                        rows.append(dict(quality_fixture=str(ref),verified=True,program="stock"))
            for i,code in enumerate(("stock",program) if case==CASES[0] else ("stock",program,program,"stock")):
                if case==CASES[0] and i==0 and reference is not None:
                    continue
                state.update(status="running",case=case,arm=i,active=code)
                save()
                path=job/f"{case}-{i}"
                row=single(case,code,path,reference)
                rows.append(row)
                save()
                if not row["verified"]:
                    state["status"]="rejected_quality"
                    return
                reference=reference or path
                if case==CASES[1] and i==1 and not any(objectives(rows[0],row).values()):
                    state["status"]="rejected_first_pair"
                    return
        state["verdict"]=judge(rows)
        state["status"]="complete"
    except Exception as exc:
        state.update(status="yielded" if isinstance(exc,InterruptedError) else "failed",
                     error=str(exc)[:280])
        raise
    finally:
        save()


if __name__=="__main__":
    main(sys.argv[1])

