"""Read-only live summary. No benchmark, model or message dispatch."""
import json
from pathlib import Path
import subprocess
import sys

if __name__=="__main__":
    if sys.platform=="win32":
        result=subprocess.run(["ssh","-T","-oBatchMode=yes","-oConnectTimeout=10",
                               "af3-controller","cd thesis-scnet && python3 -B scnet_status.py"],
                              check=True,capture_output=True)
        print(result.stdout.decode())
    else:
        import night, model_queue
        from diagnosis import analyze
        reply=night.remote(model_queue.PREFIX+"model-status")
        reply.check_returncode()
        root=Path(__file__).resolve().parent/"explore"
        recent=[]
        for p in sorted(root.glob("round-*.json"))[-6:]:
            row=json.loads(p.read_text())
            d=row["decision"]
            recent.append(dict(id=p.stem, key=row["key"],model=row.get("model",row["source"]),
                              outcome=d["outcome"],gain_pct=d.get("holdout",{}).get("gain_pct"),
                              findings=analyze(row)["findings"] if "holdout" in d else []))
        print(json.dumps(dict(full=json.loads(reply.stdout),recent=recent),indent=2))

