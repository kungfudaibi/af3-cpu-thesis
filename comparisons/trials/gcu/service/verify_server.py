"""Restricted verifier for the single-GCU lab container."""
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import uuid

ROOT = Path("/opt/run-gcu")
MANIFEST = Path("/opt/run-gcu-release.json")
PCI = "0000:83:00.0"
SOCKET = "/bus/verify.sock"


def output(*args):
    return subprocess.check_output(args, text=True, timeout=12, stderr=subprocess.STDOUT)


def measure(command):
    choice = re.fullmatch(r"verify-gcu(-framework)?-(1|8|32)", command)
    if not choice:
        raise ValueError("unknown action")
    if os.geteuid() != 1000 or set(Path("/dev").glob("gcu*")) != {Path("/dev/gcu0"),Path("/dev/gcuctl")}:
        raise RuntimeError("unexpected device mapping or uid")
    release = json.loads(MANIFEST.read_text())
    if ROOT.stat().st_uid or ROOT.stat().st_mode & 0o022:
        raise RuntimeError("source directory writable")
    hashes = {}
    for path in ROOT.iterdir():
        if not path.is_file() or path.is_symlink() or path.stat().st_uid or path.stat().st_mode & 0o022:
            raise RuntimeError("invalid source file")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if hashes != release["source_sha256"]:
        raise RuntimeError("verification source digest mismatch")
    ident = output("/usr/bin/efsmi", "-L")
    query = output("/usr/bin/efsmi","-i","0","-q","-d","DEVICE,MEMORY,USAGE")
    pmon = output("/usr/bin/efsmi","pmon","-i","0","-c","1")
    devices = re.findall(r"^\s*\d+\s+.*?([0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.\d)", ident, re.M)
    idle = re.search(r"Used Size\s*:\s*0 MiB", query) and re.search(r"GCU Usage\s*:\s*0(?:\.0+)? %",query)
    processes = re.findall(r"^\s*0\s+(.+)$", pmon, re.M)
    healthy = re.search(r"Health\s*:\s*True\b", query)
    if devices != [PCI] or "ZIXIAOC200" not in query or not healthy or not idle or len(processes) != 1 or "no process running on" not in processes[0]:
        raise RuntimeError("assigned GCU unavailable or identity unverified")
    tag = uuid.uuid4().hex
    dest = Path("/tmp") / ("run-gcu-" + tag + ".json")
    runner = "framework_bench.py" if choice.group(1) else "bench.py"
    try:
        proc = subprocess.run(["/flagos/bin/python",str(ROOT/runner),"--tokens",choice.group(2),
                               "--pairs","24","--repetitions","64","--output",str(dest)],
                              cwd="/tmp", capture_output=True,timeout=150)
        if proc.returncode:
            raise RuntimeError("benchmark exited %s: %s" % (proc.returncode,proc.stderr.decode(errors="replace")[-400:]))
        raw = json.loads(dest.read_text())
    finally:
        dest.unlink(missing_ok=True)
    return dict(raw=raw,source_sha256=hashes,image=release["isolation"]["Image"],pci=PCI,
                container=release["container"],preflight=ident+query+pmon,run_id=tag,isolation=release["isolation"])


def main():
    Path(SOCKET).unlink(missing_ok=True)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        listener.bind(SOCKET)
        os.chmod(SOCKET,0o600)
        listener.listen(1)
        while True:
            conn,_ = listener.accept()
            with conn:
                conn.settimeout(8)
                try:
                    cmd = conn.makefile("rb").readline(64).decode("ascii").strip()
                    reply = measure(cmd)
                except Exception as exc:
                    reply = {"error":str(exc)[:600]}
                try:
                    conn.sendall((json.dumps(reply)+"\n").encode())
                except OSError:
                    pass


if __name__ == "__main__":
    main()
