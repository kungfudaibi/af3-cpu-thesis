"""Run an agent-authored synthetic CPU experiment in an existing BW1100 image."""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path


RUNTIMES = {
    "jax": ("researcher/af3-v305-cpu:78618da", "/opt/af3-venv/bin/python"),
    "torch": ("researcher/af3-xfold-research:e53d831-cpu", "/opt/xfold-venv/bin/python"),
}
SSH = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3", "lab-bw1100"]
ROOT = "/data/researcher-af3-thesis-v305"
FIELDS = ("runtime", "question", "why", "gate", "program")
NATIVE_FIELDS = (*FIELDS[:-1], "case")
LEASE_BUSY = 75


def command(runtime, name):
    image, python = RUNTIMES[runtime]
    args = ["timeout", "-k", "8s", "90s", "docker", "run", "--rm", "-i",
            "--name", name, "--network=none", "--read-only", "--cap-drop=ALL",
            "--security-opt=no-new-privileges", "--user=65534:65534",
            "--pids-limit=96", "--memory=4g", "--memory-swap=4g",
            "--cpuset-cpus=0-3", "--cpuset-mems=0",
            "--tmpfs", "/tmp:rw,nosuid,nodev,size=256m", "--workdir=/tmp",
            "--ulimit", "core=0:0", "--env", "HOME=/tmp",
            "--env", "JAX_PLATFORMS=cpu", "--env", "CUDA_VISIBLE_DEVICES=-1",
            "--env", "OMP_NUM_THREADS=4", "--env", "MKL_NUM_THREADS=4",
            "--env", "OPENBLAS_NUM_THREADS=4", "--entrypoint", python, image, "-u", "-"]
    # Cleanup the exact named runner while still holding the machine-side lease.
    cleanup = shlex.join(["docker", "rm", "-f", name]) + " >/dev/null 2>&1 || true"
    # Reserve 75 for flock. A program returning 75 still used the CPU lease.
    child = (
        f"trap {shlex.quote(cleanup)} EXIT; {shlex.join(args)}; status=$?; "
        f'if [ "$status" -eq {LEASE_BUSY} ]; then '
        'printf "\\nProgram exited with status 75\\n" >&2; exit 1; fi; exit "$status"'
    )
    lock = ROOT + "/.opencode-research.lock"
    return shlex.join(["flock", "-n", "-E", str(LEASE_BUSY), lock, "bash", "-c", child])


def verify(proposal):
    if not isinstance(proposal, dict):
        raise ValueError("Expected an experiment object")
    fields = NATIVE_FIELDS if "case" in proposal else FIELDS
    if set(proposal) != set(fields):
        raise ValueError(f"Unexpected experiment fields. Expected {', '.join(fields)}")
    for field, limit in zip(fields, (8, 400, 1000, 400, 12000)):
        value = proposal[field]
        if not isinstance(value, str) or not value.strip() or len(value) > limit:
            raise ValueError(f"Invalid {field}")
    if proposal["runtime"] not in RUNTIMES:
        raise ValueError("Runtime must be jax or torch")
    if fields == FIELDS:
        compile(proposal["program"], "<experiment>", "exec")
    elif proposal["case"] not in {"2jo9", "1tce"}:
        raise ValueError("Unknown native profile input")
    elif os.environ.get("AF3_RESEARCH_NATIVE") != "1":
        raise ValueError("Native profiling is disabled for this session")


def run(proposal, directory, budget):
    verify(proposal)
    signature = json.dumps(proposal, ensure_ascii=False, sort_keys=True)
    identifier = hashlib.sha256((directory.name + signature).encode()).hexdigest()[:16]
    ledger = directory / "runs"
    ledger.mkdir(exist_ok=True)
    identity = ledger / identifier
    receipt = identity / "result.json"
    try:
        identity.mkdir()
    except FileExistsError:
        if receipt.is_file():
            return json.loads(receipt.read_text(encoding="utf-8"))
        return {"error": "An identical experiment was reserved but has no result", "id": identifier}
    for number in range(1, budget + 1):
        slot = ledger / f"{number:02d}"
        try:
            slot.mkdir()
            break
        except FileExistsError:
            continue
    else:
        identity.rmdir()
        raise ValueError("Compute budget exhausted")
    (slot / "experiment-id").write_text(identifier, encoding="ascii")
    (identity / "proposal.json").write_text(signature, encoding="utf-8")
    native = "case" in proposal
    if native:
        remote = shlex.join(["bash", ROOT + "/opencode-native-profile.sh",
                             proposal["runtime"], proposal["case"], identifier])
        payload = b""
        deadline = 1160
    else:
        remote = command(proposal["runtime"], "af3-opencode-" + identifier)
        payload = proposal["program"].encode()
        deadline = 120
    with tempfile.TemporaryFile() as output:
        try:
            proc = subprocess.run(
                [*SSH, remote], input=payload, stdout=output, stderr=subprocess.STDOUT,
                timeout=deadline, check=False,
            )
            code = proc.returncode
        except subprocess.TimeoutExpired:
            code = 124
        size = output.tell()
        output.seek(max(0, size - 12000))
        tail = output.read().decode(errors="replace")
    result = {
        "id": identifier, "proposal": proposal,
        "cpus": "0-9" if native else "0-3",
        "scope": "native-profile" if native else "synthetic",
        "image": RUNTIMES[proposal["runtime"]][0], "returncode": code, "output": tail,
    }
    retryable = code == LEASE_BUSY and not native
    if code == LEASE_BUSY:
        result["error"] = "CPU lease is busy"
    if retryable:
        result["retryable"] = True
    temporary = identity / "result.tmp"
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if retryable:
        # Retain the refusal without turning it into a consumed experiment slot.
        attempts = ledger / "busy"
        attempts.mkdir(exist_ok=True)
        archived = attempts / f"{identifier}-{uuid.uuid4().hex}"
        (slot / "experiment-id").unlink()
        slot.rmdir()
        identity.rename(archived)
        (archived / temporary.name).replace(archived / receipt.name)
        return result
    temporary.replace(receipt)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("budget", type=int, choices=range(1, 21))
    args = parser.parse_args()
    try:
        result = run(json.load(sys.stdin), args.directory, args.budget)
    except (ValueError, OSError, SyntaxError) as error:
        result = {"error": str(error)}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
