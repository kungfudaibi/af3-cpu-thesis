from pathlib import Path

def pressure():
    mem=Path("/sys/fs/cgroup/memory")
    stat=dict(s.split() for s in (mem/"memory.stat").read_text().splitlines())
    current=int((mem/"memory.usage_in_bytes").read_text())
    limit=int((mem/"memory.limit_in_bytes").read_text())
    return current-int(stat["total_inactive_file"])>min(limit-2*2**30,22*2**30)

def quota():
    cpu=Path("/sys/fs/cgroup/cpu")
    return [(cpu/("cpu.cfs_"+k+"_us")).read_text().strip() for k in ("quota","period")]

