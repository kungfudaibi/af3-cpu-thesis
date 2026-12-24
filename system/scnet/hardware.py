"""Optional per-thread PMU counters. Never change host perf settings."""
import ctypes as C
import os
import platform
import struct
import time
from pathlib import Path


def counters(call):
    # Linux x86_64 perf_event_open, user-space counts for existing task threads.
    if platform.machine() != "x86_64":
        return {"unavailable":"unsupported architecture"}
    libc=C.CDLL(None,use_errno=True)
    fds=[]
    try:
        import fcntl
        for task in Path("/proc/self/task").iterdir():
            for event in range(4):
                attr=struct.pack("IIQQQQQ",0,64,event,0,0,0,1|32|64).ljust(64,b"\0")
                fd=libc.syscall(298,attr,int(task.name),-1,-1,0)
                if fd<0:
                    return {"unavailable":os.strerror(C.get_errno()),"event":event}
                fds.append(fd)
        for fd in fds:
            fcntl.ioctl(fd,0x2400,0)
        call()
        for fd in fds:
            fcntl.ioctl(fd,0x2401,0)
        counts=[int.from_bytes(os.read(fd,8),"little") for fd in fds]
        c,i,r,m=[sum(counts[j::4]) for j in range(4)]
        return dict(cycles=c,instructions=i,cache_references=r,cache_misses=m,
                    ipc=i/c if c else None,miss_fraction=m/r if r else None)
    except OSError as e:
        return {"unavailable":e.strerror}
    finally:
        for fd in fds:
            os.close(fd)


def diagnose(call,n):
    import torch
    import statistics
    call()
    pmu=counters(call)
    t=time.perf_counter()
    cpu=time.process_time()
    for _ in range(3):
        call()
    cpu=time.process_time()-cpu
    wall=time.perf_counter()-t
    per_call=wall/3
    return dict(pmu=pmu, cpu_seconds_per_wall=cpu/wall, diagnostic_ms=per_call*1000,
                qk_pv_gflops=4*64*4*n*n*32/per_call/1e9,
                minimum_io_gbps=(4*64*4*n*32+4*n*n)*4/per_call/1e9)


def calibration():
    import torch
    import statistics
    x=torch.ones(2**25)
    y=torch.empty_like(x)
    y.copy_(x)
    times=[]
    for _ in range(5):
        start=time.perf_counter()
        y.copy_(x)
        times.append(time.perf_counter()-start)
    return dict(copy_gbps=2*x.numel()*4/statistics.median(times)/1e9,
                copy_ms=[v*1000 for v in times],isa=torch.backends.cpu.get_cpu_capability(),
                cache={p.name:(p/"size").read_text().strip() for p in
                       Path(f"/sys/devices/system/cpu/cpu{min(os.sched_getaffinity(0))}/cache").glob("index*")})

