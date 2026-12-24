"""Bounded CPU SDPA experiments. The wire format contains only validated parameters."""
import math
import statistics

BASE = "8.0.0.0"
LENGTHS = (128, 384, 583)
AXES = ("threads", "batch", "query", "pack")
GRID = ((8, 6, 4, 5, 7, 3, 2), (0, 16, 32, 8, 4),
        (0, 64, 96, 128, 192, 256, 384), (0, 1, 2, 3))


def permitted(n):
    # Planning starts with the coarse grid. Allow model-designed intermediate tiles.
    return (GRID[0], (0, *range(4, 64, 2)), (0, *range(32, n, 8)), GRID[3])


def config(code, n):
    values = tuple(map(int, code.split(".")))
    if len(values) != 4 or any(x not in pool for x, pool in zip(values, permitted(n))):
        raise ValueError("invalid recipe")
    if values[2] >= n or code != ".".join(map(str, values)):
        raise ValueError("invalid tile or encoding")
    return values


def decode(key):
    length, a, b, trial = key.split("-")
    n = int(length)
    if length != str(n) or n not in LENGTHS or trial not in ("0", "1", "2"):
        raise ValueError("invalid workload")
    if b.startswith("k"):
        from native_kernel import parse
        parse(b)
        if a != BASE:
            raise ValueError("native requires stock baseline")
        return n, config(a,n), (8,0,0,b), int(trial), "native"
    left, right = config(a, n), config(b, n)
    changes = [k for k, x, y in zip(AXES, left, right) if x != y]
    if len(changes) != 1:
        raise ValueError("change exactly one variable")
    return n, left, right, int(trial), changes[0]


def assess(state, key):
    from evidence import paired
    n, a, b, t, axis = decode(key)
    if (state["status"] != "complete" or state["experiment"] != key
            or state["scope"] != "synthetic CPU SDPA" or len(state["history"]) != 2
            or len(set(state["cores"])) != 8):
        raise ValueError("receipt identity")
    if axis=="native":
        import hashlib
        from native_kernel import generate
        meta=state["native"]
        if (meta["sha256"]!=hashlib.sha256(generate(b[3]).encode()).hexdigest()
                or meta["calls"]<32 or len(meta["smoke"])!=6
                or any(not 0<=v<1e-4 for v in meta["smoke"])):
            raise ValueError("native evidence")
    verdict = dict(axis=axis, length=n, passed=True)
    for name, row, seed in zip(("screen", "holdout"), state["history"], (245, 907)):
        if (row["seed"] != seed + 1000*t or row["length"] != n or row["correct"] is not True
                or row["order"] != "alternating" or not row["base_profile"] or not row["candidate_profile"]):
            raise ValueError("incomplete evidence")
        x, y = row["base_ms"], row["candidate_ms"]
        if not all(type(v) in (int, float) and 0 < v < math.inf for v in x + y):
            raise ValueError("bad timing")
        d = paired(x, y)
        d.update(base_ms=statistics.median(x), candidate_ms=statistics.median(y))
        verdict[name] = d
        verdict["passed"] &= d["candidate_ms"] <= .98*d["base_ms"]
    h = verdict["holdout"]
    verdict["passed"] &= h["p"] <= .05 and h["gain_pct"] >= 2
    return verdict


def measure(state, check, save):
    import time
    import torch
    from torch.nn.functional import scaled_dot_product_attention as sdpa
    n, a, b, trial, _ = decode(state["experiment"])

    import hardware
    state["calibration"]=hardware.calibration()
    if isinstance(b[3],str):
        import native_kernel
        from pathlib import Path
        fn,state["native"]=native_kernel.build(b[3],Path(Path("latest").read_text()))
        state["native"]["smoke"]=native_kernel.smoke(fn)
        save()

    def run(cfg):
        _, batch, query, pack = cfg
        if isinstance(pack,str):
            return fn(q,k,v,bias)
        Q = q.contiguous() if pack in (1, 3) else q
        K, V = (k.contiguous(), v.contiguous()) if pack in (2, 3) else (k, v)

        def block(i):
            s = slice(i, i + (batch or 64))
            if not query:
                return sdpa(Q[s], K[s], V[s], attn_mask=bias)
            return torch.cat([sdpa(Q[s, :, j:j+query], K[s], V[s],
                                   attn_mask=bias[:, :, j:j+query])
                              for j in range(0, n, query)], dim=2)
        if batch:
            return torch.cat([block(i) for i in range(0, 64, batch)])
        if not query:
            return sdpa(Q, K, V, attn_mask=bias)
        return block(0)

    with torch.inference_mode():
        for seed in (245, 907):
            check()
            state["status"] = "profile" if seed == 245 else "holdout"
            save()
            seed += 1000*trial
            torch.manual_seed(seed)
            torch.set_num_threads(8)
            q, k, v = [torch.randn(64, n, 4, 32).transpose(1, 2) for _ in range(3)]
            bias = torch.randn(1, 4, n, n)*.1
            ref = sdpa(q, k, v, attn_mask=bias)
            row = dict(length=n, seed=seed, order="alternating", base_ms=[], candidate_ms=[])
            options = [("base", a), ("candidate", b)]
            for label, cfg in options:
                check()
                torch.set_num_threads(cfg[0])
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                    if isinstance(cfg[3],str):
                        with torch.profiler.record_function("scnet::native_sdpa"):
                            out = run(cfg)
                    else:
                        out = run(cfg)
                torch.testing.assert_close(out, ref, rtol=1e-5, atol=2e-6)
                row[label+"_max_error"] = (out - ref).abs().max().item()
                top = sorted(prof.key_averages(), key=lambda e: -e.self_cpu_time_total)
                row[label+"_profile"] = [[e.key, e.self_cpu_time_total/1000, e.count] for e in top[:6]]
                row[label+"_hardware"]=hardware.diagnose(lambda:run(cfg),n)
                run(cfg)
            row["correct"] = True
            for i in range(12):
                for label, cfg in options[::1 if i % 2 == 0 else -1]:
                    check()
                    torch.set_num_threads(cfg[0])
                    start = time.perf_counter()
                    result = run(cfg)
                    elapsed = time.perf_counter() - start
                    del result
                    row[label+"_ms"].append(elapsed*1000)
            state["history"].append(row)
    state["status"] = "complete"

