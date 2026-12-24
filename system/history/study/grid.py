import json
import sys
import time
from statistics import median
from unittest.mock import patch

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from torch.nn.functional import scaled_dot_product_attention as sdpa
from xfold import fastnn
from xfold.fastnn.attention import dot_product_attention_torch
from xfold.nn.attention import GridSelfAttention

job = sys.argv[1]
rows, mode, seed = job.split('_')
rows = int(rows)
assert mode in ('where', 'copy', 'reuse', 'pack', 'buffer')
assert rows in (16,32,48,64,96,128,192,256,320,384,512,583)
torch.set_num_threads(10)
torch.set_num_interop_threads(1)
torch.manual_seed(int(seed))


def candidate(q, k, v, mask, bias):
    prepared = bias.contiguous()[None]
    valid = mask.bool()
    empty = ~valid.any(-1)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        if valid.all():
            return sdpa(q, k, v, attn_mask=prepared)
        shared = valid.any(0)
        if torch.equal(valid, (~empty[:, None]) & shared):
            out = sdpa(q, k, v, attn_mask=prepared.masked_fill(~shared, -1e9))
        else:
            blocks = []
            if mode == 'buffer':
                out = torch.empty_like(q)
            if mode == 'pack':
                q, k, v = (a.contiguous() for a in (q, k, v))
            if mode == 'reuse':
                sentinel = prepared.new_tensor(-1e9)
                workspace = prepared.new_empty((rows, *prepared.shape[1:]))
            for i in range(0, len(q), rows):
                s = slice(i, i + rows)
                selected = valid[s, None, None, :]
                if mode == 'copy':
                    additive = prepared.expand(len(selected), -1, -1, -1).clone()
                    additive.masked_fill_(~selected, -1e9)
                elif mode == 'reuse':
                    additive = torch.where(selected, prepared, sentinel, out=workspace[:len(selected)])
                else:
                    additive = torch.where(selected, prepared, -1e9)
                block = sdpa(q[s], k[s], v[s], attn_mask=additive)
                if mode == 'buffer':
                    out[s] = block
                else:
                    blocks.append(block)
                del additive, block
            if mode != 'buffer':
                out = torch.cat(blocks)
        out[empty] = v[empty].mean(-2, keepdim=True)
        return out


@torch.inference_mode()
def run(n=583):
    x = torch.randn(n, n, 128)
    keep = torch.arange(n) < n - 37
    mixed = torch.rand(n, n) > .1
    mixed[0] = False
    results = []
    for axis in (False, True):
        module = GridSelfAttention(transpose=axis).eval()
        for kind, mask in [('mixed', mixed), ('padded', keep[:, None] & keep),
                           ('full', torch.ones_like(mixed))]:
            def test(i):
                fn = (dot_product_attention_torch, candidate)[i]
                with patch.object(fastnn, 'dot_product_attention', fn):
                    start = time.perf_counter()
                    y = module(x, mask)
                    return (time.perf_counter() - start) * 1000, y

            ref = test(0)[1]
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
                got = test(1)[1]
            op = 'aten::_scaled_dot_product_flash_attention_for_cpu'
            assert op in {e.key for e in p.key_averages()}
            profile = sorted([(e.key, round(e.self_cpu_time_total / 1000, 4))
                              for e in p.key_averages() if e.self_cpu_time_total > 0],
                             key=lambda x: -x[1])[:15]
            torch.testing.assert_close(got, ref, rtol=1e-5, atol=2e-6)
            error = (got - ref).abs().max().item()
            del got, ref
            pairs = []
            for i in range(4):
                pair = [0, 0]
                for j in (i % 2, 1 - i % 2):
                    pair[j] = test(j)[0]
                pairs.append(pair)
            item = dict(profile_ms=profile, axis=axis, mask=kind, max_error=error, kernel=op, pairs_ms=pairs,
                        ratio=median(b/a for a, b in pairs))
            print(json.dumps(item), flush=True)
            results.append(item)
    print(json.dumps(dict(job=job, rows=rows, cases=results)))


@torch.inference_mode()
def smoke():
    global mode, rows
    original = mode, rows
    rng = torch.Generator().manual_seed(701)
    q, k, v = [torch.randn(35,35,4,32,generator=rng).transpose(1,2) for _ in range(3)]
    bias = torch.randn(35,35,4,generator=rng).permute(2,0,1)
    mask = torch.rand(35,35,generator=rng) > .1
    mask[0] = False
    ref = dot_product_attention_torch(q,k,v,mask,bias)
    rows = 16
    for mode in ("where","reuse","pack","copy","buffer"):
        torch.testing.assert_close(candidate(q,k,v,mask,bias),ref,rtol=1e-5,atol=2e-6)
    mode, rows = original
    print("5 smoke checks passed",flush=True)

smoke()
run()

