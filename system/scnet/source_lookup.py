"""Refresh public evidence without sending project data or executing fetched content."""
from pathlib import Path
import hashlib
import html
import json
import re
import time
import urllib.request
from evidence import save_json

SOURCE="https://raw.githubusercontent.com/pytorch/pytorch/v2.11.0/aten/src/ATen/native/cpu/FlashAttentionKernel.cpp"
PAPERS=["https://arxiv.org/abs/"+v for v in ("2205.14135","2307.08691")]


def lookup(item):
    url=item["url"] if item["url"] in PAPERS else SOURCE
    path=Path("explore/sources")/(url.split("/")[-1]+".json")
    if path.exists() and time.time()-path.stat().st_mtime<86400:
        return json.loads(path.read_text())
    try:
        with urllib.request.urlopen(url,timeout=18) as stream:
            raw=stream.read(500000)
        text=raw.decode()
        data=dict(sha256=hashlib.sha256(raw).hexdigest(),source=url)
        if url==SOURCE:
            data["tile_lines"]=[i for i,line in enumerate(text.splitlines(),1)
                                if "qSplitSize" in line or "kvSplitSize" in line][:8]
            data["features"]=[x for x in ("pack","parallel_for","gemm","transpose","Vectorized","softmax")
                              if x.lower() in text.lower()]
            if not data["tile_lines"]:
                raise ValueError("source mismatch")
        else:
            section=text.split('class="abstract mathjax">',1)[1].split("</blockquote>",1)[0]
            summary=html.unescape(re.sub("<[^>]*>"," ",section)).lower()
            data["keywords"]=[k for k in ("tiling","io","parallelism","memory","work partitioning",
                                           "gpu","occupancy","bandwidth") if k in summary]
        save_json(path,data)
        return data
    except Exception as exc:
        return dict(unavailable=type(exc).__name__)


def enrich(plan):
    for item in plan["research"]:
        item["retrieved"]=lookup(item)


