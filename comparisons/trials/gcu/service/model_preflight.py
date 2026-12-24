"""Read-only catalog of local, indexed DeepSeek-V4 safetensors checkpoints."""
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import time
from datetime import datetime, timezone

ROOT = Path("/workspace")
ARCH = "DeepseekV4ForCausalLM"
META_LIMIT = 16 << 20


def inside(path):
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(ROOT):
        raise ValueError("target outside expert workspace")
    return resolved


def read_json(path):
    with open_weight_file(path) as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > META_LIMIT:
            raise ValueError("unsupported metadata size or file type")
        return json.load(f)


def open_weight_file(path):
    fd = os.open(inside(path), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    try:
        actual = Path(os.readlink(f"/proc/self/fd/{fd}"))
        if not actual.is_relative_to(ROOT) or not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("unsupported metadata source")
        return os.fdopen(fd,"rb")
    except BaseException:
        os.close(fd)
        raise


def shard_names(path, deadline):
    with open_weight_file(path) as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size < 10:
            raise ValueError("missing weight data")
        n, = struct.unpack("<Q",f.read(8))
        if not 2 <= n <= META_LIMIT or n + 8 >= st.st_size:
            raise ValueError("incomplete or unsupported safetensors header")
        head = json.loads(f.read(n))
    if not isinstance(head,dict):
        raise ValueError("invalid safetensors metadata")
    names = set()
    size = st.st_size - 8 - n
    spans = []
    for key, value in head.items():
        if time.monotonic() > deadline:
            raise TimeoutError("scan deadline")
        if key == "__metadata__":
            continue
        lo, hi = value["data_offsets"]
        if type(lo) != int or type(hi) != int or not 0 <= lo <= hi <= size:
            raise ValueError("weight offset outside shard")
        shape = value.get("shape")
        dtype = value.get("dtype")
        if not isinstance(dtype,str) or not dtype or not isinstance(shape,list) or any(type(n)!=int or n<0 for n in shape):
            raise ValueError("invalid tensor shape or dtype")
        width = {"BOOL":1,"U8":1,"I8":1,"F16":2,"BF16":2,"F32":4,"I32":4,"I64":8}.get(dtype)
        if width and math.prod(shape)*width != hi-lo:
            raise ValueError("tensor byte count does not match header")
        names.add(key)
        spans.append((lo,hi))
    end=0
    for lo, hi in sorted(spans):
        if lo != end:
            raise ValueError("noncontiguous safetensors payload")
        end=hi
    if not names or end != size:
        raise ValueError("incomplete safetensors payload")
    return names, size


def candidate(folder, cfg, deadline):
    index = folder / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_json(index)["weight_map"]
        if not isinstance(weight_map,dict) or not 0 < len(weight_map) <= 1000000:
            raise ValueError("unsupported weight map")
        files = {}
        for tensor, name in weight_map.items():
            if not isinstance(name,str) or not re.fullmatch(r"[a-zA-Z0-9._-]+\.safetensors", name):
                raise ValueError("unsupported shard filename")
            files.setdefault(name,set()).add(tensor)
    else:
        files = {"model.safetensors":None}
    total = 0
    for name, expected in files.items():
        if time.monotonic() > deadline:
            raise TimeoutError("scan deadline")
        actual, size = shard_names(folder/name,deadline)
        if expected is not None and not expected.issubset(actual):
            raise ValueError("index tensors missing from shard")
        total += size
    return dict(path=str(folder), model_type=cfg["model_type"], architecture=ARCH,
                shards=len(files),weight_payload_bytes=total,indexed=index.is_file())


def scan():
    deadline = time.monotonic()+15
    result = dict(schema=1,node="s60",observed_at=datetime.now(timezone.utc).isoformat(),
                  scope="expert /workspace named volume only; no external model path mounted at provisioning",
                  status="blocked",candidates=[],checked_configs=0,visited_dirs=0,
                  unreadable_dirs=0,unknown_entries=0,matching_configs=0,observations=[])
    stack=[ROOT]
    count=0
    while stack:
        path=stack.pop()
        if time.monotonic()>deadline or count>=100000:
            result["unknown_entries"]+=1
            result["observations"].append("scan bound reached")
            break
        try:
            with os.scandir(path) as entries:
                result["visited_dirs"]+=1
                for ent in entries:
                    count+=1
                    if count>=100000 or time.monotonic()>deadline:
                        raise TimeoutError("scan bound reached")
                    file=Path(ent.path)
                    if ent.is_dir(follow_symlinks=False):
                        stack.append(file)
                    elif ent.name=="config.json":
                        result["checked_configs"]+=1
                        cfg=read_json(file)
                        if not isinstance(cfg,dict) or cfg.get("model_type")!="deepseek_v4" or ARCH not in (cfg.get("architectures") or []):
                            continue
                        result["matching_configs"]+=1
                        try:
                            result["candidates"].append(candidate(path,cfg,deadline))
                        except (OSError,ValueError,TypeError,KeyError,struct.error) as err:
                            result["unknown_entries"]+=1
                            result["observations"].append(f"incomplete or unreadable candidate {path}: {type(err).__name__}")
        except PermissionError:
            result["unreadable_dirs"]+=1
        except (OSError,ValueError,TypeError,KeyError) as err:
            result["unknown_entries"]+=1
            result["observations"].append(f"{path}: {type(err).__name__}")
    if result["candidates"]:
        result["status"]="available"
    elif result["unknown_entries"] or result["unreadable_dirs"]:
        result["status"]="unknown"
    result["observations"]=result["observations"][:12]
    result["limitations"]="No directory-symlink traversal. Validates indexed shard headers and payload lengths, without reading tensors, estimating KV capacity or asserting a loaded model."
    return result


if __name__=="__main__":
    print(json.dumps(scan()))
