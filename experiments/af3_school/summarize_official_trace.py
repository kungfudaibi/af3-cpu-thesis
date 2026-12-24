"""Attribute XLA CPU trace events to exact HLO operation names and AF3 scopes."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys
import time

PHASE = re.compile(r"/(af3_(?:trunk|diffusion|confidence|distogram|smoke_matmul))/")
OP = re.compile(r"^\s*(?:ROOT\s+)?%([\w.-]+)\s*=")


def events(path):
    decoder = json.JSONDecoder()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        data = stream.read(65536)
        _, marker, data = data.partition('"traceEvents":[')
        if not marker:
            raise ValueError("No traceEvents array")
        while True:
            data = data.lstrip(" \r\n\t,")
            if data.startswith("]"):
                return
            try:
                item, end = decoder.raw_decode(data)
            except json.JSONDecodeError:
                chunk = stream.read(65536)
                if not chunk:
                    raise ValueError("Incomplete traceEvents array") from None
                data += chunk
            else:
                yield item
                data = data[end:]


def summarize(folder):
    hlo = folder / "hlo/jit_apply_fn.compiled_after_optimizations.txt"
    op_scopes = defaultdict(set)
    for line in hlo.read_text().splitlines():
        match = OP.match(line)
        if match:
            op_scopes[match[1]].update(PHASE.findall(line))
    durations = defaultdict(float)
    counts = defaultdict(int)
    overall = 0.0
    trace_windows = []
    for path in sorted((folder / "trace").rglob("*.trace.json.gz")):
        execution = []
        first_op = float("inf")
        last_op = float("-inf")
        op_count = 0
        for event in events(path):
            if event.get("ph") != "X":
                continue
            if event.get("name") == "af3_cpu_execute":
                overall += event["dur"]
                execution.append((event["ts"], event["dur"]))
            args = event.get("args", {})
            if args.get("hlo_module") != "jit_apply_fn" or not args.get("hlo_op"):
                continue
            first_op = min(first_op, event["ts"])
            last_op = max(last_op, event["ts"] + event["dur"])
            op_count += 1
            scopes = op_scopes.get(args["hlo_op"].lstrip("%"), set())
            phase = next(iter(scopes)) if len(scopes) == 1 else "unattributed"
            counts[phase] += 1
            durations[phase] += event["dur"]
        if len(execution) == 1 and execution[0][1] > 0 and op_count:
            begin, elapsed = execution[0]
            trace_windows.append({
                "first_hlo_event_offset_seconds": (first_op - begin) / 1e6,
                "last_hlo_event_end_offset_seconds": (last_op - begin) / 1e6,
                "tail_without_hlo_events_seconds": max(0.0, begin + elapsed - last_op) / 1e6,
                "hlo_events": op_count,
            })
    if not overall or not counts:
        raise ValueError("Trace has no synchronized runtime event or named HLO operation events")
    return {"synchronized_wall_seconds": overall / 1e6, "hlo_event_counts": dict(counts),
            "summed_hlo_event_seconds": {key: value / 1e6 for key, value in durations.items()},
            "attributed_event_fraction": 1 - counts["unattributed"] / sum(counts.values()),
            "trace_windows": trace_windows,
            "note": "Durations sum events and may overlap or nest. They are not phase wall times."}


def main():
    root = Path(sys.argv[1])
    if (root / "hlo").is_dir():
        print(json.dumps(summarize(root), indent=2, allow_nan=False))
        return
    deadline = time.monotonic() + 3900
    profiles = {}
    while time.monotonic() < deadline:
        report = root / "summary.json"
        status = json.loads(report.read_text()).get("status") if report.exists() else None
        for key in ("eigen-true", "eigen-false"):
            folder = root / key
            if key not in profiles and (folder / "capture.json").is_file():
                profiles[key] = summarize(folder)
                temporary = root / ".phase-events.json.tmp"
                temporary.write_text(json.dumps(profiles, indent=2, allow_nan=False) + "\n")
                temporary.replace(root / "phase-events.json")
        if status in {"complete", "failed"}:
            return
        time.sleep(15)
    raise TimeoutError("Timed out waiting for the AF3 trace captures")


if __name__ == "__main__":
    main()
