"""Fixed single-card replay, invoked inside the BW1101 worker with DTK loaded."""
import hashlib
import json
from pathlib import Path
import subprocess


SOURCE = "1036c6a63f8cc08396b7ef96467e7a8bbfa97751acbb1f242ee4f0cfe4512485"
BINARY = "96a9b2093a636446da8d90eee235f48aea7b76d585587ee5f11539a6c4d28eb8"
ROOT = Path("/opt/run-verified/hygon")
SYS = Path("/sys/class/drm/renderD128/device")


def availability():
    if list(Path("/dev/dri").glob("renderD*")) != [Path("/dev/dri/renderD128")]:
        raise RuntimeError("expected one mapped render node")
    if "PCI_SLOT_NAME=0000:05:00.0" not in (SYS / "uevent").read_text().splitlines():
        raise RuntimeError("PCI mapping changed")
    busy, used, total = (int((SYS / name).read_text()) for name in
                         ("gpu_busy_percent", "mem_info_vram_used", "mem_info_vram_total"))
    if busy > 5 or total <= 0 or used > 64 * 1024**2:
        raise RuntimeError(f"card unavailable: {busy}% busy, {used} bytes used")
    return {"busy_percent":busy, "vram_used_bytes":used, "vram_total_bytes":total}


def main():
    for name, expected in [("store_merge.hip",SOURCE),("store_merge",BINARY)]:
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("installed replay digest mismatch")
    measurements = []
    for _ in range(3):
        before = availability()
        output = subprocess.check_output([str(ROOT / "store_merge"), "--pairs","24",
                                          "--reps","256","--warmup","128","--seeds","4"],
                                         text=True, timeout=45)
        record = json.loads(output)
        record["occupancy_before"] = before
        measurements.append(record)
    print(json.dumps({"source_sha256": SOURCE, "binary_sha256": BINARY,
                      "process_runs": measurements}))


if __name__ == "__main__":
    main()
