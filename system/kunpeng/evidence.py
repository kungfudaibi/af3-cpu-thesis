"""Offline SCNet receipt audit. No SSH, model or notification imports."""
import json
import math
import os
import statistics
import tempfile
from pathlib import Path

LENGTHS = (128, 384, 583)
PAIRS = 12


def paired(base, candidate):
    """Exact one-sided signed-rank tail and Hodges-Lehmann latency reduction."""
    if len(base) != PAIRS or len(candidate) != PAIRS:
        raise ValueError("expected 12 complete pairs")
    delta = [math.log(a) - math.log(b) for a, b in zip(base, candidate)]
    walsh = [(a + b) / 2 for i, a in enumerate(delta) for b in delta[i:]]
    gain = -100 * math.expm1(-statistics.median(walsh))
    # Double the midranks so tied observations need no floating-point bins.
    nonzero = [d for d in delta if d]
    magnitudes = [abs(d) for d in nonzero]
    observed = 0
    counts = {0: 1}
    for d in nonzero:
        rank = 1 + sum((x < abs(d)) + (x <= abs(d)) for x in magnitudes)
        if d > 0:
            observed += rank
        for score, count in list(counts.items()):
            counts[score + rank] = counts.get(score + rank, 0) + count
    p = sum(c for score, c in counts.items() if score >= observed) / 2**len(nonzero)
    return dict(p=p, gain_pct=gain, wins=sum(d > 0 for d in delta), pairs=PAIRS)


def medians(row, length, seed, keys):
    samples = row["samples_ms"]
    if (row["length"], row["seed"]) != (length, seed) or set(samples) != keys:
        raise ValueError("unexpected length, seed or thread set")
    result = {}
    for key, values in samples.items():
        if not isinstance(values, list) or len(values) != PAIRS or not all(
            type(x) in (int, float) and 0 < x < math.inf for x in values
        ):
            raise ValueError("invalid timing series")
        result[key] = statistics.median(values)
    if result != row["medians"]:
        raise ValueError("reported medians disagree with samples")
    return result


def audit(state):
    if state["status"] != "complete" or state["scope"] != "synthetic CPU SDPA":
        raise ValueError("not a complete SCNet receipt")
    extras = state.get("extras", "")
    if len(state["history"]) != 3 or (extras != "" and (
        not isinstance(extras, str) or len(extras) != 3 or set(extras) - set("357")
    )):
        raise ValueError("unexpected experiment design")
    decisions = []
    for i, h in enumerate(state["history"]):
        n = LENGTHS[i]
        keys = set("8462") | set(extras[i:i+1])
        screen = medians(h["initial"], n, 245, keys)
        winner = min(screen, key=screen.get)
        hold = medians(h["holdout"], n, 907, {"8", winner})
        old = winner if all(m[winner] / m["8"] <= .98 for m in (screen, hold)) else "8"
        if str(h["selected"]) != old:
            raise ValueError("reported selection disagrees with samples")
        result = dict(length=n, candidate=int(winner), original=int(old), selected=8,
                      reason="baseline_fastest")
        if winner != "8":
            samples = h["holdout"]["samples_ms"]
            result.update(paired(samples["8"], samples[winner]))
            if old == "8":
                result["reason"] = "median_gate"
            elif result["p"] > .05 or result["gain_pct"] < 2:
                result["reason"] = "uncertain"
            else:
                result.update(selected=int(winner), reason="paired_pass")
            result["gain_pct"] = round(result["gain_pct"], 8)
        result["ms"] = hold[str(result["selected"])]
        decisions.append(result)
    return decisions


def replay(root):
    reports = []
    cards = {}
    for path in sorted(root.glob("*.json")):
        try:
            state = json.loads(path.read_text(encoding="utf8"))
            if state.get("status") != "complete":
                continue
            decisions = audit(state)
            cards[path.name] = dict(start=state["start"], cores=state["cores"],
                                    torch=state["torch"], decisions=decisions)
            reports.append([[d["length"], h["initial"]["profile_ms"][0],
                             h["initial"]["medians"], h["holdout"]["medians"], dict(d, cores=state["cores"], start=state["start"])]
                            for h, d in zip(state["history"], decisions)])
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    reports.sort(key=lambda rows: rows[0][4]["start"])
    return reports, dict(sorted(cards.items(), key=lambda item: item[1]["start"]))


def remaining(reports):
    return ["".join(x for x in "357" if all(x not in row[i][2] for row in reports))
            for i in range(len(LENGTHS))]


def save_json(path, value):
    path.parent.mkdir(exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf8", newline="\n",
                                      delete=False)
    try:
        with tmp:
            json.dump(value, tmp, indent=2, allow_nan=False)
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def refresh(root):
    reports, cards = replay(root)
    choices = remaining(reports)
    summary = dict(remaining=dict(zip(LENGTHS, choices)), receipts=cards)
    target = root / "audit" / "latest.json"
    if not target.exists() or target.read_bytes() != json.dumps(summary, indent=2).encode():
        save_json(target, summary)
    return reports, choices


if __name__ == "__main__":
    reports, choices = refresh(Path(__file__).resolve().parent)
    print(f"{len(reports)} receipts, remaining {choices}")


