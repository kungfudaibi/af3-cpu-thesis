"""Evidence checks for same-run synthetic CPU comparisons."""
from statistics import median
from policy import summarize, gate, choices


def evidence(job, records):
    receipt = records[job]
    data = summarize(job, receipt)
    if receipt.get("rows") != int(job.split("_")[0]):
        raise ValueError("row mismatch")
    for c in receipt["cases"]:
        key = c["mask"] + str(int(c["axis"]))
        if not isinstance(c["axis"], bool) or c["max_error"] < 0:
            raise ValueError("invalid case")
        ratios = [b/a for a,b in c["pairs_ms"]]
        data["cases"][key]["mad"] = median(abs(x-median(ratios)) for x in ratios)
    return data


def compare(parent, trial):
    if parent["job"].split("_")[-1] != trial["job"].split("_")[-1]:
        raise ValueError("seed mismatch")
    delta = 100*(1-trial["score"]/parent["score"])
    noise_clear = all(
        parent["cases"][key]["ratio"] - trial["cases"][key]["ratio"] >
        2*(parent["cases"][key]["mad"] + trial["cases"][key]["mad"])
        for key in ("mixed0", "mixed1"))
    return dict(reduction_pct=round(delta,4), gate=gate(parent,trial),
                noise_clear=noise_clear, scope="synthetic module only")


def options(parent, records, history):
    seen = set(records) | {x["job"] for x in history}
    return choices(parent,seen)


def promoted(check, review, critic):
    return (check["gate"] and check["noise_clear"] and
            review["choice"]=="accept" and critic["choice"]=="support")


