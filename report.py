"""Show the What-If World leaderboard or summarize your own evaluations."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, stdev

REF = Path(__file__).resolve().parent / "reference"
METRICS = ("As", "Ap", "Ps", "Pp", "Es", "Ep", "Op", "sAvg", "APEO")


def load(name):
    with (REF / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return row["model"], int(row["run"]), row["pair_id"]


def check(value):
    if str(value) not in ("1", "0"):
        raise ValueError(f"Expected a binary decision, received {value!r}")
    return int(value)


def decisions(row):
    d = {a + "s": mean(check(row[f"{a}_single_score_{s}"]) for s in "AB") for a in "APE"}
    d.update({a + "p": check(row[f"{a}_paired_score"]) for a in "APEO"})
    d["sAvg"] = mean(d[a + "s"] for a in "APE")
    d["APEO"] = mean(d[a + "p"] for a in "APEO")
    return d


def summarize(rows):
    return {m: 100 * mean(r[m] for r in rows) for m in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, help="Summarize one or more judge JSONL files")
    parser.add_argument("--out", type=Path, help="Write a new CSV of full-precision pooled and per-run values")
    parser.add_argument("--group", choices=["domain", "primitive", "category", "intervention_type", "same_frame"])
    args = parser.parse_args()
    pairs = {r["pair_id"]: r for r in load("pairs.csv")}
    if args.input:
        rows = [json.loads(s) for p in args.input for s in p.read_text(encoding="utf-8").splitlines() if s.strip()]
        if len({(r["judge"], r["protocol"]) for r in rows}) != 1:
            raise ValueError("Supply nonempty evaluations from one judge and protocol at a time")
    else:
        rows = load("decisions.csv")
    seen = set()
    groups, overall = defaultdict(list), defaultdict(list)
    for r in rows:
        model, run, pid = k = key(r)
        if run < 1:
            raise ValueError("Run numbers start at one")
        if k in seen:
            raise ValueError(f"Duplicate assessment {k}")
        seen.add(k)
        pair = pairs[pid]
        group = pair[args.group] if args.group else "all"
        d = decisions(r)
        overall[model].append(d)
        groups[model, group, run].append(d)
        groups[model, group, 0].append(d)
    if not args.input:
        missing = {key(r) for r in load("exclusions.csv")}
        planned = {(model, run, pid) for model in overall for run in (1, 2, 3) for pid in pairs}
        if len(seen) != 8601 or len(missing) != 12 or missing & seen or missing | seen != planned:
            raise ValueError("Leaderboard coverage mismatch")
        ref = load("leaderboard_metrics.csv")
        computed = {model: summarize(vals) for model, vals in overall.items()}
        if len(ref) != 81 or any(round(computed[r["model"]][r["metric"]], 1) != float(r["paper"]) for r in ref):
            raise ValueError("Computed scores differ from the archived leaderboard metrics")
        print("Leaderboard verified (81 metric values). 8,601 scored comparisons, 12 exclusions, 3 flagged clips retained.")
    records = []
    for (model, group, run), values in sorted(groups.items()):
        run_values = [100 * mean(v["APEO"] for v in a) for (m, g, n), a in groups.items()
                      if m == model and g == group and n]
        sd = stdev(run_values) if not run and len(run_values) > 1 else ""
        records.append(dict(model=model, group=group, run=run or "pooled", n=len(values),
                            **summarize(values), run_sd_pp=sd))
    print("model  group  n  " + "  ".join(METRICS) + "  SD(pp)")
    for item in sorted(records, key=lambda r: -r["APEO"]):
        if item["run"] == "pooled":
            sd = item["run_sd_pp"]
            print(item["model"], item["group"], item["n"], *(f"{item[m]:.1f}" for m in METRICS),
                  "-" if sd == "" else f"{sd:.2f}")
    if args.input:
        for model, n in sorted({(m, n) for m, n, pid in seen}):
            print(f"{model} run {n}: {sum((model, n, pid) in seen for pid in pairs)}/{len(pairs)} pairs")
    if args.out:
        with args.out.open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=records[0])
            w.writeheader()
            w.writerows(records)


if __name__ == "__main__":
    main()
