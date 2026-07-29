import csv
import random
from collections import defaultdict

random.seed(42)
DATA = "full_processed_data.csv"
PRIMS = ["Force/Degree", "Spatial Alignment", "Material/Medium",
         "Obstacle Configuration", "Temporal Sequencing", "Surface Friction"]
B = 10000

rows = list(csv.DictReader(open(DATA, encoding="utf-8")))
rows = [r for r in rows if not (r["model"] == "grok" and (
    (r["category"] == "cat_6" and r["scene_id"].strip() == "9") or
    (r["category"] == "cat_7" and r["scene_id"].strip() == "7")))]

clusters = defaultdict(list)
for r in rows:
    ap, pp, ep, op = (float(r[c]) for c in ("Ap", "Pp", "Ep", "Op"))
    clusters[(r["scene_id"], r["category"])].append(
        (r["primitive"], r["model"], (ap + pp + ep + op) / 4, op))
keys = list(clusters.keys())

def macro(pool):
    pm = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    for prim, model, pavg, op in pool:
        d = pm[prim][model]
        d[0] += pavg
        d[1] += op
        d[2] += 1
    out = {}
    for prim in PRIMS:
        ms = pm.get(prim, {})
        if not ms:
            out[prim] = (None, None)
            continue
        out[prim] = (sum(v[0] / v[2] for v in ms.values()) / len(ms) * 100,
                     sum(v[1] / v[2] for v in ms.values()) / len(ms) * 100)
    return out

point = macro([x for v in clusters.values() for x in v])
boots = {p: ([], []) for p in PRIMS}
for _ in range(B):
    pool = []
    for _ in range(len(keys)):
        pool.extend(clusters[keys[random.randrange(len(keys))]])
    st = macro(pool)
    for p in PRIMS:
        if st[p][0] is not None:
            boots[p][0].append(st[p][0])
            boots[p][1].append(st[p][1])

print("| Primitive | pAvg % [95% CI] | Op % [95% CI] |")
print("|---|---:|---:|")
for p in PRIMS:
    cells = []
    for m in range(2):
        v = sorted(boots[p][m])
        cells.append(f"{point[p][m]:.1f} [{v[int(0.025 * len(v))]:.1f}, {v[int(0.975 * len(v))]:.1f}]")
    print(f"| {p} | {cells[0]} | {cells[1]} |")
