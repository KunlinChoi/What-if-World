
from __future__ import annotations

import io
import sys
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import zlib
from math import comb

def scope_seed(*parts) -> int:
    return SEED + zlib.crc32("|".join(str(p) for p in parts).encode()) % 100000

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

def mcnemar_exact_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)

DATA = Path("full_processed_data.csv")
OUT = Path(".")

CONTENT_FILTERED_PAIRS = {("grok", "cat_6", "9"), ("grok", "cat_7", "7")}

MODELS = ["cogvideo", "cosmos", "grok", "hunyuan", "kling", "seedance15", "seedance2", "veo", "wan"]
OPEN_SOURCE = {"cogvideo", "cosmos", "hunyuan", "wan"}
CLOSED_SOURCE = {"grok", "kling", "seedance15", "seedance2", "veo"}

MODEL_DISPLAY = {
    "cogvideo": "CogVideoX", "cosmos": "Cosmos-Predict2", "grok": "Grok Imagine",
    "hunyuan": "HunyuanVideo-1.5", "kling": "Kling 3.0", "seedance15": "Seedance 1.5",
    "seedance2": "Seedance 2.0", "veo": "Veo 3.1", "wan": "Wan2.2",
}

SMALL_N_CATS = {
    "cat_5", "cat_6", "cat_7", "cat_8",
    "cat_13", "cat_14", "cat_15",
    "cat_2_simple_accel", "cat_2_simple_brake",
}

METRICS = ["pAvg", "Ap", "Pp", "Ep", "Op", "Ps", "sAvg"]
B = 10_000
SEED = 42
CI_LEVEL = 0.95

def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    key = list(zip(df["model"], df["category"].astype(str),
                   df["scene_id"].astype(str).str.strip()))
    df = df[[k not in CONTENT_FILTERED_PAIRS for k in key]].reset_index(drop=True)
    df["pAvg"] = df[["Ap", "Pp", "Ep", "Op"]].mean(axis=1, skipna=True)
    df["sAvg"] = df[["As", "Ps", "Es"]].mean(axis=1, skipna=True)
    df["cluster"] = df["scene_id"].astype(str) + "|" + df["category"].astype(str)
    return df

def build_matrices(df: pd.DataFrame):
    clusters = np.sort(df["cluster"].unique())
    cluster_meta = (df[["cluster", "category", "primitive"]]
                    .drop_duplicates("cluster")
                    .set_index("cluster")
                    .reindex(clusters))
    cluster_cat = cluster_meta["category"].to_numpy()
    cluster_prim = cluster_meta["primitive"].to_numpy()
    model_index = {m: i for i, m in enumerate(MODELS)}

    matrices = {}
    for metric in METRICS:
        pivot = df.pivot_table(index="cluster", columns="model",
                               values=metric, aggfunc="first")
        pivot = pivot.reindex(index=clusters, columns=MODELS)
        matrices[metric] = pivot.to_numpy(dtype=float)
    return clusters, cluster_cat, cluster_prim, model_index, matrices

def draw_indices(n_clusters_in_scope: int, B: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_clusters_in_scope, size=(B, n_clusters_in_scope))

def boot_model_means(metric_matrix: np.ndarray, scope_mask: np.ndarray,
                     B: int, seed: int) -> np.ndarray:
    scope = metric_matrix[scope_mask]
    n_s = scope.shape[0]
    if n_s == 0:
        return np.full((B, metric_matrix.shape[1]), np.nan)
    idx = draw_indices(n_s, B, seed)
    gathered = scope[idx]
    return np.nanmean(gathered, axis=1)

def percentile_ci(vals: np.ndarray, level: float = CI_LEVEL):
    lo = np.percentile(vals, (1 - level) / 2 * 100, axis=0)
    hi = np.percentile(vals, (1 + level) / 2 * 100, axis=0)
    return lo, hi

def bootstrap_p_two_sided(boot_diff: np.ndarray) -> float:
    B_ = len(boot_diff)
    p_pos = (np.sum(boot_diff <= 0) + 1) / (B_ + 1)
    p_neg = (np.sum(boot_diff >= 0) + 1) / (B_ + 1)
    return float(min(1.0, 2 * min(p_pos, p_neg)))

def g6_headline(mats, clusters, cluster_prim, cluster_cat, model_index,
                df_raw: pd.DataFrame) -> pd.DataFrame:
    rows = []

    hun_idx = model_index["hunyuan"]
    Ps_col = mats["Ps"][:, hun_idx]
    Pp_col = mats["Pp"][:, hun_idx]
    n = len(Ps_col)
    idx = draw_indices(n, B, SEED)
    boot_diff = np.nanmean(Ps_col[idx], axis=1) - np.nanmean(Pp_col[idx], axis=1)
    lo, hi = percentile_ci(boot_diff)
    point = np.nanmean(Ps_col) - np.nanmean(Pp_col)
    ps_arr = Ps_col
    pp_arr = Pp_col
    valid = ~np.isnan(ps_arr) & ~np.isnan(pp_arr)
    p = ps_arr[valid].astype(int); q = pp_arr[valid].astype(int)
    n10 = int(np.sum((p == 1) & (q == 0)))
    n01 = int(np.sum((p == 0) & (q == 1)))
    rows.append({
        "claim": "Contrastive bottleneck (Hunyuan Ps - Pp)",
        "point_pp": point * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100,
        "n_pairs": int(valid.sum()),
        "test": f"paired cluster bootstrap + McNemar exact (n10={n10}, n01={n01})",
        "p_value": mcnemar_exact_p(n10, n01),
        "significant": "YES" if lo > 0 else "NO",
    })

    closed_cols = np.array([model_index[m] for m in MODELS if m in CLOSED_SOURCE])
    open_cols = np.array([model_index[m] for m in MODELS if m in OPEN_SOURCE])
    pav = mats["pAvg"]
    closed_per_cluster = np.nanmean(pav[:, closed_cols], axis=1)
    open_per_cluster = np.nanmean(pav[:, open_cols], axis=1)
    n = len(closed_per_cluster)
    idx = draw_indices(n, B, SEED + 1)
    boot_diff = (np.nanmean(closed_per_cluster[idx], axis=1)
                 - np.nanmean(open_per_cluster[idx], axis=1))
    lo, hi = percentile_ci(boot_diff)
    point = np.nanmean(closed_per_cluster) - np.nanmean(open_per_cluster)
    rows.append({
        "claim": "Closed - Open (pAvg gap)",
        "point_pp": point * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100,
        "n_pairs": n,
        "test": "paired cluster bootstrap (scene resampled once, both tiers on that scene)",
        "p_value": bootstrap_p_two_sided(boot_diff),
        "significant": "YES" if lo > 0 else "NO",
    })

    grok_idx = model_index["grok"]
    op_col = mats["Op"][:, grok_idx]
    accel_by_scene = {c.split("|")[0]: op_col[i]
                      for i, c in enumerate(clusters) if cluster_cat[i] == "cat_1_accel"}
    brake_by_scene = {c.split("|")[0]: op_col[i]
                      for i, c in enumerate(clusters) if cluster_cat[i] == "cat_1_brake"}
    shared = sorted(s for s in accel_by_scene if s in brake_by_scene
                    and not np.isnan(accel_by_scene[s])
                    and not np.isnan(brake_by_scene[s]))
    a_vals = np.array([accel_by_scene[s] for s in shared])
    b_vals = np.array([brake_by_scene[s] for s in shared])
    n_sc = len(shared)
    idx = draw_indices(n_sc, B, SEED + 2)
    boot_diff = a_vals[idx].mean(axis=1) - b_vals[idx].mean(axis=1)
    lo, hi = percentile_ci(boot_diff)
    point = a_vals.mean() - b_vals.mean()
    n10 = int(np.sum((a_vals == 1) & (b_vals == 0)))
    n01 = int(np.sum((a_vals == 0) & (b_vals == 1)))
    rows.append({
        "claim": "Grok Long-Accel - Long-Brake (Op)",
        "point_pp": point * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100,
        "n_pairs": n_sc,
        "test": (f"paired scene bootstrap + McNemar exact "
                 f"({int(a_vals.sum())}/{n_sc} vs {int(b_vals.sum())}/{n_sc}, "
                 f"same {n_sc} scenes)"),
        "p_value": mcnemar_exact_p(n10, n01),
        "significant": "YES" if lo > 0 else "NO",
    })

    op = mats["Op"]
    fd_mask = cluster_prim == "Force/Degree"
    sf_mask = cluster_prim == "Surface Friction"
    fd_per_cluster = np.nanmean(op[fd_mask], axis=1)
    sf_per_cluster = np.nanmean(op[sf_mask], axis=1)
    n_fd, n_sf = len(fd_per_cluster), len(sf_per_cluster)
    idx_fd = draw_indices(n_fd, B, SEED + 4)
    idx_sf = draw_indices(n_sf, B, SEED + 5)
    boot_diff = fd_per_cluster[idx_fd].mean(axis=1) - sf_per_cluster[idx_sf].mean(axis=1)
    lo, hi = percentile_ci(boot_diff)
    point = fd_per_cluster.mean() - sf_per_cluster.mean()
    rows.append({
        "claim": "Force/Degree - Surface Friction (Op, primitive-level)",
        "point_pp": point * 100, "ci_lo_pp": lo * 100, "ci_hi_pp": hi * 100,
        "n_pairs": n_fd + n_sf,
        "test": "cluster bootstrap on (scene,category); primitives are disjoint scene sets",
        "p_value": bootstrap_p_two_sided(boot_diff),
        "significant": "YES" if lo > 0 else "NO",
    })

    return pd.DataFrame(rows)

def per_primitive_ci(mats, clusters, cluster_prim, model_index) -> pd.DataFrame:
    rows = []
    primitives = sorted(set(cluster_prim.tolist()) - {"nan", "Unknown", None})
    metrics_to_report = ["pAvg", "Op", "Pp"]
    for prim in primitives:
        if prim is None or (isinstance(prim, float) and np.isnan(prim)):
            continue
        mask = cluster_prim == prim
        n_scope = int(mask.sum())
        for metric in metrics_to_report:
            mat = mats[metric]
            boot = boot_model_means(mat, mask, B, scope_seed(prim, metric))
            point = np.nanmean(mat[mask], axis=0)
            lo, hi = percentile_ci(boot)
            for m, idx in model_index.items():
                if np.isnan(point[idx]):
                    continue
                rows.append({
                    "primitive": prim,
                    "model": MODEL_DISPLAY[m],
                    "metric": metric,
                    "n_pairs": n_scope,
                    "point_pct": point[idx] * 100,
                    "ci_lo_pct": lo[idx] * 100,
                    "ci_hi_pct": hi[idx] * 100,
                    "ci_width_pp": (hi[idx] - lo[idx]) * 100,
                })
    return pd.DataFrame(rows)

def concession_list(mats, clusters, cluster_cat, model_index) -> pd.DataFrame:
    rows = []
    pav = mats["pAvg"]
    for cat in sorted(SMALL_N_CATS):
        mask = cluster_cat == cat
        n = int(mask.sum())
        if n == 0:
            continue
        idx = draw_indices(n, B, scope_seed(cat))
        sub = pav[mask]
        gathered = sub[idx]
        boot_means = np.nanmean(gathered, axis=1)
        point_means = np.nanmean(sub, axis=0)
        for mi, mj in combinations(MODELS, 2):
            i, j = model_index[mi], model_index[mj]
            if np.isnan(point_means[i]) or np.isnan(point_means[j]):
                continue
            diff = boot_means[:, i] - boot_means[:, j]
            lo, hi = percentile_ci(diff)
            covers_zero = bool(lo <= 0 <= hi)
            rows.append({
                "subcategory": cat,
                "n_per_model": n,
                "model_i": MODEL_DISPLAY[mi],
                "model_j": MODEL_DISPLAY[mj],
                "diff_pp": (point_means[i] - point_means[j]) * 100,
                "ci_lo_pp": lo * 100,
                "ci_hi_pp": hi * 100,
                "p_boot_two_sided": bootstrap_p_two_sided(diff),
                "concede_to_qualitative": covers_zero,
            })
    return (pd.DataFrame(rows)
            .sort_values(["subcategory", "concede_to_qualitative", "diff_pp"],
                         ascending=[True, False, False]))

def _kendall_tau(a: np.ndarray, b: np.ndarray) -> float:
    n = len(a)
    concordant = discordant = tie_a = tie_b = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[i] - a[j]; db = b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                tie_a += 1; continue
            if db == 0:
                tie_b += 1; continue
            if (da > 0) == (db > 0):
                concordant += 1
            else:
                discordant += 1
    denom = np.sqrt((concordant + discordant + tie_a) * (concordant + discordant + tie_b))
    return 0.0 if denom == 0 else (concordant - discordant) / denom

def rank_stability_from_boot(boot_means: np.ndarray, point_means: np.ndarray,
                             model_names: list[str]) -> dict:
    valid_idx = np.where(~np.isnan(point_means))[0]
    boot_v = boot_means[:, valid_idx]
    point_v = point_means[valid_idx]
    m_names = [model_names[i] for i in valid_idx]
    boot_v = np.where(np.isnan(boot_v), -np.inf, boot_v)

    point_rank = np.argsort(-point_v)
    point_ordering = [m_names[i] for i in point_rank]
    point_top1 = point_ordering[0]
    point_top3 = set(point_ordering[:3])
    point_rank_of_model = np.empty(len(m_names), dtype=int)
    for pos, mi in enumerate(point_rank):
        point_rank_of_model[mi] = pos

    B_ = boot_v.shape[0]
    boot_ranks = np.argsort(-boot_v, axis=1)
    boot_top1_idx = boot_ranks[:, 0]
    top1_hits = int(np.sum(np.array(m_names)[boot_top1_idx] == point_top1))
    top1_counter = {}
    unique, counts = np.unique(boot_top1_idx, return_counts=True)
    for u, c in zip(unique, counts):
        top1_counter[m_names[u]] = int(c) / B_

    taus = np.empty(B_)
    boot_rank_of_model = np.empty(len(m_names), dtype=int)
    for b in range(B_):
        rr = boot_ranks[b]
        for pos, mi in enumerate(rr):
            boot_rank_of_model[mi] = pos
        taus[b] = _kendall_tau(point_rank_of_model, boot_rank_of_model)

    top3_sets = [set(rr[:3].tolist()) for rr in boot_ranks]
    point_top3_idx = set(point_rank[:3].tolist())
    jaccards = np.array([len(point_top3_idx & s) / len(point_top3_idx | s)
                         for s in top3_sets])

    return {
        "point_top1": MODEL_DISPLAY.get(point_top1, point_top1),
        "point_top3": " > ".join(MODEL_DISPLAY.get(m, m) for m in point_ordering[:3]),
        "top1_retention_pct": 100 * top1_hits / B_,
        "top1_distribution": {MODEL_DISPLAY.get(m, m): v for m, v in top1_counter.items()},
        "mean_kendall_tau": float(np.mean(taus)),
        "median_kendall_tau": float(np.median(taus)),
        "mean_top3_jaccard": float(np.mean(jaccards)),
    }

def rank_stability(mats, cluster_prim, model_index) -> pd.DataFrame:
    rows = []
    all_mask = np.ones(mats["pAvg"].shape[0], dtype=bool)

    for metric in ["pAvg", "Op"]:
        mat = mats[metric]
        boot = boot_model_means(mat, all_mask, B, scope_seed("pooled", metric))
        point = np.nanmean(mat, axis=0)
        r = rank_stability_from_boot(boot, point, MODELS)
        r["scope"] = "Pooled (all primitives)"; r["metric"] = metric
        rows.append(r)

    primitives = sorted(set(cluster_prim.tolist()) - {"nan", "Unknown", None})
    for prim in primitives:
        if prim is None or (isinstance(prim, float) and np.isnan(prim)):
            continue
        mask = cluster_prim == prim
        mat = mats["pAvg"]
        boot = boot_model_means(mat, mask, B, scope_seed(prim, "pAvg"))
        point = np.nanmean(mat[mask], axis=0)
        r = rank_stability_from_boot(boot, point, MODELS)
        r["scope"] = f"Primitive={prim}"; r["metric"] = "pAvg"
        rows.append(r)

    return pd.DataFrame([{
        "scope": r["scope"], "metric": r["metric"],
        "point_top1": r["point_top1"], "point_top3": r["point_top3"],
        "top1_retention_pct": r["top1_retention_pct"],
        "mean_kendall_tau": r["mean_kendall_tau"],
        "median_kendall_tau": r["median_kendall_tau"],
        "mean_top3_jaccard": r["mean_top3_jaccard"],
        "top1_distribution": r["top1_distribution"],
    } for r in rows])

def main():
    t0 = time.time()
    print(f"[experiment_c] loading {DATA}", flush=True)
    df = load()
    clusters, cluster_cat, cluster_prim, model_index, mats = build_matrices(df)
    print(f"[experiment_c] {len(df)} rows | {len(clusters)} clusters | "
          f"{len(MODELS)} models | B={B}", flush=True)
    print(f"[experiment_c] build_matrices took {time.time()-t0:.2f}s", flush=True)

    t = time.time()
    g6 = g6_headline(mats, clusters, cluster_prim, cluster_cat, model_index, df)
    (OUT / "rebuttal_G6_headline.csv").write_text(g6.to_csv(index=False), encoding="utf-8")
    print(f"\n[experiment_c] G6 done in {time.time()-t:.2f}s", flush=True)
    print(g6.to_string(index=False))

    t = time.time()
    prim = per_primitive_ci(mats, clusters, cluster_prim, model_index)
    (OUT / "rebuttal_primitive_ci.csv").write_text(prim.to_csv(index=False), encoding="utf-8")
    print(f"\n[experiment_c] per-primitive CI: {len(prim)} rows in {time.time()-t:.2f}s")

    t = time.time()
    conc = concession_list(mats, clusters, cluster_cat, model_index)
    (OUT / "rebuttal_concession_list.csv").write_text(conc.to_csv(index=False), encoding="utf-8")
    n_cede = int(conc["concede_to_qualitative"].sum())
    print(f"[experiment_c] concession list: {n_cede}/{len(conc)} cede-to-qualitative "
          f"in {time.time()-t:.2f}s")

    t = time.time()
    stab = rank_stability(mats, cluster_prim, model_index)
    (OUT / "rebuttal_rank_stability.csv").write_text(stab.to_csv(index=False), encoding="utf-8")
    print(f"\n[experiment_c] rank stability in {time.time()-t:.2f}s")
    print(stab[["scope", "metric", "point_top1", "top1_retention_pct",
                "mean_kendall_tau", "mean_top3_jaccard"]].to_string(index=False))

    lines = []
    R = lines.append
    R("# Experiment C — Bootstrap CI + Ranking Stability (rebuttal)")
    R("")
    R(f"- Resampling unit: prompt-pair cluster `(scene_id, category)` — {len(clusters)} clusters.")
    R(f"- Bootstrap replicates B = {B}; seed = {SEED}; {int(CI_LEVEL*100)}% percentile CI.")
    R("- Same scene resampled together across models (cluster bootstrap) to avoid overstating precision.")
    R("- Paired statistics use paired resample; McNemar exact for the contrastive bottleneck and the Grok extremum (same 18 scenes).")
    R("")
    R("## Table G6 — Main claims with paired bootstrap CIs")
    R("")
    R("| Claim | Point | 95% CI | n | Test | p | Significant |")
    R("|---|---|---|---|---|---|---|")
    for _, r in g6.iterrows():
        R(f"| {r['claim']} | {r['point_pp']:+.2f} pp | "
          f"[{r['ci_lo_pp']:+.2f}, {r['ci_hi_pp']:+.2f}] | "
          f"{int(r['n_pairs'])} | {r['test']} | "
          f"{r['p_value']:.2e} | {r['significant']} |")
    R("")
    R("## Ranking stability (diagnostic — no ✓/✗)")
    R("")
    R("| Scope | Metric | Point top-1 | Top-1 retention | Mean Kendall τ | Top-3 Jaccard |")
    R("|---|---|---|---|---|---|")
    for _, r in stab.iterrows():
        R(f"| {r['scope']} | {r['metric']} | {r['point_top1']} | "
          f"{r['top1_retention_pct']:.1f}% | {r['mean_kendall_tau']:.3f} | "
          f"{r['mean_top3_jaccard']:.3f} |")
    R("")
    R("## Concession list (small-n subcategories, pAvg differences)")
    R("")
    R(f"- **{n_cede}** of **{len(conc)}** pairwise (model_i, model_j) diffs on "
      f"n≤15 buckets have 95% CI covering 0.")
    R(f"- In the revised paper, gray these cells in Table 12 and downgrade §4.3 phrasing to \"qualitative pattern\". See `rebuttal_concession_list.csv`.")
    R("")
    R("## Per-primitive per-model CIs")
    R("")
    R(f"- Full table (6 primitives × 9 models × {{pAvg, Op, Pp}}) in `rebuttal_primitive_ci.csv`.")
    R(f"- Suggested §4.3 sentence template: \"{{primitive}} pAvg = {{point}}%, 95% CI [{{lo}}, {{hi}}], n={{n}}\".")
    R("")
    (OUT / "rebuttal_summary.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"\n[experiment_c] total wall-time {time.time()-t0:.2f}s")
    print("[experiment_c] wrote:")
    for f in ["rebuttal_G6_headline.csv", "rebuttal_primitive_ci.csv",
              "rebuttal_concession_list.csv", "rebuttal_rank_stability.csv",
              "rebuttal_summary.md"]:
        p = OUT / f
        print(f"    {p}  ({p.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    main()
