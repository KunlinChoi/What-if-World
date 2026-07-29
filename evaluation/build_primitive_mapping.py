
import io
import sys
from pathlib import Path

import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

REF_DIR = Path(
    r"<PROJECT_ROOT>\causalfinal\AllQuery"
    r"\modeloutputs\evaluation_results_new\veo"
)
OUT_CSV = Path(__file__).with_name("primitive_mapping.csv")

CATEGORY_TO_PRIMITIVE_OLD = {
    "cat_1_accel":         "Spatial Alignment",
    "cat_1_brake":         "Spatial Alignment",
    "cat_3":               "Spatial Alignment",
    "cat_9":               "Spatial Alignment",
    "cat_10":              "Spatial Alignment",
    "cat_4":               "Force / Degree",
    "cat_5":               "Force / Degree",
    "cat_11":              "Force / Degree",
    "cat_2_hard":          "Temporal Sequencing",
    "cat_2_simple_accel":  "Temporal Sequencing",
    "cat_2_simple_brake":  "Temporal Sequencing",
    "cat_12":              "Temporal Sequencing",
    "cat_6":               "Surface Friction",
    "cat_13":              "Surface Friction",
    "cat_7":               "Material / Medium",
    "cat_14":              "Material / Medium",
    "cat_8":               "Obstacle Configuration",
    "cat_15":              "Obstacle Configuration",
}

OVERRIDES = {
    ("cat_15", 14): "Material / Medium",
}

DOMAIN = {
    "cat_1_accel": "AD", "cat_1_brake": "AD", "cat_2_hard": "AD",
    "cat_2_simple_accel": "AD", "cat_2_simple_brake": "AD",
    "cat_3": "AD", "cat_4": "AD", "cat_5": "AD",
    "cat_6": "AD", "cat_7": "AD", "cat_8": "AD",
    "cat_9": "Robotic", "cat_10": "Robotic", "cat_11": "Robotic",
    "cat_12": "Robotic", "cat_13": "Robotic", "cat_14": "Robotic",
    "cat_15": "Robotic",
}

def _try_int(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return v

def main() -> None:
    rows = []
    for cat, prim_old in CATEGORY_TO_PRIMITIVE_OLD.items():
        csv = REF_DIR / f"{cat}.csv"
        if not csv.exists():
            raise FileNotFoundError(csv)
        df = pd.read_csv(csv, encoding="utf-8")
        for sid in sorted(df["scene_id"].astype(str).unique().tolist()):
            sid_norm = _try_int(sid)
            prim_new = OVERRIDES.get((cat, sid_norm), prim_old)
            rows.append({
                "category": cat,
                "scene_id": sid,
                "domain": DOMAIN[cat],
                "primitive_old": prim_old,
                "primitive_new": prim_new,
                "reassigned": prim_new != prim_old,
            })

    out = pd.DataFrame(rows)
    cat_order = list(CATEGORY_TO_PRIMITIVE_OLD.keys())
    out["_cat_order"] = out["category"].map({c: i for i, c in enumerate(cat_order)})
    out = out.sort_values(["_cat_order", "scene_id"]).drop(columns=["_cat_order"])
    out.to_csv(OUT_CSV, index=False, encoding="utf-8")

    n_total = len(out)
    n_reassigned = int(out["reassigned"].sum())
    per_prim_old = out["primitive_old"].value_counts().sort_index()
    per_prim_new = out["primitive_new"].value_counts().sort_index()

    print(f"Wrote {OUT_CSV.name}: {n_total} rows across {out['category'].nunique()} categories.")
    print(f"Reassigned rows (should be 1 for scene 14 of cat_15): {n_reassigned}")
    print("\nScenes per primitive (OLD → NEW):")
    for prim in sorted(set(per_prim_old.index) | set(per_prim_new.index)):
        old_n = int(per_prim_old.get(prim, 0))
        new_n = int(per_prim_new.get(prim, 0))
        marker = "  ← changed" if old_n != new_n else ""
        print(f"  {prim:26s}  {old_n:3d} → {new_n:3d}{marker}")

if __name__ == "__main__":
    main()
