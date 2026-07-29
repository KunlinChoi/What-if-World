
import sys, io
from pathlib import Path
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

BASE_DIR = Path(r"<PROJECT_ROOT>\causalfinal\AllQuery\modeloutputs\evaluation_results_new")
OUT_DIR  = Path(r"<PROJECT_ROOT>\paperreivew\taxonomy_fix")

MODELS = ['cogvideo', 'cosmos', 'grok', 'hunyuan', 'kling', 'seedance15', 'seedance2', 'veo', 'wan']

MODEL_DISPLAY = {
    'cogvideo': 'CogVideoX1.5', 'cosmos': 'Cosmos', 'grok': 'Grok Imagine',
    'hunyuan': 'HunyuanVideo1.5', 'kling': 'Kling 3.0', 'seedance15': 'Seedance 1.5',
    'seedance2': 'Seedance 2.0', 'veo': 'Veo 3.1', 'wan': 'Wan2.2'
}

PRIMITIVE_MAP_OLD = {
    'Spatial Alignment':     ['cat_1_accel', 'cat_1_brake', 'cat_3', 'cat_9', 'cat_10'],
    'Force / Degree':        ['cat_4', 'cat_5', 'cat_11'],
    'Temporal Sequencing':   ['cat_2_hard', 'cat_2_simple_accel', 'cat_2_simple_brake', 'cat_12'],
    'Surface Friction':      ['cat_6', 'cat_13'],
    'Material / Medium':     ['cat_7', 'cat_14'],
    'Obstacle Configuration':['cat_8', 'cat_15'],
}

CAT15_SCENE_TO_MM = 14
PAIRED_COLS = ['A_paired_score', 'P_paired_score', 'E_paired_score', 'O_paired_score']
CONTENT_FILTERED_PAIRS = {("grok", "cat_6", "9"), ("grok", "cat_7", "7")}

def load_all():
    rows = []
    for model in MODELS:
        mdir = BASE_DIR / model
        if not mdir.exists():
            continue
        for csv_file in mdir.glob("cat_*.csv"):
            name = csv_file.stem
            if 'backup' in name or 'v_p_fix' in name:
                continue
            df = pd.read_csv(csv_file, encoding='utf-8')
            df['model'] = model
            df['category'] = name
            rows.append(df)
    combined = pd.concat(rows, ignore_index=True)
    key = list(zip(combined['model'], combined['category'].astype(str),
                   combined['scene_id'].astype(str).str.strip()))
    combined = combined[[k not in CONTENT_FILTERED_PAIRS for k in key]].reset_index(drop=True)
    for col in PAIRED_COLS:
        combined[col] = pd.to_numeric(combined[col], errors='coerce')
    combined['pAvg_scene'] = combined[PAIRED_COLS].mean(axis=1)
    return combined

def assign_primitive_old(row):
    for prim, cats in PRIMITIVE_MAP_OLD.items():
        if row['category'] in cats:
            return prim
    return None

def assign_primitive_new(row):
    if row['category'] == 'cat_15' and int(row['scene_id']) == CAT15_SCENE_TO_MM:
        return 'Material / Medium'
    return assign_primitive_old(row)

def compute_primitive_table(df, assign_fn):
    df = df.copy()
    df['primitive'] = df.apply(assign_fn, axis=1)
    df = df.dropna(subset=['primitive', 'pAvg_scene'])
    grouped = df.groupby(['model', 'primitive'])['pAvg_scene'].mean().unstack('primitive')
    grouped = grouped.reindex(index=MODELS, columns=list(PRIMITIVE_MAP_OLD.keys()))
    return grouped * 100.0

def compute_overall_pavg(df, assign_fn):
    df = df.copy()
    df['primitive'] = df.apply(assign_fn, axis=1)
    df = df.dropna(subset=['primitive', 'pAvg_scene'])
    return df.groupby('model')['pAvg_scene'].mean() * 100.0

def markdown_table(df, title):
    lines = [f"### {title}", ""]
    header = ['Model'] + list(df.columns) + ['Overall pAvg']
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(['---'] * len(header)) + "|")
    for model in MODELS:
        display = MODEL_DISPLAY[model]
        cells = [display]
        for col in df.columns:
            v = df.loc[model, col] if model in df.index else float('nan')
            cells.append(f"{v:.1f}" if pd.notna(v) else "—")
        overall = df.loc[model].mean() if model in df.index else float('nan')
        cells.append(f"{overall:.1f}" if pd.notna(overall) else "—")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)

def main():
    combined = load_all()
    print(f"Loaded {len(combined)} scene-level rows across {combined['model'].nunique()} models.")
    print(f"Categories: {sorted(combined['category'].unique())}\n")

    old_table = compute_primitive_table(combined, assign_primitive_old)
    new_table = compute_primitive_table(combined, assign_primitive_new)

    old_overall = compute_overall_pavg(combined, assign_primitive_old)
    new_overall = compute_overall_pavg(combined, assign_primitive_new)

    print("=== OLD taxonomy (paper as submitted) ===\n")
    print(markdown_table(old_table, "Old per-primitive pAvg (%)"))
    print()

    print("\n=== NEW taxonomy (Option B: scene 14 → M&M, refined Obstacle Config) ===\n")
    print(markdown_table(new_table, "New per-primitive pAvg (%)"))
    print()

    delta = new_table - old_table
    print("\n=== DELTA (new − old, percentage points) ===\n")
    print(markdown_table(delta, "Per-primitive pAvg shift (pp)"))
    print()

    print("\n=== Top-3 model ranking by overall pAvg ===\n")
    print("Overall pAvg (invariant under reassignment because it aggregates all scenes):")
    for m, v in old_overall.sort_values(ascending=False).items():
        print(f"  {MODEL_DISPLAY[m]}: {v:.2f}%")
    diff = (new_overall - old_overall).abs().max()
    print(f"\nMax |overall pAvg shift| = {diff:.4f} pp (sanity check — should be ~0)\n")

    print("=== Ranking check for the 2 affected primitives ===\n")
    for prim in ['Obstacle Configuration', 'Material / Medium']:
        old_order = old_table[prim].sort_values(ascending=False).index.tolist()
        new_order = new_table[prim].sort_values(ascending=False).index.tolist()
        print(f"{prim}")
        print(f"  OLD top-3: {[MODEL_DISPLAY[m] for m in old_order[:3]]}")
        print(f"  NEW top-3: {[MODEL_DISPLAY[m] for m in new_order[:3]]}")
        print(f"  Same top-3? {'YES' if old_order[:3] == new_order[:3] else 'NO'}\n")

    old_table.to_csv(OUT_DIR / "recomputed_primitive_pavg_OLD.csv")
    new_table.to_csv(OUT_DIR / "recomputed_primitive_pavg_NEW.csv")
    delta.to_csv(OUT_DIR / "recomputed_primitive_pavg_DELTA.csv")
    print(f"\nSaved: recomputed_primitive_pavg_{{OLD,NEW,DELTA}}.csv in {OUT_DIR}")

if __name__ == "__main__":
    main()
