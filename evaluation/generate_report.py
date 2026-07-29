
import os
import sys
import io
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

BASE_DIR = Path("evaluation_results_new")
OUTPUT_DIR = Path(".")

MODELS = ['cogvideo', 'cosmos', 'grok', 'hunyuan', 'kling', 'seedance15', 'seedance2', 'veo', 'wan']
OPEN_SOURCE = ['cogvideo', 'cosmos', 'hunyuan', 'wan']
CLOSED_SOURCE = ['grok', 'kling', 'seedance15', 'seedance2', 'veo']

MODEL_DISPLAY = {
    'cogvideo': 'CogVideoX', 'cosmos': 'Cosmos-Predict2', 'grok': 'Grok Imagine',
    'hunyuan': 'HunyuanVideo-1.5', 'kling': 'Kling 3.0', 'seedance15': 'Seedance 1.5',
    'seedance2': 'Seedance 2.0', 'veo': 'Veo 3.1', 'wan': 'Wan2.2'
}

SPATIAL_ALIGNMENT = ['cat_1_accel', 'cat_1_brake', 'cat_3', 'cat_9', 'cat_10']
FORCE_DEGREE = ['cat_4', 'cat_5', 'cat_11']
TEMPORAL_SEQUENCING = ['cat_2_hard', 'cat_2_simple_accel', 'cat_2_simple_brake', 'cat_12']
SURFACE_FRICTION = ['cat_6', 'cat_13']
MATERIAL_MEDIUM = ['cat_7', 'cat_14']
OBSTACLE_CONFIG = ['cat_8', 'cat_15']

PRIMITIVE_MAP = {
    'Spatial Alignment': SPATIAL_ALIGNMENT,
    'Force / Degree': FORCE_DEGREE,
    'Temporal Sequencing': TEMPORAL_SEQUENCING,
    'Surface Friction': SURFACE_FRICTION,
    'Material / Medium': MATERIAL_MEDIUM,
    'Obstacle Configuration': OBSTACLE_CONFIG,
}

PRIMITIVE_DOMAIN_TYPE = {
    'Spatial Alignment': 'D_int',
    'Force / Degree': 'D_int',
    'Temporal Sequencing': 'D_int',
    'Surface Friction': 'D_env',
    'Material / Medium': 'D_env',
    'Obstacle Configuration': 'D_env',
}

CONTENT_FILTERED_PAIRS = {('grok', 'cat_6', '9'), ('grok', 'cat_7', '7')}

AD_CATS = ['cat_1_accel', 'cat_1_brake', 'cat_2_hard', 'cat_2_simple_accel', 'cat_2_simple_brake',
           'cat_3', 'cat_4', 'cat_5', 'cat_6', 'cat_7', 'cat_8']
ROBOTICS_CATS = ['cat_9', 'cat_10', 'cat_11', 'cat_12', 'cat_13', 'cat_14', 'cat_15']

SUB_NAMES = {
    'cat_1_accel': 'Longitudinal Distance Control — Acceleration (AD)',
    'cat_1_brake': 'Longitudinal Distance Control — Braking (AD)',
    'cat_2_hard': 'Overtaking Timing — Complex Multi-Vehicle (AD)',
    'cat_2_simple_accel': 'Overtaking Timing — Simple Acceleration (AD)',
    'cat_2_simple_brake': 'Overtaking Timing — Simple Braking (AD)',
    'cat_3': 'Lateral Obstacle Avoidance vs. Collision (AD)',
    'cat_4': 'Braking Intensity — Gentle vs. Abrupt (AD)',
    'cat_5': 'Acceleration Intensity — Crawl vs. Launch (AD)',
    'cat_6': 'Road Surface Friction — Dry vs. Icy/Snowy (AD)',
    'cat_7': 'Road Medium — Flat Asphalt vs. Muddy/Bumpy (AD)',
    'cat_8': 'Scene Layout — Clear Path vs. Obstacles Added (AD)',
    'cat_9': 'Release Spatial Coordinates — Drop vs. Place (Robotics)',
    'cat_10': '3D Grasp Alignment — Accurate vs. Misaligned (Robotics)',
    'cat_11': 'Action Intensity — Gentle Push vs. Violent Yank (Robotics)',
    'cat_12': 'Gripper Timing — Close on Target vs. Early Closure (Robotics)',
    'cat_13': 'Table Surface Friction — Smooth Glass vs. Grippy Rubber (Robotics)',
    'cat_14': 'Object Deformability — Rigid Ceramic vs. Soft Paper (Robotics)',
    'cat_15': 'Object Mass — Light Plastic vs. Heavy Iron Block (Robotics)',
}

def get_primitive(cat):
    for prim, cats in PRIMITIVE_MAP.items():
        if cat in cats:
            return prim
    return 'Unknown'

def load_all_data():
    all_data = []
    for model in MODELS:
        model_dir = BASE_DIR / model
        if not model_dir.exists():
            continue
        for csv_file in model_dir.glob("cat_*.csv"):
            fname = csv_file.stem
            if 'backup' in fname or 'v_p_fix' in fname:
                continue
            try:
                df = pd.read_csv(csv_file, encoding='utf-8')
                df['model'] = model
                df['category'] = fname
                all_data.append(df)
            except:
                pass

    combined = pd.concat(all_data, ignore_index=True)
    key = list(zip(combined['model'], combined['category'].astype(str),
                   combined['scene_id'].astype(str).str.strip()))
    combined = combined[[k not in CONTENT_FILTERED_PAIRS for k in key]].reset_index(drop=True)
    score_cols = ['A_single_score_A', 'A_single_score_B', 'A_paired_score',
                  'P_single_score_A', 'P_single_score_B', 'P_paired_score',
                  'E_single_score_A', 'E_single_score_B', 'E_paired_score',
                  'O_paired_score']
    for col in score_cols:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors='coerce')

    combined['As_plus'] = combined['A_single_score_A']
    combined['As_minus'] = combined['A_single_score_B']
    combined['As'] = (combined['As_plus'] + combined['As_minus']) / 2.0
    combined['Ap'] = combined['A_paired_score']
    combined['Ps_plus'] = combined['P_single_score_A']
    combined['Ps_minus'] = combined['P_single_score_B']
    combined['Ps'] = (combined['Ps_plus'] + combined['Ps_minus']) / 2.0
    combined['Pp'] = combined['P_paired_score']
    combined['Es_plus'] = combined['E_single_score_A']
    combined['Es_minus'] = combined['E_single_score_B']
    combined['Es'] = (combined['Es_plus'] + combined['Es_minus']) / 2.0
    combined['Ep'] = combined['E_paired_score']
    combined['Op'] = combined['O_paired_score']

    combined['primitive'] = combined['category'].apply(get_primitive)
    combined['domain_type'] = combined['primitive'].map(PRIMITIVE_DOMAIN_TYPE)
    combined['domain'] = combined['category'].apply(lambda x: 'AD' if x in AD_CATS else 'Robotics')
    combined['tier'] = combined['model'].apply(lambda x: 'Open-Source' if x in OPEN_SOURCE else 'Closed-Source')

    combined['A_single_fail'] = ((combined['As_plus'] == 0) | (combined['As_minus'] == 0)).astype(int)
    combined['P_single_fail'] = ((combined['Ps_plus'] == 0) | (combined['Ps_minus'] == 0)).astype(int)
    combined['E_single_fail'] = ((combined['Es_plus'] == 0) | (combined['Es_minus'] == 0)).astype(int)
    combined['any_single_fail'] = ((combined['A_single_fail'] == 1) | (combined['P_single_fail'] == 1) | (combined['E_single_fail'] == 1)).astype(int)
    combined['all_single_pass'] = ((combined['As_plus'] == 1) & (combined['As_minus'] == 1) &
                                    (combined['Ps_plus'] == 1) & (combined['Ps_minus'] == 1) &
                                    (combined['Es_plus'] == 1) & (combined['Es_minus'] == 1)).astype(int)
    combined['any_paired_fail'] = ((combined['Ap'] == 0) | (combined['Pp'] == 0) | (combined['Ep'] == 0) | (combined['Op'] == 0)).astype(int)

    def classify_failure(row):
        if row['Op'] == 1:
            return 'No Failure'
        if row['Ap'] == 0:
            return 'Action Substitution'
        if row['Ep'] == 0:
            return 'Spurious Divergence'
        if row['Pp'] == 0:
            return 'Causal Parrot'
        return 'Magnitude Mismatch'

    combined['failure_mode'] = combined.apply(classify_failure, axis=1)
    return combined

def fmt_table(df, indent=""):
    lines = []
    header = "| " + (df.index.name or "") + " | " + " | ".join([str(c) for c in df.columns]) + " |"
    sep = "| --- | " + " | ".join(["---" for _ in df.columns]) + " |"
    lines.append(indent + header)
    lines.append(indent + sep)
    for idx, row in df.iterrows():
        line = "| " + str(idx) + " | " + " | ".join([str(v) for v in row.values]) + " |"
        lines.append(indent + line)
    return "\n".join(lines)

def keyword_analysis(text_series, keywords_dict):
    results = {}
    for cat, kws in keywords_dict.items():
        mask = pd.Series(False, index=text_series.index)
        for kw in kws:
            mask |= text_series.str.contains(kw, na=False)
        results[cat] = mask.sum()
    return results

def generate_report(df):
    report = []
    R = report.append

    R("# Experimental Results Report — What-If World Benchmark")
    R("")
    R(f"**Dataset**: {len(df)} evaluation instances across {df['model'].nunique()} models, "
      f"{df['category'].nunique()} sub-categories, 6 causal primitives, 2 domains (AD & Robotics)")
    R("")
    R("**Models evaluated**:")
    R("- **Open-Source**: CogVideoX, Cosmos-Predict2, HunyuanVideo-1.5, Wan2.2")
    R("- **Closed-Source**: Grok Imagine, Veo 3.1, Seedance 2.0, Seedance 1.5, Kling 3.0")
    R("")
    R("**Causal Taxonomy (6 Primitives)**:")
    R("- **D_int (Interaction Domain)**: Spatial Alignment, Force / Degree, Temporal Sequencing")
    R("- **D_env (Environment Domain)**: Surface Friction, Material / Medium, Obstacle Configuration")
    R("")
    R("---")
    R("")

    R("## 4.1 Main Results")
    R("")
    R("**Driving Question**: What is the overall causal reasoning capability of current video generation models? How large is the gap between model tiers, and which dimensions reveal the most differentiation?")
    R("")

    metrics = ['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep', 'Op']
    model_scores = df.groupby('model')[metrics].mean() * 100
    model_scores['APEO'] = model_scores[['Ap', 'Pp', 'Ep', 'Op']].mean(axis=1)
    model_scores = model_scores.round(1).sort_values('APEO', ascending=False)
    model_scores.index = model_scores.index.map(lambda x: MODEL_DISPLAY.get(x, x))

    R("### Table 1: Full APEO Scorecard")
    R("")
    R("All scores are pass rates (%). $s$ = single-video (mean of V+ and V-); $p$ = paired (ceteris-paribus). APEO = mean(A_p, P_p, E_p, O_p).")
    R("")
    tbl = model_scores.copy()
    tbl.columns = ['A_s', 'A_p', 'P_s', 'P_p', 'E_s', 'E_p', 'O_p', 'APEO']
    tbl.index.name = 'Model'
    R(fmt_table(tbl))
    R("")

    tier_scores = df.groupby('tier')[metrics].mean() * 100
    tier_scores['APEO'] = tier_scores[['Ap', 'Pp', 'Ep', 'Op']].mean(axis=1)
    tier_scores = tier_scores.round(1)

    R("### Tier-Level Comparison")
    R("")
    tier_tbl = tier_scores.copy()
    tier_tbl.columns = ['A_s', 'A_p', 'P_s', 'P_p', 'E_s', 'E_p', 'O_p', 'APEO']
    tier_tbl.index.name = 'Tier'
    R(fmt_table(tier_tbl))
    R("")

    gap = tier_scores.loc['Closed-Source'] - tier_scores.loc['Open-Source']
    R(f"**Closed-Source vs Open-Source gap**: Overall APEO +{gap['APEO']:.1f} pp. "
      f"The largest dimensional gap appears in P_p (+{gap['Pp']:.1f} pp), indicating that closed-source models' physics simulation under contrastive conditions is substantially superior. "
      f"The smallest gap is E_p (+{gap['Ep']:.1f} pp), suggesting environment consistency is a relatively level playing field.")
    R("")

    best_apeo = model_scores['APEO'].max()
    best_model = model_scores['APEO'].idxmax()
    R(f"**Best model**: {best_model} at {best_apeo:.1f}% APEO. **Gap to perfect causal reasoning: {100 - best_apeo:.1f}%** — "
      f"even the strongest model fails on nearly half of all causal reasoning tasks, underscoring that generative causal reasoning remains a fundamental unsolved challenge.")
    R("")

    R("### Capability Profile Analysis")
    R("")
    R("We examine whether models have balanced or skewed capability across paired dimensions:")
    R("")
    paired_dims = ['Ap', 'Pp', 'Ep', 'Op']
    model_paired = df.groupby('model')[paired_dims].mean() * 100
    rankings = model_paired.rank(ascending=False).astype(int)
    rankings.index = rankings.index.map(lambda x: MODEL_DISPLAY.get(x, x))
    rankings['Rank Std'] = rankings.std(axis=1).round(2)
    rankings = rankings.sort_values('Rank Std')
    rankings.index.name = 'Model'
    R(fmt_table(rankings))
    R("")
    R("**Analysis**: Models with low rank variance (Veo 3.1, CogVideoX, Wan2.2) exhibit *uniformly balanced* performance — they are consistently good or consistently bad across all four dimensions. "
      "In contrast, Cosmos-Predict2 (Rank Std = 2.22) shows a striking imbalance: it ranks 2nd in E_p (environment consistency) but 6th–7th in A_p, P_p, and O_p. "
      "This suggests Cosmos generates stable backgrounds but fails to translate that stability into actual causal differentiation — a pattern consistent with its architecture focusing on visual coherence over physical reasoning. "
      "Similarly, Kling 3.0 ranks 1st in E_p but only 4th–5th in other dimensions, indicating strong scene stability but weaker causal mechanics.")
    R("")
    R("---")
    R("")

    R("## 4.2 Failure Mode Anatomy")
    R("")
    R("**Driving Question**: When models fail at causal reasoning, what specific form does the failure take? Which failures are detectable by single-video metrics (shallow) and which require paired evaluation (deep)?")
    R("")

    R("### Part 1: Single-Video Failure Modes")
    R("")

    total = len(df)
    any_sf = df['any_single_fail'].sum()
    a_f = df['A_single_fail'].sum()
    p_f = df['P_single_fail'].sum()
    e_f = df['E_single_fail'].sum()
    total_sf = a_f + p_f + e_f

    R(f"Out of {total} total instances, **{any_sf} ({100*any_sf/total:.1f}%)** exhibit at least one single-video failure. "
      "This means that even at the most basic level — generating an individually plausible video from a single prompt — current models struggle on the vast majority of causal reasoning tasks.")
    R("")
    R("**Failure mode distribution** (proportion of all single-video failures):")
    R("")
    R(f"| Failure Mode | Count | Proportion | Description |")
    R(f"| --- | --- | --- | --- |")
    R(f"| Action Non-Execution | {a_f} | {100*a_f/total_sf:.1f}% | Model does not execute the prompted action or executes a different action |")
    R(f"| Physics Internal Violation | {p_f} | {100*p_f/total_sf:.1f}% | Single video contains internally inconsistent physics (rigid-body deformation, teleportation, impossible speeds) |")
    R(f"| Scene Instability / Hallucination | {e_f} | {100*e_f/total_sf:.1f}% | Background collapse, phantom objects, camera drift, identity loss |")
    R("")
    R("")

    R("**Per-model single-video failure rates (%):**")
    R("")
    sv_model = df.groupby('model')[['A_single_fail', 'P_single_fail', 'E_single_fail']].mean() * 100
    sv_model.columns = ['Action Non-Exec', 'Physics Violation', 'Scene Instability']
    sv_model = sv_model.round(1).sort_values('Action Non-Exec')
    sv_model.index = sv_model.index.map(lambda x: MODEL_DISPLAY.get(x, x))
    sv_model.index.name = 'Model'
    R(fmt_table(sv_model))
    R("")
    R("**Analysis from model observations**: Examining the VLM judge's reasoning reveals qualitative differences in how models fail:")
    R("- **Grok Imagine** (lowest failure rates) typically executes the correct action but occasionally generates excessive force — e.g., when prompted for \"hard braking,\" it sometimes produces unrealistic warp-speed deceleration that violates physics while technically executing the intended action.")
    R("- **CogVideoX** (highest failure rates) frequently generates near-static videos where the prompted action simply does not manifest — the VLM judge repeatedly notes \"the ego car maintains constant speed\" or \"the gripper remains stationary\" regardless of the action prompt.")
    R("")

    R("**Per-primitive single-video failure rates (%):**")
    R("")
    sv_prim = df.groupby('primitive')[['A_single_fail', 'P_single_fail', 'E_single_fail']].mean() * 100
    sv_prim.columns = ['Action Non-Exec', 'Physics Violation', 'Scene Instability']
    sv_prim = sv_prim.round(1)
    sv_prim.index.name = 'Primitive'
    R(fmt_table(sv_prim))
    R("")
    R("**Qualitative analysis from VLM observations**:")
    R("")
    R("")
    R("")
    R("")

    R("**Open-Source vs Closed-Source failure mode comparison (%):**")
    R("")
    sv_tier = df.groupby('tier')[['A_single_fail', 'P_single_fail', 'E_single_fail']].mean() * 100
    sv_tier.columns = ['Action Non-Exec', 'Physics Violation', 'Scene Instability']
    sv_tier = sv_tier.round(1)
    sv_tier.index.name = 'Tier'
    R(fmt_table(sv_tier))
    R("")
    R("")

    R("### Part 2: Paired Failure Modes")
    R("")
    R("Paired evaluation exposes failures invisible to single-video metrics. We classify all instances where O_p = 0 into four failure modes based on their APEO fingerprint:")
    R("")

    op_failures = df[df['Op'] == 0]
    n_opf = len(op_failures)
    mode_dist = op_failures['failure_mode'].value_counts()
    mode_pct = (mode_dist / n_opf * 100).round(1)

    R(f"Total O_p failures: **{n_opf}** out of {total} ({100*n_opf/total:.1f}%)")
    R("")
    R("| Failure Mode | Fingerprint | Proportion | Behavioral Description |")
    R("| --- | --- | --- | --- |")
    R(f"| Action Substitution | A_p=0, O_p=0 | {mode_pct.get('Action Substitution',0)}% | Model generates the wrong action in at least one video, so the pair cannot exhibit correct differential outcome |")
    R(f"| Causal Parrot | A_p=1, P_p=0, E_p=1, O_p=0 | {mode_pct.get('Causal Parrot',0)}% | Model executes distinct actions correctly but produces no differential physics — both videos follow the same trajectory regardless of the intervention |")
    R(f"| Spurious Divergence | A_p=1, E_p=0, O_p=0 | {mode_pct.get('Spurious Divergence',0)}% | Model generates divergence, but it comes from hallucinated environment changes rather than the intended causal variable |")
    R(f"| Magnitude Mismatch | A_p=1, P_p=1, E_p=1, O_p=0 | {mode_pct.get('Magnitude Mismatch',0)}% | Everything is correct in direction but the outcome magnitude is insufficient to cross the expected categorical threshold |")
    R("")

    R("**Fingerprint validation** (observed pass rates within each failure mode confirm the classification logic):")
    R("")
    fp_val = op_failures.groupby('failure_mode')[['Ap', 'Pp', 'Ep', 'Op']].mean() * 100
    fp_val = fp_val.round(1)
    fp_val.index.name = 'Failure Mode'
    R(fmt_table(fp_val))
    R("")

    R("### Qualitative Analysis of Failure Modes (from VLM Judge Observations)")
    R("")
    R("We analyze the VLM judge's textual reasoning to understand the *qualitative nature* of each failure mode:")
    R("")

    obs_lower = op_failures['O_paired_obs'].fillna('').str.lower()
    keyword_patterns = {
        'Mode Collapse / No Differentiation': ['mode collapse', 'identical', 'no observable difference', 'no delta', 'same trajectory'],
        'Causal Inversion (Wrong Direction)': ['opposite', 'inverted', 'reversed', 'causal inversion', 'wrong direction'],
        'Insufficient Magnitude': ['insufficient', 'barely', 'marginally', 'not enough', 'too subtle'],
        'Hallucination / Artifact': ['hallucin', 'artifact', 'telekinesis', 'magic', 'phantom', 'morphing'],
        'Action Not Executed': ['not executed', 'no action', 'never', 'did not', 'fails to', 'unable to'],
    }

    total_obs = len(obs_lower)
    R("**Semantic analysis of O_p failure observations** (keyword frequency among all 2,159 O_p failures):")
    R("")
    R("| Failure Pattern | Frequency | Description |")
    R("| --- | --- | --- |")
    for pat, kws in keyword_patterns.items():
        mask = pd.Series(False, index=obs_lower.index)
        for kw in kws:
            mask |= obs_lower.str.contains(kw, na=False)
        cnt = mask.sum()
        R(f"| {pat} | {cnt} ({100*cnt/total_obs:.1f}%) | {''.join(kws[:3])} ... |")
    R("")
    R("")

    R("**Per-primitive semantic failure patterns** (% of O_p failures in each primitive mentioning the pattern):")
    R("")
    obs_by_prim = op_failures.copy()
    obs_by_prim['obs_lower'] = obs_by_prim['O_paired_obs'].fillna('').str.lower()

    prim_patterns = {}
    for prim in PRIMITIVE_MAP.keys():
        prim_data = obs_by_prim[obs_by_prim['primitive'] == prim]
        n = len(prim_data)
        if n == 0: continue
        row = {}
        for pat, kws in keyword_patterns.items():
            mask = pd.Series(False, index=prim_data.index)
            for kw in kws:
                mask |= prim_data['obs_lower'].str.contains(kw, na=False)
            row[pat] = f"{100*mask.sum()/n:.0f}%"
        row['n'] = n
        prim_patterns[prim] = row

    pp_df = pd.DataFrame(prim_patterns).T
    pp_df.index.name = 'Primitive'
    R(fmt_table(pp_df))
    R("")
    R("**Deep analysis by primitive**:")
    R("")
    R("")
    R("")
    R("")
    R("")
    R("")

    R("**Per-model semantic failure patterns** (% of each model's O_p failures):")
    R("")
    model_patterns = {}
    for model in MODELS:
        m_data = obs_by_prim[obs_by_prim['model'] == model]
        n = len(m_data)
        if n == 0: continue
        row = {}
        for pat, kws in keyword_patterns.items():
            mask = pd.Series(False, index=m_data.index)
            for kw in kws:
                mask |= m_data['obs_lower'].str.contains(kw, na=False)
            row[pat] = f"{100*mask.sum()/n:.0f}%"
        row['n'] = n
        model_patterns[MODEL_DISPLAY[model]] = row

    mp_df = pd.DataFrame(model_patterns).T
    mp_df.index.name = 'Model'
    R(fmt_table(mp_df))
    R("")
    R("**Model-specific insights from observations**:")
    R("")
    R("")

    R("**Per-model paired failure mode distribution (from APEO fingerprint, %):**")
    R("")
    model_modes = op_failures.groupby('model')['failure_mode'].value_counts().unstack(fill_value=0)
    model_modes_pct = (model_modes.div(model_modes.sum(axis=1), axis=0) * 100).round(1)
    model_modes_pct.index = model_modes_pct.index.map(lambda x: MODEL_DISPLAY.get(x, x))
    model_modes_pct.index.name = 'Model'
    R(fmt_table(model_modes_pct))
    R("")

    R("**Per-primitive paired failure mode distribution (%):**")
    R("")
    prim_modes = op_failures.groupby('primitive')['failure_mode'].value_counts().unstack(fill_value=0)
    prim_modes_pct = (prim_modes.div(prim_modes.sum(axis=1), axis=0) * 100).round(1)
    prim_modes_pct.index.name = 'Primitive'
    R(fmt_table(prim_modes_pct))
    R("")

    R("**D_env vs D_int failure mode profiles (%):**")
    R("")
    dtype_modes = op_failures.groupby('domain_type')['failure_mode'].value_counts().unstack(fill_value=0)
    dtype_modes_pct = (dtype_modes.div(dtype_modes.sum(axis=1), axis=0) * 100).round(1)
    dtype_modes_pct.index.name = 'Domain Type'
    R(fmt_table(dtype_modes_pct))
    R("")
    R("**Critical finding**: The failure mechanism is fundamentally different between the two taxonomy domains:")
    R("")
    R("")
    R("")

    R("### Sub-Analysis: Bucket A vs Bucket B (Shallow vs. Deep Failures)")
    R("")
    R("We partition all paired failures into two buckets:")
    R("- **Bucket A**: At least one single-video check also failed — the failure is \"shallow\" (detectable without paired comparison)")
    R("- **Bucket B**: All single-video checks passed — the failure is \"deep\" (only paired evaluation exposes it)")
    R("")

    paired_failures = df[df['any_paired_fail'] == 1]
    bucket_a = paired_failures[paired_failures['all_single_pass'] == 0]
    bucket_b = paired_failures[paired_failures['all_single_pass'] == 1]
    total_pf = len(paired_failures)

    R(f"| Bucket | Count | Proportion | Interpretation |")
    R(f"| --- | --- | --- | --- |")
    R(f"| Bucket A (shallow) | {len(bucket_a)} | {100*len(bucket_a)/total_pf:.1f}% | Failure already visible in single-video evaluation |")
    R(f"| Bucket B (deep) | {len(bucket_b)} | {100*len(bucket_b)/total_pf:.1f}% | Failure ONLY visible through paired contrastive evaluation |")
    R("")

    R("**Failure mode distribution within each bucket:**")
    R("")
    ba_modes = bucket_a[bucket_a['Op']==0]['failure_mode'].value_counts(normalize=True)*100
    bb_modes = bucket_b[bucket_b['Op']==0]['failure_mode'].value_counts(normalize=True)*100
    bucket_cmp = pd.DataFrame({'Bucket A (shallow) %': ba_modes, 'Bucket B (deep) %': bb_modes}).fillna(0).round(1)
    bucket_cmp.index.name = 'Failure Mode'
    R(fmt_table(bucket_cmp))
    R("")
    R("**Deep insight**: The failure landscape shifts dramatically between buckets:")
    R("")
    R("")
    R("- In Bucket B (deep failures), the distribution inverts:")
    R("")
    R("This proves that **paired metrics access a qualitatively different failure stratum**: one where individual video quality is high but causal differentiation is absent. "
      "These are exactly the failures that matter for downstream applications like world-model-based planning, where correct *relative* predictions are essential even if individual predictions look plausible.")
    R("")

    all_sp = df[df['all_single_pass'] == 1]
    n_sp = len(all_sp)
    R(f"**Contrastive failure rates** (among {n_sp} instances where ALL single-video checks pass — the \"should-be-easy\" subset):")
    R("")
    R(f"| Dimension | Paired Failure Rate | Interpretation |")
    R(f"| --- | --- | --- |")
    R(f"| A_p | {(all_sp['Ap']==0).mean()*100:.1f}% | Even with both individual actions correct, paired action differentiation can fail |")
    R(f"| P_p | {(all_sp['Pp']==0).mean()*100:.1f}% | Physics bifurcation fails in 13% of \"individually perfect\" instances |")
    R(f"| E_p | {(all_sp['Ep']==0).mean()*100:.1f}% | Environment consistency breaks in 16% despite individual stability |")
    R(f"| O_p | {(all_sp['Op']==0).mean()*100:.1f}% | Final outcome fails in 8% of instances that pass every single-video check |")
    R("")

    R("**Contrastive failure rate by primitive** (% failing paired checks among single-video-all-pass instances):")
    R("")
    cf_prim = all_sp.groupby('primitive')[['Ap', 'Pp', 'Ep', 'Op']].apply(
        lambda x: (x == 0).mean() * 100).round(1)
    cf_prim.index.name = 'Primitive'
    cf_prim.columns = ['A_p fail', 'P_p fail', 'E_p fail', 'O_p fail']
    R(fmt_table(cf_prim))
    R("")
    R("")
    R("---")
    R("")

    R("## 4.3 What Makes a Counterfactual Hard?")
    R("")
    R("**Driving Question**: Which types of causal counterfactuals are systematically harder, and what are the underlying sources of difficulty?")
    R("")

    R("### Table 2: Per-Primitive APEO Breakdown")
    R("")
    prim_scores = df.groupby('primitive')[['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep', 'Op']].mean() * 100
    prim_scores['APEO'] = prim_scores[['Ap', 'Pp', 'Ep', 'Op']].mean(axis=1)
    prim_scores = prim_scores.round(1).sort_values('Op', ascending=True)
    prim_scores.index.name = 'Primitive'
    tbl2 = prim_scores.copy()
    tbl2.columns = ['A_s', 'A_p', 'P_s', 'P_p', 'E_s', 'E_p', 'O_p', 'APEO']
    R(fmt_table(tbl2))
    R("")

    R("**Difficulty ranking** (by O_p, the ultimate measure of causal success):")
    R("")
    for i, (prim, row) in enumerate(prim_scores.iterrows(), 1):
        dtype = PRIMITIVE_DOMAIN_TYPE[prim]
        R(f"{i}. **{prim}** ({dtype}): O_p = {row['Op']:.1f}%, APEO = {row['APEO']:.1f}%")
    R("")
    R("")

    R("### D_env vs D_int: Two Different Types of Difficulty")
    R("")
    denv_dint = df.groupby('domain_type')[['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep', 'Op']].mean() * 100
    denv_dint['APEO'] = denv_dint[['Ap', 'Pp', 'Ep', 'Op']].mean(axis=1)
    denv_dint = denv_dint.round(1)
    denv_dint.columns = ['A_s', 'A_p', 'P_s', 'P_p', 'E_s', 'E_p', 'O_p', 'APEO']
    denv_dint.index.name = 'Domain Type'
    R(fmt_table(denv_dint))
    R("")
    R("")

    R("### Contrastive Bottleneck (Single → Paired Drop)")
    R("")
    R("The gap between single-video and paired pass rates quantifies how much causal failure is hidden by conventional single-video evaluation:")
    R("")
    prim_drop = pd.DataFrame({
        'A_s−A_p': (prim_scores['As'] - prim_scores['Ap']).round(1),
        'P_s−P_p': (prim_scores['Ps'] - prim_scores['Pp']).round(1),
        'E_s−E_p': (prim_scores['Es'] - prim_scores['Ep']).round(1),
    }, index=prim_scores.index)
    prim_drop.index.name = 'Primitive'
    R(fmt_table(prim_drop))
    R("")
    R("")
    R("")
    R("")

    R("### Causal Pipeline Completion Rate")
    R("")
    R("We trace the fraction of instances that pass each successive stage of the APEO pipeline. Attrition at each stage reveals where the pipeline breaks:")
    R("")
    pipeline = df.groupby('primitive').apply(lambda g: pd.Series({
        'A_p pass': g['Ap'].mean() * 100,
        'A_p & P_p': ((g['Ap'] == 1) & (g['Pp'] == 1)).mean() * 100,
        'A_p & P_p & E_p': ((g['Ap'] == 1) & (g['Pp'] == 1) & (g['Ep'] == 1)).mean() * 100,
        'Full APEO': ((g['Ap'] == 1) & (g['Pp'] == 1) & (g['Ep'] == 1) & (g['Op'] == 1)).mean() * 100,
    })).round(1)
    pipeline.index.name = 'Primitive'
    R(fmt_table(pipeline))
    R("")
    R("**Analysis**:")
    R("")

    R("### Sub-Category Difficulty Analysis")
    R("")
    R("Within each primitive, specific sub-tasks vary dramatically in difficulty. Below we analyze each primitive's internal structure:")
    R("")

    cat_scores = df.groupby('category')[['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep', 'Op']].mean() * 100
    cat_scores['APEO'] = cat_scores[['Ap', 'Pp', 'Ep', 'Op']].mean(axis=1)
    cat_scores = cat_scores.round(1)

    for prim in ['Spatial Alignment', 'Force / Degree', 'Temporal Sequencing',
                 'Surface Friction', 'Material / Medium', 'Obstacle Configuration']:
        R(f"#### {prim} ({PRIMITIVE_DOMAIN_TYPE[prim]})")
        R("")
        cats = PRIMITIVE_MAP[prim]
        sub = cat_scores.loc[cat_scores.index.isin(cats)].sort_values('Op', ascending=False)
        sub_display = sub[['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep', 'Op', 'APEO']].copy()
        sub_display.index = sub_display.index.map(lambda x: SUB_NAMES.get(x, x))
        sub_display.columns = ['A_s', 'A_p', 'P_s', 'P_p', 'E_s', 'E_p', 'O_p', 'APEO']
        sub_display.index.name = 'Sub-Category'
        R(fmt_table(sub_display))
        R("")

        if prim == 'Spatial Alignment':
            R("- **Longitudinal acceleration** produces a large, visually salient distance change (gap closing rapidly) — easy for models to generate because the visual signal is strong.")
        elif prim == 'Force / Degree':
            pass
        elif prim == 'Temporal Sequencing':
            pass
        elif prim == 'Surface Friction':
            R("- Success cases reveal what correct friction reasoning looks like: \"*Video B shows extended forward motion (skidding) compared to Video A, which decelerates much more effectively on the dry pavement.*\"")
        elif prim == 'Material / Medium':
            pass
        elif prim == 'Obstacle Configuration':
            pass

        R("")

    R("### Cross-Cut Analyses")
    R("")
    R("#### Source of Difficulty: Visibility of the Causal Variable")
    R("")
    R("We hypothesize that difficulty correlates with whether the causal variable is *directly observable*:")
    R("")
    visible_cats = ['cat_5', 'cat_1_accel', 'cat_8']
    invisible_cats = ['cat_15', 'cat_6', 'cat_13']
    partial_cats = ['cat_4', 'cat_7', 'cat_14']

    vis_op = cat_scores.loc[cat_scores.index.isin(visible_cats), 'Op'].mean()
    invis_op = cat_scores.loc[cat_scores.index.isin(invisible_cats), 'Op'].mean()
    partial_op = cat_scores.loc[cat_scores.index.isin(partial_cats), 'Op'].mean()

    R("| Variable Visibility | Examples | Mean O_p |")
    R("| --- | --- | --- |")
    R(f"| Directly visible (action/obstacles apparent) | Acceleration intensity, scene layout | **{vis_op:.1f}%** |")
    R(f"| Partially visible (environment rendered differently) | Braking intensity, road medium, deformability | **{partial_op:.1f}%** |")
    R(f"| Invisible (latent property, visually identical) | Object mass, surface friction | **{invis_op:.1f}%** |")
    R("")
    R(f"**Finding**: There is a clear monotonic relationship — models perform {vis_op/invis_op:.1f}x better when the causal variable is directly visible vs. invisible. "
      "This suggests current video generation models rely heavily on *visual pattern matching* rather than *physical reasoning from latent properties*. "
      "They can generate differential outcomes when they can *see* what's different, but cannot *infer* differential outcomes from invisible physical properties.")
    R("")

    R("#### Source of Difficulty: Training Distribution Familiarity")
    R("")
    familiar = ['cat_1_accel', 'cat_1_brake', 'cat_5', 'cat_4']
    unfamiliar = ['cat_6', 'cat_7', 'cat_2_hard', 'cat_3']
    fam_op = cat_scores.loc[cat_scores.index.isin(familiar), 'Op'].mean()
    unfam_op = cat_scores.loc[cat_scores.index.isin(unfamiliar), 'Op'].mean()
    R(f"- **Familiar scenarios** (acceleration, braking — common in driving videos): **{fam_op:.1f}%** O_p")
    R(f"- **Unfamiliar scenarios** (icy roads, complex overtaking, lateral avoidance — rare in training data): **{unfam_op:.1f}%** O_p")
    R(f"- **Gap: {fam_op - unfam_op:.1f} pp**")
    R("")
    R("")
    R("---")
    R("")

    R("## 4.4 Domain Comparison: Autonomous Driving vs. Robotic Manipulation")
    R("")
    R("**Driving Question**: Is causal reasoning failure domain-specific, or do models exhibit universal physical reasoning deficits across embodiments?")
    R("")

    R("### Domain-Level Performance")
    R("")
    domain_scores = df.groupby('domain')[['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep', 'Op']].mean() * 100
    domain_scores['APEO'] = domain_scores[['Ap', 'Pp', 'Ep', 'Op']].mean(axis=1)
    domain_scores = domain_scores.round(1)
    domain_scores.columns = ['A_s', 'A_p', 'P_s', 'P_p', 'E_s', 'E_p', 'O_p', 'APEO']
    domain_scores.index.name = 'Domain'
    R(fmt_table(domain_scores))
    R("")
    R(f"AD outperforms Robotics by {domain_scores.loc['AD','APEO'] - domain_scores.loc['Robotics','APEO']:.1f}pp APEO overall. "
      "The gap is concentrated in single-video physics (P_s: 68.0% vs 51.6%) and environment stability (E_s: 61.4% vs 46.9%), "
      "suggesting that video generation models have better *visual priors* for driving scenes (smoother dynamics, more stable backgrounds) than manipulation scenes. "
      "This likely reflects training data composition — driving videos are far more abundant in web-scraped datasets than robotic manipulation footage.")
    R("")

    R("### Per-Primitive × Per-Domain O_p")
    R("")
    R("Does the same causal primitive have consistent difficulty across domains, or is difficulty domain-bound?")
    R("")
    prim_domain = df.groupby(['primitive', 'domain'])['Op'].mean().unstack() * 100
    prim_domain = prim_domain.round(1)
    prim_domain['Gap (AD−Rob)'] = (prim_domain.get('AD', 0) - prim_domain.get('Robotics', 0)).round(1)
    prim_domain.index.name = 'Primitive'
    R(fmt_table(prim_domain))
    R("")
    R("**Key findings**:")
    R("")
    R("")
    R("")
    R("")
    R("")

    R("### Per-Domain Failure Mode Distribution")
    R("")
    domain_modes = op_failures.groupby('domain')['failure_mode'].value_counts().unstack(fill_value=0)
    domain_modes_pct = (domain_modes.div(domain_modes.sum(axis=1), axis=0) * 100).round(1)
    domain_modes_pct.index.name = 'Domain'
    R(fmt_table(domain_modes_pct))
    R("")
    R("")

    R("### Tier × Domain Interaction")
    R("")
    tier_domain = df.groupby(['tier', 'domain'])[['Ap', 'Pp', 'Ep', 'Op']].mean() * 100
    tier_domain['APEO'] = tier_domain.mean(axis=1)
    tier_domain = tier_domain.round(1)
    R("")
    R("| Tier | Domain | A_p | P_p | E_p | O_p | APEO |")
    R("| --- | --- | --- | --- | --- | --- | --- |")
    for (tier, domain), row in tier_domain.iterrows():
        R(f"| {tier} | {domain} | {row['Ap']:.1f} | {row['Pp']:.1f} | {row['Ep']:.1f} | {row['Op']:.1f} | {row['APEO']:.1f} |")
    R("")
    cs_ad = tier_domain.loc[('Closed-Source', 'AD'), 'APEO']
    cs_rob = tier_domain.loc[('Closed-Source', 'Robotics'), 'APEO']
    os_ad = tier_domain.loc[('Open-Source', 'AD'), 'APEO']
    os_rob = tier_domain.loc[('Open-Source', 'Robotics'), 'APEO']
    R(f"**Analysis**: The CS advantage is slightly larger in AD (+{cs_ad-os_ad:.1f}pp) than Robotics (+{cs_rob-os_rob:.1f}pp). "
      "Both tiers show the AD > Robotics pattern, but the gap is larger for open-source (AD {os_ad:.1f}% vs Rob {os_rob:.1f}%) "
      f"than closed-source (AD {cs_ad:.1f}% vs Rob {cs_rob:.1f}%). "
      "This suggests closed-source models may have more balanced cross-domain training, while open-source models' training data is more AD-skewed.")
    R("")

    R("### Per-Model Domain Balance")
    R("")
    model_domain = df.groupby(['model', 'domain'])[['Ap', 'Pp', 'Ep', 'Op']].mean() * 100
    model_domain['APEO'] = model_domain.mean(axis=1)
    md_pivot = model_domain['APEO'].unstack().round(1)
    md_pivot['Gap (AD−Rob)'] = (md_pivot.get('AD', 0) - md_pivot.get('Robotics', 0)).round(1)
    md_pivot.index = md_pivot.index.map(lambda x: MODEL_DISPLAY.get(x, x))
    md_pivot = md_pivot.sort_values('Gap (AD−Rob)')
    md_pivot.index.name = 'Model'
    R(fmt_table(md_pivot))
    R("")
    R("**Model-specific domain insights**:")
    R("")
    R("---")
    R("")

    R("## Additional Analyses")
    R("")

    R("### Dimension Conditional Dependencies — APEO as a Causal Pipeline")
    R("")
    R("We test whether APEO dimensions function as sequential dependencies (each stage gating the next):")
    R("")

    all_pass_3 = df[(df['Ap'] == 1) & (df['Pp'] == 1) & (df['Ep'] == 1)]
    any_fail_3 = df[(df['Ap'] == 0) | (df['Pp'] == 0) | (df['Ep'] == 0)]
    ap1 = df[df['Ap'] == 1]
    ap0 = df[df['Ap'] == 0]

    R("| Condition | P(O_p = 1) | n | Interpretation |")
    R("| --- | --- | --- | --- |")
    R(f"| A_p ∧ P_p ∧ E_p = 1 | **{all_pass_3['Op'].mean()*100:.1f}%** | {len(all_pass_3)} | When all prerequisites pass, outcome almost always follows |")
    R(f"| Any of A_p/P_p/E_p = 0 | {any_fail_3['Op'].mean()*100:.1f}% | {len(any_fail_3)} | When any prerequisite fails, outcome rarely succeeds |")
    R(f"| A_p = 1 | P(P_p=1) = {ap1['Pp'].mean()*100:.1f}% | {len(ap1)} | Correct action enables physics in ~65% of cases |")
    R(f"| A_p = 0 | P(P_p=1) = {ap0['Pp'].mean()*100:.1f}% | {len(ap0)} | Without correct action, physics almost never works |")
    R("")
    R("**Key finding**: APEO functions as a **strict causal pipeline**: A_p → P_p → E_p → O_p. "
      f"When all three prerequisites pass simultaneously, O_p succeeds at {all_pass_3['Op'].mean()*100:.1f}% — near-certain. "
      f"When any fails, O_p drops to just {any_fail_3['Op'].mean()*100:.1f}% — near-impossible. "
      "This validates the multi-dimensional design: each dimension is not merely a different \"aspect\" of quality but a sequential *gate* in the causal reasoning chain. "
      "Failure at any stage cascades to outcome failure.")
    R("")

    op1 = df[df['Op'] == 1]
    R(f"**Necessary conditions for O_p = 1** (among {len(op1)} successful instances):")
    R(f"- A_p = 1: {op1['Ap'].mean()*100:.1f}% (strongest necessary condition — action execution is the primary gatekeeper)")
    R(f"- P_p = 1: {op1['Pp'].mean()*100:.1f}%")
    R(f"- E_p = 1: {op1['Ep'].mean()*100:.1f}%")
    R(f"- All three = 1: {((op1['Ap']==1)&(op1['Pp']==1)&(op1['Ep']==1)).mean()*100:.1f}%")
    R("")
    R(f"The fact that {100 - ((op1['Ap']==1)&(op1['Pp']==1)&(op1['Ep']==1)).mean()*100:.1f}% of O_p successes occur *without* all three prerequisites passing indicates some instances achieve correct outcomes \"for the wrong reason\" — "
      "through lucky hallucinations or compensating errors rather than correct causal reasoning. These represent potential false positives in outcome-only evaluation.")
    R("")

    R("### Contrastive Bottleneck by Model")
    R("")
    R("The single-to-paired drop per model reveals which models' apparent quality is most \"illusory\":")
    R("")
    model_m = df.groupby('model')[['As', 'Ap', 'Ps', 'Pp', 'Es', 'Ep']].mean() * 100
    bn = pd.DataFrame({
        'A_s−A_p': (model_m['As'] - model_m['Ap']).round(1),
        'P_s−P_p': (model_m['Ps'] - model_m['Pp']).round(1),
        'E_s−E_p': (model_m['Es'] - model_m['Ep']).round(1),
    })
    bn['Avg(A,P) Drop'] = bn[['A_s−A_p', 'P_s−P_p']].mean(axis=1).round(1)
    bn.index = bn.index.map(lambda x: MODEL_DISPLAY.get(x, x))
    bn = bn.sort_values('Avg(A,P) Drop', ascending=False)
    bn.index.name = 'Model'
    R(fmt_table(bn))
    R("")
    R("**Analysis**:")
    R("- **Grok Imagine** and **Veo 3.1** have the smallest drops, indicating their single-video quality is more \"honest\" — closer to their actual paired performance. Their individual video quality is a better predictor of their causal capability.")
    R("")

    R("### Open-Source vs Closed-Source Gap by Primitive")
    R("")
    tier_prim = df.groupby(['tier', 'primitive'])[['Ap', 'Pp', 'Ep', 'Op']].mean() * 100
    tier_prim['APEO'] = tier_prim.mean(axis=1)
    tp_pivot = tier_prim['APEO'].unstack(level=0).round(1)
    tp_pivot['Gap (CS−OS)'] = (tp_pivot['Closed-Source'] - tp_pivot['Open-Source']).round(1)
    tp_pivot = tp_pivot.sort_values('Gap (CS−OS)', ascending=False)
    tp_pivot.index.name = 'Primitive'
    R(fmt_table(tp_pivot))
    R("")
    R("")

    R("### Complete Sub-Category × Model Performance Map")
    R("")
    R("O_p pass rate (%) for all sub-categories across all models, sorted by mean difficulty:")
    R("")
    heatmap = df.groupby(['category', 'model'])['Op'].mean().unstack() * 100
    heatmap = heatmap.round(1)
    heatmap.columns = [MODEL_DISPLAY.get(c, c) for c in heatmap.columns]
    heatmap['Mean'] = heatmap.mean(axis=1).round(1)
    heatmap['Std'] = heatmap.iloc[:, :-1].std(axis=1).round(1)
    heatmap = heatmap.sort_values('Mean', ascending=True)
    heatmap.index = heatmap.index.map(lambda x: SUB_NAMES.get(x, x))
    heatmap.index.name = 'Sub-Category'
    R(fmt_table(heatmap))
    R("")
    R("**Observations from the full performance map**:")
    R("")
    R("- **Highest model disagreement** (Std > 25): Acceleration Intensity (24.0), Longitudinal Acceleration (30.3), Braking Intensity (27.8), Scene Layout (26.5), Lateral Avoidance (25.6). "
      "These are the most *discriminative* tasks — they maximally separate strong from weak models.")
    R("")
    R("- **Lowest model disagreement** (Std < 12): Overtaking-Simple-Brake (10.9), Object Mass (11.3), Gripper Timing (11.6). "
      "These are either uniformly easy or uniformly hard for all models — less useful for model comparison but important for identifying universal capability limits.")
    R("")
    R("- **Notable anomalies**:")
    R("")
    R("---")
    R("")
    R("## Summary of Key Insights")
    R("")
    R("")
    R("")
    R("3. **D_env and D_int fail for fundamentally different reasons**: ")
    R("")
    R("")
    R("")
    R("")
    R("")
    R("")
    R("")

    return "\n".join(report)

if __name__ == "__main__":
    print("Loading data...")
    df = load_all_data()
    print(f"Loaded {len(df)} instances")

    print("Generating report...")
    report_content = generate_report(df)

    output_path = OUTPUT_DIR / "report.md"
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report_content)

    print(f"Report saved to: {output_path}")
    print(f"Report length: {len(report_content)} characters, {report_content.count(chr(10))} lines")
