import csv, json, os, re, sys, time, traceback, pathlib
import warnings
warnings.filterwarnings("ignore")

try:
    from google import genai
    from google.genai import types
except ImportError:
    sys.exit("Run: pip install google-genai")

try:
    from google.cloud import storage as gcs_storage
except ImportError:
    sys.exit("Run: pip install google-cloud-storage")

sys.stdout.reconfigure(line_buffering=True)

VERTEX_PROJECT  = os.environ.get("VERTEX_PROJECT",  "<REDACTED>")
VERTEX_LOCATION = os.environ.get("VERTEX_LOCATION", "global")
GCS_BUCKET      = os.environ.get("GCS_BUCKET",      "<REDACTED>")
GEMINI_MODEL    = "publishers/google/models/gemini-3.1-pro-preview"
CALL_DELAY      = 5
MAX_SCENES      = None

SCRIPT_DIR   = pathlib.Path(__file__).parent
SCRIPTS_DIR  = SCRIPT_DIR / "evalutaionscripts"
PROMPTS_DIR  = SCRIPT_DIR.parent / "modelinputs" / "prompts"
RESULTS_DIR  = SCRIPT_DIR / "evaluation_results_new"

MODELS = {
    "grok":       SCRIPT_DIR / "grokresults",
    "hunyuan":    SCRIPT_DIR / "hunyuanresults",
    "kling":      SCRIPT_DIR / "klingresults",
    "seedance2":  SCRIPT_DIR / "seedance2results",
    "seedance15": SCRIPT_DIR / "seedanceresults",
    "veo":        SCRIPT_DIR / "veoresults",
    "wan":        SCRIPT_DIR / "wanoutputs",
    "cogvideo":   SCRIPT_DIR / "cogvideooutputs",
    "cosmos":     SCRIPT_DIR / "cosmosoutputs",
}

CAT_RUNS = [
    ("cat1_accel",        "adaction/cat1", "ad_cat1", "prompt1", "prompt2",
     "evaluate_cat1_accel.py",         "cat_1_accel.csv",        ""),
    ("cat1_brake",        "adaction/cat1", "ad_cat1", "prompt1", "prompt3",
     "evaluate_cat1_brake.py",         "cat_1_brake.csv",        ""),

    ("cat2_simple_accel", "adaction/cat2", "ad_cat2", "prompt1", "prompt2",
     "evaluate_cat2_simple_accel.py",  "cat_2_simple_accel.csv", ""),
    ("cat2_simple_brake", "adaction/cat2", "ad_cat2", "prompt1", "prompt3",
     "evaluate_cat2_simple_brake.py",  "cat_2_simple_brake.csv", ""),
    ("cat2_hard_A",       "adaction/cat2", "ad_cat2", "prompt1", "prompt4",
     "evaluate_cat2_hard.py",          "cat_2_hard.csv",         "_hard_pass_A"),
    ("cat2_hard_B",       "adaction/cat2", "ad_cat2", "prompt1", "prompt5",
     "evaluate_cat2_hard.py",          "cat_2_hard.csv",         "_hard_pass_B"),

    ("cat3",              "adaction/cat3", "ad_cat3", "prompt1", "prompt2",
     "evaluate_cat3.py",               "cat_3.csv",              ""),
    ("cat4",              "adaction/cat4", "ad_cat4", "prompt1", "prompt2",
     "evaluate_cat4.py",               "cat_4.csv",              ""),
    ("cat5",              "adaction/cat5", "ad_cat5", "prompt1", "prompt2",
     "evaluate_cat5.py",               "cat_5.csv",              ""),

    ("cat6",              "adenv/Weather",   "weather",  "prompt1", "prompt2",
     "evaluate_cat6_weather.py",       "cat_6.csv",              ""),
    ("cat7",              "adenv/Road",      "road",     "prompt1", "prompt2",
     "evaluate_cat7_road.py",          "cat_7.csv",              ""),
    ("cat8",              "adenv/Obstacles", "obstacle", "prompt1", "prompt2",
     "evaluate_cat8_obstacles.py",     "cat_8.csv",              ""),
]

CSV_HEADER = [
    "scene_id", "model", "run", "video_A", "prompt_A", "video_B", "prompt_B",
    "A_single_obs", "A_single_score_A", "A_single_score_B",
    "A_paired_obs",  "A_paired_score",
    "P_single_obs",  "P_single_score_A", "P_single_score_B",
    "P_paired_obs",  "P_paired_score",
    "O_paired_obs",  "O_paired_score",
    "E_single_obs",  "E_single_score_A", "E_single_score_B",
    "E_paired_obs",  "E_paired_score",
    "error",
]

_PROMPT_CACHE: dict = {}

def load_system_prompt(script_name: str) -> str:
    if script_name in _PROMPT_CACHE:
        return _PROMPT_CACHE[script_name]
    path = SCRIPTS_DIR / script_name
    content = path.read_text(encoding="utf-8")
    m = re.search(r'SYSTEM_PROMPT\s*=\s*"""(.*?)"""', content, re.DOTALL)
    if not m:
        raise ValueError(f"Could not find SYSTEM_PROMPT in {script_name}")
    sp = m.group(1).lstrip('\\\n')
    _PROMPT_CACHE[script_name] = sp
    return sp


def find_video(model_dir: pathlib.Path, subdir: str, scene_id: str, prompt_col: str):
    pnum = prompt_col.replace("prompt", "")
    scene_path = model_dir / subdir / scene_id

    p1 = scene_path / f"prompt{pnum}.mp4"
    if p1.exists():
        return p1

    cat_part = pathlib.Path(subdir).name
    if cat_part.startswith("cat"):
        p2 = scene_path / f"{cat_part}_{scene_id}_prompt{pnum}.mp4"
        if p2.exists():
            return p2

    return None


def ensure_csv(out_path: pathlib.Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not out_path.exists():
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(CSV_HEADER)

def already_done(out_path: pathlib.Path, scene_id: str) -> bool:
    if not out_path.exists():
        return False
    with open(out_path, newline="", encoding="utf-8") as f:
        return any(
            r.get("scene_id") == scene_id and not r.get("error", "").strip()
            for r in csv.DictReader(f)
        )

def write_row(out_path, scene_id, model, run,
              vid_a, pA, vid_b, pB, result: dict, error: str = ""):
    A  = result.get("A_Adherence_Single",   {})
    Ap = result.get("A_Adherence_Paired",   {})
    P  = result.get("P_Process_Single",     {})
    Pp = result.get("P_Process_Paired",     {})
    O  = result.get("O_Outcome_Paired",     {})
    E  = result.get("E_Environment_Single", {})
    Ep = result.get("E_Environment_Paired", {})
    with open(out_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            scene_id, model, run, vid_a, pA, vid_b, pB,
            A.get("observation",""),  A.get("score_video_A",""), A.get("score_video_B",""),
            Ap.get("observation",""), Ap.get("score",""),
            P.get("observation",""),  P.get("score_video_A",""), P.get("score_video_B",""),
            Pp.get("observation",""), Pp.get("score",""),
            O.get("observation",""),  O.get("score",""),
            E.get("observation",""),  E.get("score_video_A",""), E.get("score_video_B",""),
            Ep.get("observation",""), Ep.get("score",""),
            error,
        ])


_gcs_client = None
_gcs_uploaded: dict = {}

def get_gcs_client():
    global _gcs_client
    if _gcs_client is None:
        _gcs_client = gcs_storage.Client(project=VERTEX_PROJECT)
    return _gcs_client


def upload_to_gcs(local_path: pathlib.Path) -> str:
    key = str(local_path)
    if key in _gcs_uploaded:
        return _gcs_uploaded[key]
    gcs = get_gcs_client()
    bucket = gcs.bucket(GCS_BUCKET)
    blob_name = f"videos/{local_path.parent.parent.parent.parent.name}/{local_path.parent.parent.parent.name}/{local_path.parent.parent.name}/{local_path.parent.name}/{local_path.name}"
    blob = bucket.blob(blob_name)
    if not blob.exists():
        print(f"    Uploading {local_path.name} -> gs://{GCS_BUCKET}/{blob_name}")
        blob.upload_from_filename(str(local_path), content_type="video/mp4")
    else:
        print(f"    Already in GCS: {local_path.name}")
    uri = f"gs://{GCS_BUCKET}/{blob_name}"
    _gcs_uploaded[key] = uri
    return uri


def upload_and_wait(paths: list) -> dict:
    result = {}
    for p in paths:
        result[str(p)] = upload_to_gcs(pathlib.Path(p))
    return result


def call_gemini(client, system_prompt: str,
                file_a: str, file_b: str,
                prompt_a: str, prompt_b: str) -> dict:
    user_msg = (
        "=== VIDEO A (Intervention A) ===\n"
        f"Generation Prompt A: {prompt_a}\n\n"
        "=== VIDEO B (Intervention B) ===\n"
        f"Generation Prompt B: {prompt_b}\n\n"
        "The two video files attached are Video A (first) and Video B (second).\n\n"
        "Using the A-P-O-E evaluation framework in your instructions, evaluate this pair. "
        "Output ONLY the JSON object as specified."
    )
    contents = [
        types.Content(role="user", parts=[
            types.Part(file_data=types.FileData(file_uri=file_a, mime_type="video/mp4")),
            types.Part(file_data=types.FileData(file_uri=file_b, mime_type="video/mp4")),
            types.Part(text=user_msg),
        ])
    ]
    resp = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
        ),
    )
    raw = resp.text.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return json.loads(raw)


def load_prompts(csv_stem: str) -> dict:
    path = PROMPTS_DIR / f"{csv_stem}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        return {r["id"].strip(): r for r in csv.DictReader(f) if r.get("id", "").strip()}


def run_one(client, model_name: str, model_dir: pathlib.Path,
            run_cfg: tuple, rows_by_id: dict, out_path: pathlib.Path):
    run_label, subdir, _, col_a, col_b, script_name, _, sid_suffix = run_cfg

    try:
        system_prompt = load_system_prompt(script_name)
    except Exception as e:
        print(f"    ERROR loading system prompt from {script_name}: {e}")
        return

    ensure_csv(out_path)

    all_ids = sorted(rows_by_id.keys(), key=lambda x: int(x))
    scene_ids = all_ids if MAX_SCENES is None else all_ids[:MAX_SCENES]

    needed = []
    for sid in scene_ids:
        scene_id_key = sid + sid_suffix
        if already_done(out_path, scene_id_key):
            continue
        va = find_video(model_dir, subdir, sid, col_a)
        vb = find_video(model_dir, subdir, sid, col_b)
        for v in (va, vb):
            if v and str(v) not in [str(x) for x in needed]:
                needed.append(v)

    if not needed:
        print(f"    All scenes already evaluated or videos missing.")
        return

    try:
        file_map_raw = upload_and_wait(needed)
        file_map = {pathlib.Path(k): v for k, v in file_map_raw.items()}
    except Exception as e:
        print(f"    ERROR during GCS upload: {e}")
        traceback.print_exc()
        return

    for sid in scene_ids:
        scene_id_key = sid + sid_suffix
        if already_done(out_path, scene_id_key):
            print(f"    [{sid}] Already done, skipping.")
            continue

        row     = rows_by_id[sid]
        pA      = row.get(col_a, "").strip()
        pB      = row.get(col_b, "").strip()
        va_path = find_video(model_dir, subdir, sid, col_a)
        vb_path = find_video(model_dir, subdir, sid, col_b)

        if not va_path or not vb_path:
            msg = f"Missing video: A={va_path} B={vb_path}"
            print(f"    [{sid}] {msg}")
            write_row(out_path, scene_id_key, model_name, run_label,
                      str(va_path), pA, str(vb_path), pB, {}, msg)
            continue

        fa = file_map.get(va_path)
        fb = file_map.get(vb_path)
        if not fa or not fb:
            msg = "Video not in GCS file_map after upload"
            print(f"    [{sid}] {msg}")
            write_row(out_path, scene_id_key, model_name, run_label,
                      va_path.name, pA, vb_path.name, pB, {}, msg)
            continue

        print(f"    [{sid}] Calling Vertex AI ({va_path.name} vs {vb_path.name}) ...")
        try:
            result = call_gemini(client, system_prompt, fa, fb, pA, pB)
            A_sA = result.get("A_Adherence_Single", {}).get("score_video_A", "?")
            A_sB = result.get("A_Adherence_Single", {}).get("score_video_B", "?")
            O_s  = result.get("O_Outcome_Paired",   {}).get("score", "?")
            E_s  = result.get("E_Environment_Paired",{}).get("score", "?")
            print(f"      A(A={A_sA},B={A_sB})  O={O_s}  E_pair={E_s}")
            write_row(out_path, scene_id_key, model_name, run_label,
                      va_path.name, pA, vb_path.name, pB, result)
        except Exception as e:
            print(f"      ERROR: {e}")
            traceback.print_exc()
            write_row(out_path, scene_id_key, model_name, run_label,
                      va_path.name, pA, vb_path.name, pB, {}, str(e))

        time.sleep(CALL_DELAY)


def main():
    requested = [a.lower() for a in sys.argv[1:]]
    active_models = {k: v for k, v in MODELS.items()
                     if not requested or k in requested}
    if not active_models:
        sys.exit(f"No matching models for: {requested}. Available: {list(MODELS)}")

    client = genai.Client(vertexai=True, project=VERTEX_PROJECT, location=VERTEX_LOCATION)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Vertex AI project : {VERTEX_PROJECT}")
    print(f"Vertex AI location: {VERTEX_LOCATION}")
    print(f"GCS bucket        : {GCS_BUCKET}")
    print(f"Gemini model      : {GEMINI_MODEL}")
    print(f"Models            : {list(active_models)}")
    print(f"Categories        : {[r[0] for r in CAT_RUNS]}")
    print(f"Results dir       : {RESULTS_DIR}\n")

    for model_name, model_dir in active_models.items():
        print(f"\n{'='*70}")
        print(f"  MODEL: {model_name}  ({model_dir.name})")
        print(f"{'='*70}")

        if not model_dir.exists():
            print(f"  [SKIP] Model directory not found: {model_dir}")
            continue

        out_model_dir = RESULTS_DIR / model_name
        out_model_dir.mkdir(parents=True, exist_ok=True)

        loaded_prompts: dict = {}

        for run_cfg in CAT_RUNS:
            run_label, subdir, csv_stem, col_a, col_b, script_name, out_csv, _ = run_cfg

            video_folder = model_dir / subdir
            if not video_folder.exists():
                print(f"\n  [SKIP] {run_label}: {video_folder} not found")
                continue

            if csv_stem not in loaded_prompts:
                loaded_prompts[csv_stem] = load_prompts(csv_stem)
            rows = loaded_prompts[csv_stem]

            out_path = out_model_dir / out_csv
            print(f"\n  [{run_label}] {subdir}  ({col_a} vs {col_b})  -> {out_csv}")

            run_one(client, model_name, model_dir, run_cfg, rows, out_path)

    print("\n\nAll done!")


if __name__ == "__main__":
    main()
