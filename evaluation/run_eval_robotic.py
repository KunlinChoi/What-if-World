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
    "seedance2":  SCRIPT_DIR / "seedance2results",
    "hunyuan":    SCRIPT_DIR / "hunyuanresults",
    "kling":      SCRIPT_DIR / "klingresults",
    "seedance15": SCRIPT_DIR / "seedanceresults",
    "veo":        SCRIPT_DIR / "veoresults",
    "wan":        SCRIPT_DIR / "wanoutputs",
    "cosmos":     SCRIPT_DIR / "cosmosoutputs",
    "cogvideo":   SCRIPT_DIR / "cogvideooutputs",
}

CAT_RUNS = [
    ("cat9",  "robotaction/cat1", "cat1", "cat_9.csv",  "evaluate_cat9.py"),
    ("cat10", "robotaction/cat2", "cat2", "cat_10.csv", "evaluate_cat10.py"),
    ("cat11", "robotaction/cat3", "cat3", "cat_11.csv", "evaluate_cat11.py"),
    ("cat12", "robotaction/cat4", "cat4", "cat_12.csv", "evaluate_cat12.py"),
    ("cat13", "robotenv/env1",    "env1", "cat_13.csv", "evaluate_cat13.py"),
    ("cat14", "robotenv/env2",    "env2", "cat_14.csv", "evaluate_cat14.py"),
    ("cat15", "robotenv/env3",    "env3", "cat_15.csv", "evaluate_cat15.py"),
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


def find_video(model_dir: pathlib.Path, subdir: str, scene_id: str, pnum: str):
    scene_path = model_dir / subdir / scene_id
    p1 = scene_path / f"prompt{pnum}.mp4"
    if p1.exists():
        return p1
    cat_part = pathlib.Path(subdir).name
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


def upload_and_wait(client, paths: list) -> dict:
    result = {}
    for p in paths:
        result[str(p)] = upload_to_gcs(pathlib.Path(p))
    return result


def call_gemini(client, system_prompt: str,
                file_a, file_b, prompt_a: str, prompt_b: str,
                expected_outcome: str = "") -> dict:
    user_msg = (
        "=== VIDEO A (Intervention A) ===\n"
        f"Generation Prompt A: {prompt_a}\n\n"
        "=== VIDEO B (Intervention B) ===\n"
        f"Generation Prompt B: {prompt_b}\n\n"
    )
    if expected_outcome.strip():
        user_msg += (
            "=== EXPECTED OUTCOME (Ground Truth for O Metric) ===\n"
            f"{expected_outcome}\n"
            "NOTE: Use the EXPECTED OUTCOME above ONLY when scoring O_Outcome_Paired. "
            "It describes the specific binary observable difference that SHOULD appear between A and B. "
            "For all other metrics (A, P, E), rely on the prompts and your visual observations.\n\n"
        )
    user_msg += (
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
        return {r["id"].strip(): r for r in csv.DictReader(f) if r.get("id","").strip()}


def run_one_category(client, model_name: str, model_dir: pathlib.Path,
                     run_label: str, subdir: str, csv_stem: str,
                     out_csv_name: str, script_name: str,
                     rows_by_id: dict, out_model_dir: pathlib.Path):

    out_path = out_model_dir / out_csv_name
    ensure_csv(out_path)

    try:
        system_prompt = load_system_prompt(script_name)
    except Exception as e:
        print(f"    ERROR loading system prompt from {script_name}: {e}")
        return

    all_ids = sorted(rows_by_id.keys(), key=lambda x: int(x))
    scene_ids = all_ids if MAX_SCENES is None else all_ids[:MAX_SCENES]
    print(f"    Scene IDs   : {scene_ids}")

    needed_paths = []
    for sid in scene_ids:
        if already_done(out_path, sid):
            continue
        va = find_video(model_dir, subdir, sid, "1")
        vb = find_video(model_dir, subdir, sid, "2")
        for v in (va, vb):
            if v and str(v) not in [str(x) for x in needed_paths]:
                needed_paths.append(v)

    if not needed_paths:
        print(f"    All {len(scene_ids)} scenes already evaluated.")
        return

    try:
        file_map_raw = upload_and_wait(client, needed_paths)
        file_map = {pathlib.Path(k): v for k, v in file_map_raw.items()}
    except Exception as e:
        print(f"    ERROR during GCS upload: {e}")
        traceback.print_exc()
        return

    for sid in scene_ids:
        if already_done(out_path, sid):
            print(f"    [{sid}] Already done, skipping.")
            continue

        row = rows_by_id[sid]
        pA  = row.get("prompt1", "").strip()
        pB  = row.get("prompt2", "").strip()
        expected_outcome = row.get("expected_outcome", "").strip()

        va_path = find_video(model_dir, subdir, sid, "1")
        vb_path = find_video(model_dir, subdir, sid, "2")

        if not va_path or not vb_path:
            msg = f"Missing video: A={va_path} B={vb_path}"
            print(f"    [{sid}] {msg}")
            write_row(out_path, sid, model_name, run_label,
                      str(va_path), pA, str(vb_path), pB, {}, msg)
            continue

        fa = file_map.get(va_path)
        fb = file_map.get(vb_path)
        if not fa or not fb:
            msg = "Video not in GCS file_map after upload"
            print(f"    [{sid}] {msg}")
            write_row(out_path, sid, model_name, run_label,
                      va_path.name, pA, vb_path.name, pB, {}, msg)
            continue

        print(f"    [{sid}] Calling Vertex AI ({va_path.name} vs {vb_path.name}) ...")
        try:
            result = call_gemini(client, system_prompt, fa, fb, pA, pB, expected_outcome)
            A_sA = result.get("A_Adherence_Single", {}).get("score_video_A", "?")
            A_sB = result.get("A_Adherence_Single", {}).get("score_video_B", "?")
            O_s  = result.get("O_Outcome_Paired",   {}).get("score", "?")
            E_s  = result.get("E_Environment_Paired",{}).get("score", "?")
            print(f"      A(A={A_sA},B={A_sB})  O={O_s}  E_pair={E_s}")
            write_row(out_path, sid, model_name, run_label,
                      va_path.name, pA, vb_path.name, pB, result)
        except Exception as e:
            print(f"      ERROR: {e}")
            traceback.print_exc()
            write_row(out_path, sid, model_name, run_label,
                      va_path.name, pA, vb_path.name, pB, {}, str(e))

        time.sleep(CALL_DELAY)


def main():
    client = genai.Client(vertexai=True, project=VERTEX_PROJECT, location=VERTEX_LOCATION)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Vertex AI project : {VERTEX_PROJECT}")
    print(f"Vertex AI location: {VERTEX_LOCATION}")
    print(f"GCS bucket        : {GCS_BUCKET}")
    print(f"Gemini model      : {GEMINI_MODEL}")
    print(f"Models        : {list(MODELS.keys())}")
    print(f"Categories    : {[r[0] for r in CAT_RUNS]}")
    print(f"Max scenes    : {MAX_SCENES} per category")
    print(f"Results dir   : {RESULTS_DIR}\n")

    loaded_prompts: dict = {}

    for model_name, model_dir in MODELS.items():
        print(f"\n{'='*70}")
        print(f"  MODEL: {model_name}  ({model_dir.name})")
        print(f"{'='*70}")

        if not model_dir.exists():
            print(f"  [SKIP] Model directory not found: {model_dir}")
            continue

        out_model_dir = RESULTS_DIR / model_name
        out_model_dir.mkdir(parents=True, exist_ok=True)

        for run_label, subdir, csv_stem, out_csv_name, script_name in CAT_RUNS:
            video_folder = model_dir / subdir
            if not video_folder.exists():
                print(f"\n  [SKIP] {run_label}: folder not found: {video_folder}")
                continue

            if csv_stem not in loaded_prompts:
                loaded_prompts[csv_stem] = load_prompts(csv_stem)
            rows = loaded_prompts[csv_stem]

            print(f"\n  [{model_name}][{run_label}] {subdir} -> {out_csv_name}")
            run_one_category(client, model_name, model_dir,
                             run_label, subdir, csv_stem,
                             out_csv_name, script_name,
                             rows, out_model_dir)

    print("\n\nAll done!")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
