import os, csv, json, sys, time
import requests
from PIL import Image
from typing import Optional

sys.stdout.reconfigure(line_buffering=True)

API_KEY        = "<REDACTED>"
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR    = os.path.join(SCRIPT_DIR, "modelinputs", "prompts")
BASE_OUTPUT    = os.path.join(SCRIPT_DIR, "modeloutputs", "klingresults")

CREATE_URL     = "https://api.kie.ai/api/v1/jobs/createTask"
STATUS_URL     = "https://api.kie.ai/api/v1/jobs/recordInfo"
UPLOAD_URL     = "https://tmpfiles.org/api/v1/upload"

MODEL          = "kling-3.0/video"
DURATION       = "4"
MODE           = "std"
SOUND          = False

POLL_INTERVAL  = 20
MAX_WAIT       = 900
MAX_RETRIES    = 3

ADACTION_CSVS = {
    "ad_cat1": (os.path.join("adaction", "cat1"), 3),
    "ad_cat2": (os.path.join("adaction", "cat2"), 5),
    "ad_cat3": (os.path.join("adaction", "cat3"), 2),
    "ad_cat4": (os.path.join("adaction", "cat4"), 2),
    "ad_cat5": (os.path.join("adaction", "cat5"), 2),
}

OTHER_CSVS = {
    "weather":  os.path.join("adenv", "Weather"),
    "road":     os.path.join("adenv", "Road"),
    "obstacle": os.path.join("adenv", "Obstacles"),
    "cat1":     os.path.join("robotaction", "cat1"),
    "cat2":     os.path.join("robotaction", "cat2"),
    "cat3":     os.path.join("robotaction", "cat3"),
    "cat4":     os.path.join("robotaction", "cat4"),
    "env1":     os.path.join("robotenv", "env1"),
    "env2":     os.path.join("robotenv", "env2"),
    "env3":     os.path.join("robotenv", "env3"),
}

UPLOAD_SESSION = requests.Session()
API_SESSION    = requests.Session()
API_SESSION.headers.update({
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
})

IMAGE_CACHE: dict = {}


def prepare_image(file_path: str) -> str:
    img = Image.open(file_path)
    w, h = img.size
    if w >= 300 and h >= 300:
        return file_path
    scale = 300 / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    tmp_path = file_path + "_resized.jpg"
    img.convert("RGB").save(tmp_path, "JPEG")
    print(f"      Resized {w}x{h} -> {new_w}x{new_h} for upload")
    return tmp_path


def upload_image(file_path: str) -> Optional[str]:
    upload_path = prepare_image(file_path)
    for attempt in range(1, 4):
        try:
            with open(upload_path, "rb") as fh:
                r = UPLOAD_SESSION.post(
                    UPLOAD_URL,
                    files={"file": (os.path.basename(file_path), fh, "image/jpeg")},
                    timeout=60,
                    verify=False,
                )
            if r.status_code == 200:
                data = r.json()
                if data.get("status") == "success":
                    raw_url = data["data"]["url"]
                    direct_url = raw_url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)
                    if upload_path != file_path:
                        os.unlink(upload_path)
                    return direct_url
            print(f"      Upload attempt {attempt} error: {r.status_code} {r.text[:120]}")
        except Exception as e:
            print(f"      Upload attempt {attempt} ERROR: {e}")
        time.sleep(5)
    if upload_path != file_path and os.path.exists(upload_path):
        os.unlink(upload_path)
    return None


def upload_to_litterbox(file_path: str) -> Optional[str]:
    if file_path in IMAGE_CACHE:
        print(f"      (cached) {IMAGE_CACHE[file_path]}")
        return IMAGE_CACHE[file_path]
    url = upload_image(file_path)
    if url:
        print(f"      Uploaded -> {url}")
        IMAGE_CACHE[file_path] = url
        return url
    print(f"      Upload failed after retries.")
    return None


def submit_video_job(image_url: str, prompt: str) -> Optional[str]:
    payload = {
        "model": MODEL,
        "input": {
            "prompt":         prompt,
            "image_urls":     [image_url],
            "duration":       DURATION,
            "mode":           MODE,
            "sound":          SOUND,
            "multi_shots":    False,
            "kling_elements": [],
            "multi_prompt":   [],
        },
    }
    try:
        r = API_SESSION.post(CREATE_URL, json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        print(f"      Submit: code={data.get('code')} msg={data.get('msg')}")
        return data.get("data", {}).get("taskId")
    except Exception as e:
        print(f"      ERROR submitting: {e}")
    return None


def poll_for_video(task_id: str) -> Optional[str]:
    elapsed = 0
    while elapsed < MAX_WAIT:
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL
        try:
            r = API_SESSION.get(STATUS_URL, params={"taskId": task_id}, timeout=30)
            r.raise_for_status()
            task_data = r.json().get("data") or {}
            state = (task_data.get("state") or "").lower()
            print(f"      [{elapsed}s] state={state}")

            if state == "success":
                try:
                    urls = json.loads(task_data.get("resultJson", "")).get("resultUrls", [])
                    if urls:
                        return urls[0]
                    print(f"      No resultUrls in resultJson.")
                except Exception as e:
                    print(f"      Could not parse resultJson: {e}")
                return None

            if state == "fail":
                print(f"      Job failed: {task_data.get('failCode')} {task_data.get('failMsg')}")
                return None

        except Exception as e:
            print(f"      ERROR polling: {e}")

    print(f"      Timed out waiting for taskId={task_id}")
    return None


def download_video(video_url: str, dest_path: str) -> bool:
    try:
        r = API_SESSION.get(video_url, stream=True, timeout=180)
        r.raise_for_status()
        with open(dest_path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=8192):
                fh.write(chunk)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"      OK Saved: {dest_path} ({size_mb:.1f} MB)")
        return True
    except Exception as e:
        print(f"      ERROR downloading: {e}")
    return False


def resolve_image_path(img_col: str, csv_path: str) -> Optional[str]:
    abs_path = os.path.normpath(
        os.path.join(os.path.dirname(csv_path), img_col.strip())
    )
    if os.path.isfile(abs_path):
        return abs_path
    print(f"      WARNING: image not found at {abs_path}")
    return None


def generate_one_video(label: str, prompt: str, img_col: str,
                       csv_path: str, dest_path: str) -> None:
    if os.path.exists(dest_path):
        print(f"      [{label}] Already exists, skipping.")
        return

    img_path = resolve_image_path(img_col, csv_path)
    if not img_path:
        print(f"      [{label}] Image missing, skipping.")
        return

    image_url = upload_to_litterbox(img_path)
    if not image_url:
        print(f"      [{label}] Upload failed, skipping.")
        return

    for attempt in range(1, MAX_RETRIES + 1):
        if attempt > 1:
            print(f"      [{label}] Retry {attempt}/{MAX_RETRIES}...")

        print(f"      [{label}] Submitting job...")
        task_id = submit_video_job(image_url, prompt)
        if not task_id:
            time.sleep(5)
            continue

        print(f"      [{label}] Polling taskId={task_id[:20]}...")
        video_url = poll_for_video(task_id)
        if not video_url:
            time.sleep(5)
            continue

        print(f"      [{label}] Downloading...")
        if download_video(video_url, dest_path):
            break
        time.sleep(5)
    else:
        print(f"      [{label}] Max retries reached, skipping.")


def process_csv_nprompts(csv_path: str, subdir: str, n_prompts: int) -> None:
    csv_name = os.path.basename(csv_path)
    print(f"\n{'='*70}")
    print(f"  CSV: {csv_name}  ->  {subdir}  [{n_prompts} prompts/row]")
    print(f"{'='*70}")

    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("id", "").strip()]

    print(f"  {len(rows)} rows to process.")

    for i, row in enumerate(rows, 1):
        row_id = row["id"].strip()
        out_dir = os.path.join(BASE_OUTPUT, subdir, row_id)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n  [{i}/{len(rows)}] id={row_id}  ->  {out_dir}")

        for n in range(1, n_prompts + 1):
            generate_one_video(
                f"prompt{n}",
                row[f"prompt{n}"].strip(),
                row[f"img_prompt{n}"].strip(),
                csv_path,
                os.path.join(out_dir, f"prompt{n}.mp4"),
            )


def process_csv_2prompts(csv_path: str, subdir: str) -> None:
    csv_name = os.path.basename(csv_path)
    print(f"\n{'='*70}")
    print(f"  CSV: {csv_name}  ->  {subdir}  [2 prompts/row]")
    print(f"{'='*70}")

    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("id", "").strip()]

    print(f"  {len(rows)} rows to process.")

    for i, row in enumerate(rows, 1):
        row_id = row["id"].strip()
        out_dir = os.path.join(BASE_OUTPUT, subdir, row_id)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n  [{i}/{len(rows)}] id={row_id}  ->  {out_dir}")

        for n in range(1, 3):
            generate_one_video(
                f"prompt{n}",
                row[f"prompt{n}"].strip(),
                row[f"img_prompt{n}"].strip(),
                csv_path,
                os.path.join(out_dir, f"prompt{n}.mp4"),
            )


def main():
    print(f"Model: {MODEL}  Mode: {MODE}  Duration: {DURATION}s")
    print(f"Output -> {BASE_OUTPUT}")
    os.makedirs(BASE_OUTPUT, exist_ok=True)

    for csv_stem, (subdir, n_prompts) in ADACTION_CSVS.items():
        csv_file = os.path.join(PROMPTS_DIR, f"{csv_stem}.csv")
        if not os.path.exists(csv_file):
            print(f"\n[SKIP] CSV not found: {csv_file}")
            continue
        process_csv_nprompts(csv_file, subdir, n_prompts)

    for csv_stem, subdir in OTHER_CSVS.items():
        csv_file = os.path.join(PROMPTS_DIR, f"{csv_stem}.csv")
        if not os.path.exists(csv_file):
            print(f"\n[SKIP] CSV not found: {csv_file}")
            continue
        process_csv_2prompts(csv_file, subdir)

    print("\n\nAll done!")


if __name__ == "__main__":
    main()
