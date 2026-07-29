import os, csv, json, sys, time
import requests
from typing import Optional

sys.stdout.reconfigure(line_buffering=True)

API_KEY        = "<REDACTED>"
SCRIPT_DIR     = os.path.dirname(os.path.abspath(__file__))
PROMPTS_DIR    = os.path.join(SCRIPT_DIR, "modelinputs", "prompts")
BASE_OUTPUT    = os.path.join(SCRIPT_DIR, "modeloutputs", "veoresults")

CREATE_URL     = "https://api.kie.ai/api/v1/veo/generate"
STATUS_URL     = "https://api.kie.ai/api/v1/veo/record-info"
LITTERBOX_URL  = "https://litterbox.catbox.moe/resources/internals/api.php"

MODEL          = "<VEO_MODEL_ID>"
RESOLUTION     = "720p"
ASPECT_RATIO   = "16:9"
SEEDS          = 10001
GENERATION_TYPE = "FIRST_AND_LAST_FRAMES_2_VIDEO"

POLL_INTERVAL  = 20
MAX_WAIT       = 1200
MAX_RETRIES    = 3

CSV_TO_SUBDIR = {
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

LITTER_SESSION = requests.Session()
API_SESSION    = requests.Session()
API_SESSION.headers.update({
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type":  "application/json",
})

IMAGE_CACHE: dict = {}


def upload_to_litterbox(file_path: str) -> Optional[str]:
    if file_path in IMAGE_CACHE:
        print(f"      (cached) {IMAGE_CACHE[file_path]}")
        return IMAGE_CACHE[file_path]
    try:
        with open(file_path, "rb") as fh:
            r = LITTER_SESSION.post(
                LITTERBOX_URL,
                data={"reqtype": "fileupload", "time": "72h"},
                files={"fileToUpload": (os.path.basename(file_path), fh, "image/jpeg")},
                timeout=60,
            )
        if r.status_code == 200 and r.text.strip().startswith("http"):
            url = r.text.strip()
            print(f"      Uploaded -> {url}")
            IMAGE_CACHE[file_path] = url
            return url
        print(f"      Litterbox error: {r.status_code} {r.text[:200]}")
    except Exception as e:
        print(f"      ERROR uploading: {e}")
    return None


def submit_video_job(image_url: str, prompt: str) -> Optional[str]:
    payload = {
        "prompt":          prompt,
        "imageUrls":       [image_url],
        "model":           MODEL,
        "resolution":      RESOLUTION,
        "aspect_ratio":    ASPECT_RATIO,
        "seeds":           SEEDS,
        "generationType":  GENERATION_TYPE,
        "enableFallback":  False,
        "enableTranslation": False,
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
            data = r.json().get("data") or {}
            success_flag = data.get("successFlag")
            error_code   = data.get("errorCode")
            response     = data.get("response") or {}

            if success_flag == 1:
                urls = response.get("resultUrls") or []
                print(f"      [{elapsed}s] state=success")
                if urls:
                    return urls[0]
                print(f"      No resultUrls in response.")
                return None

            if error_code is not None:
                print(f"      [{elapsed}s] state=fail  errorCode={error_code}  msg={data.get('errorMessage')}")
                return None

            print(f"      [{elapsed}s] state=waiting")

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

    print(f"      [{label}] Uploading image: {os.path.basename(img_path)}")
    image_url = upload_to_litterbox(img_path)
    if not image_url:
        print(f"      [{label}] Upload failed, skipping.")
        return

    for attempt in range(1, MAX_RETRIES + 1):
        if attempt > 1:
            print(f"      [{label}] Retry {attempt}/{MAX_RETRIES}...")

        print(f"      [{label}] Submitting job ...")
        task_id = submit_video_job(image_url, prompt)
        if not task_id:
            time.sleep(5)
            continue

        print(f"      [{label}] Polling taskId={task_id[:16]}...")
        video_url = poll_for_video(task_id)
        if not video_url:
            time.sleep(5)
            continue

        print(f"      [{label}] Downloading ...")
        if download_video(video_url, dest_path):
            break
        time.sleep(5)
    else:
        print(f"      [{label}] Max retries reached, skipping.")


def process_csv(csv_path: str, subdir: str) -> None:
    csv_name = os.path.basename(csv_path)
    print(f"\n{'='*70}")
    print(f"  CSV: {csv_name}  ->  {subdir}")
    print(f"{'='*70}")

    with open(csv_path, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("id", "").strip()]

    print(f"  {len(rows)} rows to process.")

    for i, row in enumerate(rows, 1):
        row_id      = row["id"].strip()
        prompt1     = row["prompt1"].strip()
        prompt2     = row["prompt2"].strip()
        img_prompt1 = row["img_prompt1"].strip()
        img_prompt2 = row["img_prompt2"].strip()

        out_dir = os.path.join(BASE_OUTPUT, subdir, row_id)
        os.makedirs(out_dir, exist_ok=True)

        print(f"\n  [{i}/{len(rows)}] id={row_id}  ->  {out_dir}")

        generate_one_video("prompt1", prompt1, img_prompt1, csv_path,
                           os.path.join(out_dir, "prompt1.mp4"))
        generate_one_video("prompt2", prompt2, img_prompt2, csv_path,
                           os.path.join(out_dir, "prompt2.mp4"))


def main():
    print(f"Model: {MODEL}  Resolution: {RESOLUTION}  Seeds: {SEEDS}")
    print(f"Output -> {BASE_OUTPUT}")
    os.makedirs(BASE_OUTPUT, exist_ok=True)

    for csv_stem, subdir in CSV_TO_SUBDIR.items():
        csv_file = os.path.join(PROMPTS_DIR, f"{csv_stem}.csv")
        if not os.path.exists(csv_file):
            print(f"\n[SKIP] CSV not found: {csv_file}")
            continue
        process_csv(csv_file, subdir)

    print("\n\nAll done!")


if __name__ == "__main__":
    main()
