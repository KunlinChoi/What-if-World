import os
import csv
import json
import sys
import time
import requests
from typing import Optional

sys.stdout.reconfigure(line_buffering=True)

API_KEY       = "<REDACTED>"

SCRIPT_DIR    = os.path.dirname(os.path.abspath(__file__))
MODELINPUTS   = os.path.join(SCRIPT_DIR, "modelinputs")
PROMPTS_DIR   = os.path.join(MODELINPUTS, "prompts")
BASE_OUTPUT   = os.path.join(SCRIPT_DIR, "modeloutputs", "seedanceresults")

CREATE_URL    = "https://api.kie.ai/api/v1/jobs/createTask"
STATUS_URL    = "https://api.kie.ai/api/v1/jobs/recordInfo"
UPLOAD_URL    = "https://tmpfiles.org/api/v1/upload"

POLL_INTERVAL = 20
MAX_WAIT      = 900

ASPECT_RATIO   = "1:1"
RESOLUTION     = "480p"
DURATION       = "4"
FIXED_LENS     = False
GENERATE_AUDIO = False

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


def upload_to_litterbox(file_path: str) -> Optional[str]:
    for attempt in range(1, 4):
        try:
            with open(file_path, "rb") as fh:
                r = requests.post(
                    UPLOAD_URL,
                    files={"file": (os.path.basename(file_path), fh, "image/jpeg")},
                    timeout=60,
                    verify=False,
                )
            if r.status_code == 200:
                data = r.json()
                if data.get("status") == "success":
                    raw_url = data["data"]["url"]
                    url = raw_url.replace("tmpfiles.org/", "tmpfiles.org/dl/", 1)
                    print(f"      Uploaded -> {url}")
                    return url
            print(f"      Upload attempt {attempt} failed: {r.status_code} {r.text[:120]}")
        except Exception as exc:
            print(f"      Upload attempt {attempt} ERROR: {exc}")
        time.sleep(5)
    return None


def submit_video_job(image_url: str, prompt: str) -> Optional[str]:
    payload = {
        "model": "bytedance/seedance-1.5-pro",
        "input": {
            "prompt": prompt,
            "input_urls": [image_url],
            "aspect_ratio": ASPECT_RATIO,
            "resolution": RESOLUTION,
            "duration": DURATION,
            "fixed_lens": FIXED_LENS,
            "generate_audio": GENERATE_AUDIO,
        }
    }
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        r = requests.post(CREATE_URL, json=payload, headers=headers, timeout=30)
        r.raise_for_status()
        data = r.json()
        print(f"      Submit: code={data.get('code')} msg={data.get('msg')}")
        return data.get("data", {}).get("taskId")
    except Exception as exc:
        print(f"      ERROR submitting job: {exc}")
        return None


def poll_for_video(task_id: str) -> Optional[str]:
    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }
    elapsed = 0
    while elapsed < MAX_WAIT:
        time.sleep(POLL_INTERVAL)
        elapsed += POLL_INTERVAL
        try:
            r = requests.get(
                STATUS_URL,
                params={"taskId": task_id},
                headers=headers,
                timeout=30,
            )
            r.raise_for_status()
            task_data = r.json().get("data") or {}
            state = (task_data.get("state") or "").lower()
            print(f"      [{elapsed}s] state={state}")

            if state == "success":
                try:
                    result = json.loads(task_data.get("resultJson", ""))
                    urls = result.get("resultUrls", [])
                    if urls:
                        return urls[0]
                    print(f"      No resultUrls in resultJson.")
                except Exception as exc:
                    print(f"      Could not parse resultJson: {exc}")
                return None

            if state == "fail":
                print(f"      Job failed: {task_data.get('failCode')} {task_data.get('failMsg')}")
                return None

        except Exception as exc:
            print(f"      ERROR polling: {exc}")

    print(f"      Timed out waiting for taskId={task_id}")
    return None


def download_video(video_url: str, dest_path: str) -> bool:
    try:
        r = requests.get(video_url, stream=True, timeout=120)
        r.raise_for_status()
        with open(dest_path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=8192):
                fh.write(chunk)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"      OK Saved: {dest_path} ({size_mb:.1f} MB)")
        return True
    except Exception as exc:
        print(f"      ERROR downloading video: {exc}")
        return False


def resolve_image_path(img_col: str, csv_path: str) -> Optional[str]:
    prompts_dir = os.path.dirname(csv_path)
    abs_path = os.path.normpath(os.path.join(prompts_dir, img_col.strip()))
    if os.path.isfile(abs_path):
        return abs_path
    print(f"      WARNING: image not found at {abs_path}")
    return None


IMAGE_CACHE = {}

def generate_one_video(
    label: str,
    prompt: str,
    img_col: str,
    csv_path: str,
    dest_path: str,
) -> None:
    if os.path.exists(dest_path):
        print(f"      [{label}] Already exists, skipping.")
        return

    img_path = resolve_image_path(img_col, csv_path)
    if not img_path:
        print(f"      [{label}] Image missing, skipping.")
        return

    if img_path in IMAGE_CACHE:
        image_url = IMAGE_CACHE[img_path]
    else:
        print(f"      [{label}] Uploading image: {os.path.basename(img_path)}")
        image_url = upload_to_litterbox(img_path)
        if image_url:
            IMAGE_CACHE[img_path] = image_url

    if not image_url:
        print(f"      [{label}] Upload failed, skipping.")
        return

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        if attempt > 1:
            print(f"      [{label}] Retry {attempt}/{max_retries} for job submission...")

        print(f"      [{label}] Submitting job ...")
        task_id = submit_video_job(image_url, prompt)
        if not task_id:
            print(f"      [{label}] No taskId returned, will retry." if attempt < max_retries else f"      [{label}] Failed to submit job.")
            time.sleep(5)
            continue

        print(f"      [{label}] Polling taskId={task_id[:16]}...")
        video_url = poll_for_video(task_id)
        if not video_url:
            print(f"      [{label}] Could not get video URL, will retry." if attempt < max_retries else f"      [{label}] Max retries reached, skipping.")
            time.sleep(5)
            continue

        print(f"      [{label}] Downloading ...")
        if download_video(video_url, dest_path):
            break
        else:
            print(f"      [{label}] Download failed, will retry." if attempt < max_retries else f"      [{label}] Max download retries reached.")
            time.sleep(5)


def process_csv(csv_path: str, subdir: str) -> None:
    csv_name = os.path.basename(csv_path)
    print(f"\n{'='*70}")
    print(f"  CSV: {csv_name}  ->  {subdir}")
    print(f"{'='*70}")

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = [r for r in reader if r.get("id", "").strip()]

    print(f"  {len(rows)} rows to process.")

    for i, row in enumerate(rows, 1):
        row_id      = row["id"].strip()
        prompt1     = row["prompt1"].strip()
        prompt2     = row["prompt2"].strip()
        img_prompt1 = row["img_prompt1"].strip()
        img_prompt2 = row["img_prompt2"].strip()

        out_dir = os.path.join(BASE_OUTPUT, subdir, row_id)
        os.makedirs(out_dir, exist_ok=True)

        p1_path = os.path.join(out_dir, "prompt1.mp4")
        p2_path = os.path.join(out_dir, "prompt2.mp4")

        print(f"\n  [{i}/{len(rows)}] id={row_id}  ->  {out_dir}")

        generate_one_video("prompt1", prompt1, img_prompt1, csv_path, p1_path)
        generate_one_video("prompt2", prompt2, img_prompt2, csv_path, p2_path)


def main():
    print(f"Model outputs will be saved to: {BASE_OUTPUT}")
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
