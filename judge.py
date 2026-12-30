"""Preflight video pairs locally. Only --execute sends data to a paid Vertex AI judge."""
import argparse
import json
import os
from pathlib import Path
import re
import time

from prepare import BASE, digest, read_inputs, require
from report import decisions

RULES = BASE / "judge_prompts"
AXES = {"A": "Adherence", "P": "Process", "E": "Environment", "O": "Outcome"}
DEFAULT_JUDGE = "gemini-3.1-pro-preview"


def user_message(prompt_a, prompt_b, expected_outcome):
    user_msg = (
        "=== VIDEO A (Intervention A) ===\n"
        f"Generation Prompt A: {prompt_a}\n\n"
        "=== VIDEO B (Intervention B) ===\n"
        f"Generation Prompt B: {prompt_b}\n\n"
    )
    if expected_outcome:
        user_msg += (
            "=== EXPECTED OUTCOME (Ground Truth for O Metric) ===\n"
            f"{expected_outcome}\n"
            "NOTE: Use the EXPECTED OUTCOME above ONLY when scoring O_Outcome_Paired. "
            "It describes the specific binary observable difference that SHOULD appear between A and B. "
            "For all other metrics (A, P, E), rely on the prompts and your visual observations.\n\n"
        )
    return user_msg + (
        "The two video files attached are Video A (first) and Video B (second).\n\n"
        "Using the A-P-O-E evaluation framework in your instructions, evaluate this pair. "
        "Output ONLY the JSON object as specified."
    )


def flatten(text):
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    result = json.loads(raw)
    row = {}
    for a, label in AXES.items():
        for mode in (["Paired"] if a == "O" else ["Single", "Paired"]):
            obj = result[f"{a}_{label}_{mode}"]
            prefix = f"{a}_{mode.lower()}"
            obs = obj["observation"]
            require(isinstance(obs, str) and obs.strip(), f"Missing {prefix} observation")
            row[prefix + "_obs"] = obs
            if mode == "Paired":
                row[prefix + "_score"] = obj["score"]
            else:
                for s in "AB":
                    row[prefix + "_score_" + s] = obj["score_video_" + s]
    decisions(row)
    return row


def submit(client, judge, rubric, message, clips):
    from google.genai import types
    parts = [types.Part.from_bytes(data=b, mime_type="video/mp4") for b in clips]
    parts.append(types.Part.from_text(text=message))
    for attempt in range(3):
        try:
            result = client.models.generate_content(
                model=judge, contents=[types.Content(role="user", parts=parts)],
                config=types.GenerateContentConfig(system_instruction=rubric, temperature=0.0))
            return flatten(result.text)
        except Exception as err:
            if "429" not in str(err) or attempt == 2:
                raise
            time.sleep(30 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True, type=Path, help="Prepared dataset or local Hub snapshot")
    ap.add_argument("--videos", required=True, type=Path, help="One model and run directory")
    ap.add_argument("--model", required=True, help="Name of the model being evaluated")
    ap.add_argument("--run", required=True, type=int)
    ap.add_argument("--out", type=Path, help="Dedicated JSONL for this model and run")
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--limit", type=int, help="At most this many new judgments")
    ap.add_argument("--execute", action="store_true", help="Send prompts and both videos to Vertex AI. Costs apply.")
    args = ap.parse_args()
    require(args.run > 0 and (args.limit is None or args.limit > 0), "Run and limit must be positive")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.model), "Use a short model ID")
    require(args.videos.is_dir(), "Select the actual directory containing model videos")
    pairs, jobs = read_inputs(args.data)
    outcomes = json.loads((RULES / "outcomes.json").read_text(encoding="utf-8"))
    require({p["pair_id"] for p in pairs if p["domain"] == "manipulation"} == set(outcomes), "Outcome IDs")
    rubrics = {k: (RULES / (k + ".txt")).read_text(encoding="utf-8") for k in {p["category"] for p in pairs}}
    metadata = dict(model=args.model, run=args.run, judge=args.judge, protocol="wiw-paired-v1")
    done = {}
    if args.out and args.out.exists():
        data = args.out.read_bytes()
        require(not data or data.endswith(b"\n"), "Check the interrupted last record before resuming")
        for line in data.splitlines():
            r = json.loads(line)
            require(all(r[k] == v for k, v in metadata.items()), "Use a separate results file per run and judge")
            decisions(r)
            require(r["pair_id"] not in done, "Duplicate record")
            done[r["pair_id"]] = r["input_digest"]
    require(set(done) <= {p["pair_id"] for p in pairs}, "Unrecognized pair")
    pending, unavailable = [], []
    for p in pairs:
        pid = p["pair_id"]
        files = [(args.videos / jobs[p[f"input_{s}_id"]]["output_path"]).resolve() for s in "ab"]
        require(all(f.is_relative_to(args.videos.resolve()) for f in files), "Unexpected video location")
        if any(not f.is_file() or f.stat().st_size == 0 for f in files):
            require(pid not in done, "Missing previously judged video " + pid)
            unavailable.append(pid)
            continue
        message = user_message(p["prompt_a"], p["prompt_b"], outcomes.get(pid))
        pending.append((pid, files, rubrics[p["category"]], message))
    print(f"{len(pairs)} planned, {len(pending)} with both files, {len(done)} in output, {len(unavailable)} missing")
    if unavailable:
        print("Unavailable:", ", ".join(unavailable))
    if not args.execute:
        print("Offline only. No API calls or file writes.")
        return
    require(args.out and args.out.suffix == ".jsonl", "Provide --out FILE.jsonl")
    require(pending, "No available pairs")
    from google import genai
    client = genai.Client(vertexai=True, project=os.environ["VERTEX_PROJECT"],
                          location=os.getenv("VERTEX_LOCATION", "global"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    for pid, files, rubric, message in pending:
        if pid not in done and args.limit and count >= args.limit:
            continue
        clips = [p.read_bytes() for p in files]
        require(all(b"ftyp" in b[:64] for b in clips), f"Invalid MP4 header at {pid}")
        stamp = digest(json.dumps([rubric, message, *map(digest, clips)]).encode())
        if pid in done:
            require(done[pid] == stamp, "Inputs changed for " + pid)
            continue
        if count:
            time.sleep(5)
        print("Judging", pid, flush=True)
        scores = submit(client, args.judge, rubric, message, clips)
        with args.out.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(dict(**metadata, pair_id=pid, input_digest=stamp, **scores), ensure_ascii=False) + "\n")
        count += 1
    print(count, "new scores saved")


if __name__ == "__main__":
    main()
