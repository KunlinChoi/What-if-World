"""Prepare a local What-If World generation directory from a Hub ID or local dataset."""
import argparse
import hashlib
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
LOCK = json.loads((BASE / "reference/inputs.json").read_text(encoding="utf-8"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def read_inputs(folder):
    tables = []
    for name in ("pairs", "generation"):
        rel = f"downloads/{name}.jsonl"
        blob = (folder / rel).read_bytes()
        require(digest(blob.replace(b"\r\n", b"\n")) == LOCK[rel], f"Unexpected version of {rel}")
        tables.append([json.loads(line) for line in blob.splitlines()])
    pairs, rows = tables
    jobs = {j["input_id"]: j for j in rows}
    require(len(jobs) == len(rows) == 575 and len(pairs) == 319, "Incomplete release")
    for job in rows:
        require(re.fullmatch(r"(ad|robot)(action|env)/[A-Za-z0-9]+/[0-9]+/prompt[1-5]\.mp4",
                             job["output_path"]), "Unsafe output name")
        require(LOCK["frames"][job["frame_id"]] == job["frame_sha256"], "Image digest mismatch")
    for pair in pairs:
        for side in ("a", "b"):
            j = jobs[pair[f"input_{side}_id"]]
            require(j["frame_id"] == pair[f"frame_{side}_id"] and j["prompt"] == pair[f"prompt_{side}"],
                    f"Branch mismatch in {pair['pair_id']}")
    return pairs, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Local dataset directory or owner/what-if-world")
    parser.add_argument("--revision", help="Optional Hugging Face commit ID")
    parser.add_argument("--out", type=Path, required=True, help="New local directory")
    args = parser.parse_args()
    folder = Path(args.dataset)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(repo_id=args.dataset, repo_type="dataset", revision=args.revision,
                                        allow_patterns=["downloads/*.jsonl", "data/frames/*.parquet"]))
        print("Downloaded snapshot", folder.name)
    pairs, jobs = read_inputs(folder)
    shards = sorted((folder / "data/frames").glob("test*.parquet"))
    require(len(shards) == 4, "Use the full image-to-video dataset with the frames config")
    from pyarrow import parquet as pq
    output = args.out
    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    lookup = {}
    for file in shards:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=4):
            for x in batch.to_pylist():
                fid = x["frame_id"]
                raw = x["image"]["bytes"]
                require(fid not in lookup and LOCK["frames"][fid] == digest(raw) == x["sha256"], fid)
                ext = ".png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else ".jpg"
                rel = f"frames/{fid}{ext}"
                (output / rel).write_bytes(raw)
                lookup[fid] = rel
    require(set(lookup) == set(LOCK["frames"]), "Image coverage mismatch")
    (output / "downloads").mkdir()
    for name in ("pairs", "generation"):
        rel = f"downloads/{name}.jsonl"
        (output / rel).write_bytes((folder / rel).read_bytes())
    with (output / "jobs.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for job in jobs.values():
            row = {k: job[k] for k in ("input_id", "prompt", "output_path")}
            row["image"] = lookup[job["frame_id"]]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(pairs)} pairs, {len(jobs)} requests, {len(lookup)} verified images in {output}")


if __name__ == "__main__":
    main()
