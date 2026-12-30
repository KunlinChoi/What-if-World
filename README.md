# What-If World

**A Contrastive Reasoning Benchmark for Video World Models in Embodied Scenarios**

**Accepted at ICLR 2027** · [arXiv:2605.27589](https://arxiv.org/abs/2605.27589) · [Dataset on Hugging Face](https://huggingface.co/datasets/Damian969/What-If-World)

We introduce What-If World, a contrastive reasoning benchmark of 319 prompt pairs grounded in real frames from nuScenes and DROID. The two prompts in each pair describe the same scene with a single physical variable altered, drawn from a taxonomy of six variables shared across driving and manipulation. The prompts differ only slightly in wording, but the correct videos should diverge substantially.

## Quick start

Run these commands from the repository root with Python 3.12. You can download the dataset and [check the reference scores](#reference-scores) without signing in or using an API key.

```bash
python report.py
python -m pip install -r requirements.txt
python prepare.py Damian969/What-If-World --out inputs
```

The first command verifies Table 2 offline. The next two install the preparation tools and download the prompts and initial frames into a new `inputs/` directory. For a local dataset or a pinned revision, see [Prepare the benchmark](#prepare-the-benchmark).

| Goal | Resource | Output |
|---|---|---|
| [Reproduce Table 2](#reproduce-table-2-offline) | [Reference decisions](reference/decisions.csv) and [run metadata](reference/runs.csv) | Scores for nine models over three runs |
| [Prepare inputs](#prepare-the-benchmark) | [Damian969/What-If-World](https://huggingface.co/datasets/Damian969/What-If-World) · [Pairs](https://huggingface.co/datasets/Damian969/What-If-World/viewer/pairs/test) · [Frames](https://huggingface.co/datasets/Damian969/What-If-World/viewer/frames/test) | 319 pairs, 575 generation jobs and 256 verified images |
| [Evaluate a model](#match-videos-to-prompts) | [Generation requests](https://huggingface.co/datasets/Damian969/What-If-World/viewer/generation/test) and [judge prompts](judge_prompts/) | Coverage checks and optional Gemini scores |

Use your own image-to-video model to produce the clips. The repository contains three scripts. `prepare.py` prepares inputs, `judge.py` checks or scores video pairs, and `report.py` summarizes the scores. Only live scoring requires Google credentials and can incur charges.

## Reference scores

Gemini 3.1 Pro scored the nine models across three runs each. The table pools valid comparisons. Higher percentages indicate more checks passed. SD measures variation in the paired score across runs.

| Model | Scored comparisons | Single (%) | Paired (%) | SD (pp) |
|---|---:|---:|---:|---:|
| Grok Imagine | 951 | 69.6 | 52.9 | 1.92 |
| Veo 3.1 | 957 | 69.2 | 51.4 | 0.48 |
| Seedance 2.0 | 957 | 70.1 | 44.2 | 2.04 |
| Kling 3.0 | 951 | 64.1 | 40.4 | 1.54 |
| Cosmos-Predict2-2B | 957 | 52.8 | 34.2 | 1.39 |
| Seedance 1.5 | 957 | 49.4 | 30.0 | 2.33 |
| Wan2.2-5B | 957 | 47.6 | 28.9 | 2.34 |
| HunyuanVideo1.5-8.3B | 957 | 51.6 | 27.6 | 1.54 |
| CogVideoX1.5-5B | 957 | 36.4 | 23.7 | 1.27 |

[Model summary](reference/summary.csv) · [27 runs](reference/runs.csv) · [8,601 pair-level judgments](reference/decisions.csv) · [Pair metadata](reference/pairs.csv) · [Exclusions](reference/exclusions.csv)

Use `model`, `run` and `pair_id` to identify a judgment. Join on `pair_id` to find both prompts in the [Hugging Face dataset](https://huggingface.co/datasets/Damian969/What-If-World).

## Reproduce Table 2 offline

```bash
python report.py
```

This uses the Python standard library and [archived Gemini decisions](reference/decisions.csv). The [reference directory](reference/) contains automated scores, pair and run metadata, input checksums, exclusions and Table 2 values. It contains no human ratings. No dataset download, videos or API credentials are needed. The first line should read

```text
Table 2 verified (81 cells). 8,601 scored comparisons, 12 exclusions, 3 flagged media retained.
```

Export pooled and per-run percentages to new CSV files. Use a fresh filename for each export.

```bash
python report.py --out table2.csv
python report.py --group primitive --out by_primitive.csv
```

Other groupings include `domain`, `intervention_type`, `category` and `same_frame`. See [how to interpret scores](#interpret-the-scores) for the averaging rules.

## Prepare the benchmark

If you ran the quick start, skip to [Match videos to prompts](#match-videos-to-prompts). Otherwise choose one of the routes below. Use a new output directory for each preparation.

**Download from the public Hub.** The quick start uses the current dataset. To reproduce the exact input revision verified for this release, run

```bash
python -m pip install -r requirements.txt
python prepare.py Damian969/What-If-World --revision 68b6364ab5e433efe959a99ed935a9205b4dca95 --out inputs
```

**Already downloaded the Hugging Face dataset?** If the local dataset is in `../what-if-world-data/`, run

```bash
python -m pip install "pyarrow>=15"
python prepare.py "../what-if-world-data" --out inputs
```

Pass the dataset root. The script reads these files directly, so you can keep the original download layout.

```text
what-if-world-data/
├── data/frames/test-*.parquet      # four shards containing the initial images
└── downloads/
    ├── pairs.jsonl                 # 319 ordered comparisons
    └── generation.jsonl            # 575 unique requests
```

The Hub route fetches only the two JSONL files and the four frame shards. Both routes verify the manifests and image hashes against [the release checksums](reference/inputs.json). Expect this summary

```text
319 pairs, 575 requests, 256 verified images in inputs
```

The [Hugging Face viewer](https://huggingface.co/datasets/Damian969/What-If-World) groups the same 319 pairs by intervention (`action`, `environment`) and by domain (`domains`). Use `pairs/test` for the complete set. Join by `pair_id` or `input_id` because the JSONL and viewer orders can differ. The full download also includes `downloads/taxonomy.csv` and `downloads/comparisons.zip`. The ZIP holds 72 labeled static previews for inspection. For generation, always use the initial frame specified in the job.

## Match videos to prompts

Run this Python snippet after preparation to print the exact prompts, image paths and output locations for the first driving contrast. It makes no model calls.

```python
import json
from pathlib import Path

inputs = Path("inputs")
run = Path("videos/my_model/run1")

def read_rows(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)

jobs = {j["input_id"]: j for j in read_rows(inputs / "jobs.jsonl")}
pairs = list(read_rows(inputs / "downloads/pairs.jsonl"))
pair = next(p for p in pairs if p["pair_id"] == "cat_1_accel::1")
for side in ("a", "b"):
    job = jobs[pair[f"input_{side}_id"]]
    print(side.upper(), inputs / job["image"], job["prompt"])
    print("Save to", run / job["output_path"])
```

Give your image-to-video model each printed image and its full prompt. Keep rubrics, reference answers and judge observations out of generation. Save the resulting MP4s at the printed paths.

```text
videos/my_model/run1/adaction/cat1/1/prompt1.mp4    # A, maintain speed
videos/my_model/run1/adaction/cat1/1/prompt2.mp4    # B, accelerate
```

Use one job per `input_id` per run. The 638 branch references reduce to **575 videos per run** because some pairs reuse a baseline. For example, `cat_1_accel::1` and `cat_1_brake::1` share the same first clip. Prompt text alone cannot identify the correct image. In 72 pairs the two branches use different frames.

For three runs, use separate `run1`, `run2` and `run3` folders and record your inference settings. Keep the relative paths and A/B order unchanged. The release contains no generation code, model weights or video files.

## Check coverage offline

Point `--videos` at a single run folder, the parent of `adaction/`, `adenv/`, `robotaction/` and `robotenv/`. Use `--data inputs` or pass the original local dataset root.

```bash
python judge.py --data inputs --videos videos/my_model/run1 --model my_model --run 1
```

With only the two example clips, expect one available pair. For a complete run, expect `319 planned, 319 with both files, 0 in output, 0 missing`. The check lists missing pairs and makes no API calls. It checks file presence and nonzero size. Inspect video quality separately. If all pairs are missing, check that `--videos` points to the run folder and that filenames match `output_path`.

## Score your videos with Gemini

**Optional paid step.** Adding `--execute` sends both MP4s, the prompts, the rubric and any applicable outcome target to Vertex AI. Confirm you can send these files to the service. No upload to Hugging Face or GitHub is required.

1. Install the client with `python -m pip install -r requirements-judge.txt` and configure [Google Application Default Credentials](https://cloud.google.com/docs/authentication/provide-credentials-adc). Keep credentials outside the repository.
2. Set `VERTEX_PROJECT` to your project ID. Use `export VERTEX_PROJECT="your-project-id"` in Bash or `$env:VERTEX_PROJECT = "your-project-id"` in PowerShell. The optional `VERTEX_LOCATION` defaults to `global`.
3. Check that your project has access to the requested judge. Start with one available comparison.

```bash
python judge.py --data inputs --videos videos/my_model/run1 --model my_model --run 1 --out scores/my_model/run1.jsonl --limit 1 --execute
python report.py --input scores/my_model/run1.jsonl
```

To score the remaining available pairs, reuse the same output file and omit `--limit 1`. You can rerun this command after an interruption. It verifies completed entries and skips them. If you change previously scored clips, prompts, rubrics or the judge, start a fresh output file.

```bash
python judge.py --data inputs --videos videos/my_model/run1 --model my_model --run 1 --out scores/my_model/run1.jsonl --execute
```

Repeat for runs 2 and 3, changing **all three** of `--videos`, `--run` and `--out` together. To combine three runs from the same judge and protocol, use

```bash
python report.py --input scores/my_model/run1.jsonl scores/my_model/run2.jsonl scores/my_model/run3.jsonl --out my_model.csv
```

Use `--input` for your own scores. Omitting it always recomputes the reference results. Include the reported pair coverage when a run is incomplete.

### Judge protocol

The archived judge is Gemini 3.1 Pro (`gemini-3.1-pro-preview`) at temperature zero. For each pair the runner selects one of the [18 category rubrics](judge_prompts/) and sends the A/B clips in order as inline MP4 bytes with the original message template. The historical runners used cloud storage URIs. Check the service's request size limits. The [129 manipulation outcomes](judge_prompts/outcomes.json) guide only the paired outcome check. Driving uses the category rubric. Hosted models can change or become unavailable. To use another judge, pass `--judge MODEL_ID` and report its name separately. The script never switches judges automatically.

## Interpret the scores

| Column | Calculation |
|---|---|
| `As`, `Ps`, `Es` | Average the A and B checks for adherence, physical process and environment, respectively. |
| `sAvg` | Average all six single-video checks. |
| `Ap`, `Pp`, `Ep`, `Op` | Four paired checks for adherence, physical process, environment and outcome. |
| `APEO` (pAvg) | Average the four paired checks. |
| `run_sd_pp` | Sample standard deviation of run-level APEO percentages, in percentage points. |

The pooled percentages give each valid pair-run equal weight. Missing pairs contribute no scores. Use [scene and frame groups](reference/pairs.csv) to identify comparisons that share inputs.

The [reference runs](reference/runs.csv) cover 8,601 of 8,613 planned comparisons. Grok excludes two initially filtered pairs in all three runs. Ten missing Kling videos affect six comparisons across runs 2 and 3. See [exclusions](reference/exclusions.csv). Two Seedance 1.5 clips are black and another has trailing bytes. We retain their [historical scores](reference/flagged.csv) for Table 2. New evaluations score every available pair. The reference files support Table 2 and descriptive breakdowns. Other experiments have separate dependencies.

## Attribution

Please cite *What-If World: A Contrastive Reasoning Benchmark for Video World Models in Embodied Scenarios* and record the data revision, model settings and judge version. Consult the dataset's [license](https://huggingface.co/datasets/Damian969/What-If-World/blob/main/LICENSE) and [media credits](https://huggingface.co/datasets/Damian969/What-If-World/blob/main/MEDIA_CREDITS.csv) for the images. See [repository license](LICENSE.md) and [third-party materials](MODEL_LICENSES.md).
