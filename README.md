# What-If World: **A Contrastive Reasoning Benchmark for Video World Models in Embodied Scenarios**

**Accepted at ICLR 2027** · [arXiv:2605.27589](https://arxiv.org/abs/2605.27589) · [Dataset on Hugging Face](https://huggingface.co/datasets/Damian969/What-If-World) · [Leaderboard](#leaderboard)

A video model can generate realistic footage of a car braking yet show nearly identical deceleration under gentle and hard braking. Evaluating each video in isolation can miss this failure.

**What-If World** benchmarks *contrastive reasoning* in autonomous driving and robotic manipulation. We use 319 prompt pairs grounded in real frames from nuScenes and DROID. Each pair changes one physical variable in the agent’s action or environment. We evaluate the two generated videos together to test whether the outcome changes in the direction physics predicts.

## Leaderboard

We rank models by **paired APEO**, the average of four checks for adherence, physics, environment and outcome. Gemini 3.1 Pro evaluated each model over three runs. Scores pool all valid comparisons. Run SD measures how much the paired score varies across runs, in percentage points.

| Rank | Model | Paired APEO (%) ↑ | Single (%) ↑ | Run SD (pp) | Scored comparisons |
|---:|---|---:|---:|---:|---:|
| 1 | Grok Imagine | **52.9** | 69.6 | 1.92 | 951 |
| 2 | Veo 3.1 | **51.4** | 69.2 | 0.48 | 957 |
| 3 | Seedance 2.0 | **44.2** | 70.1 | 2.04 | 957 |
| 4 | Kling 3.0 | **40.4** | 64.1 | 1.54 | 951 |
| 5 | Cosmos-Predict2-2B | **34.2** | 52.8 | 1.39 | 957 |
| 6 | Seedance 1.5 | **30.0** | 49.4 | 2.33 | 957 |
| 7 | Wan2.2-5B | **28.9** | 47.6 | 2.34 | 957 |
| 8 | HunyuanVideo1.5-8.3B | **27.6** | 51.6 | 1.54 | 957 |
| 9 | CogVideoX1.5-5B | **23.7** | 36.4 | 1.27 | 957 |

[Leaderboard CSV](reference/summary.csv) · [27 runs](reference/runs.csv) · [8,601 pair-level judgments](reference/decisions.csv) · [Pair metadata](reference/pairs.csv) · [Exclusions](reference/exclusions.csv) · [Metric definitions](#interpret-the-scores)

Use `model`, `run` and `pair_id` to identify a judgment. Join on `pair_id` to find the corresponding prompts in the [dataset](https://huggingface.co/datasets/Damian969/What-If-World/viewer/pairs/test).

## Quick start

Run the following commands from the repository root with Python 3.12.

### View the leaderboard offline

```bash
python report.py
```

This command calculates the leaderboard from the archived Gemini judgments and checks all 81 metric values. It uses only the Python standard library. No video files, dataset download or API key are required.

```text
Leaderboard verified (81 metric values). 8,601 scored comparisons, 12 exclusions, 3 flagged clips retained.
```

To export pooled and per-run scores, choose new CSV filenames.

```bash
python report.py --out leaderboard.csv
python report.py --group primitive --out by_primitive.csv
```

Other groupings include `domain`, `intervention_type`, `category` and `same_frame`.

### Evaluate your own model

Download the prompts and initial frames from the [public Hugging Face dataset](https://huggingface.co/datasets/Damian969/What-If-World). No sign-in is required. If you already downloaded the dataset, use the [local preparation instructions](#prepare-the-benchmark).

```bash
python -m pip install -r requirements.txt
python prepare.py Damian969/What-If-World --out inputs
```

Use your model to [generate clips for the prepared inputs](#match-videos-to-prompts). Then [check coverage offline](#check-coverage-offline) and optionally [score the videos with Gemini](#score-your-videos-with-gemini). Only live scoring requires Google credentials and can incur charges.

## Prepare the benchmark

If you already prepared `inputs/`, skip to [Match videos to prompts](#match-videos-to-prompts). Otherwise choose one of the routes below. Use a new output directory for each preparation.

**Download from the public Hub.** The quick start uses the current dataset. To use the input revision verified for this leaderboard, run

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

The [reference runs](reference/runs.csv) cover 8,601 of 8,613 planned comparisons. Grok excludes two initially filtered pairs in all three runs. Ten missing Kling videos affect six comparisons across runs 2 and 3. See [exclusions](reference/exclusions.csv). Two Seedance 1.5 clips are black and another has trailing bytes. The leaderboard retains the [archived scores for those clips](reference/flagged.csv). New evaluations score every available pair.

## Attribution

Please cite *What-If World: A Contrastive Reasoning Benchmark for Video World Models in Embodied Scenarios* and record the data revision, model settings and judge version. Consult the dataset's [license](https://huggingface.co/datasets/Damian969/What-If-World/blob/main/LICENSE) and [media credits](https://huggingface.co/datasets/Damian969/What-If-World/blob/main/MEDIA_CREDITS.csv) for the images. See [repository license](LICENSE.md) and [third-party materials](MODEL_LICENSES.md).
