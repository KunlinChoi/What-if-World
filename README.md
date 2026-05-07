# Code Submission

This repository contains the code for (1) generating counterfactual video pairs
using five video-generation models and (2) evaluating the generated videos with
an LLM-based rubric (Gemini 2.0 Flash).

---

## Directory Layout

```
Codesubmission/
├── genvideo/
│   ├── videogen_grok.py          # Grok image-to-video
│   ├── videogen_seedance.py      # Seedance 1.5 Pro
│   ├── videogen_seedance2.py     # Seedance 2.0
│   ├── videogen_veo.py           # Veo 3 Lite
│   └── videogen_kling.py         # Kling 3.0
├── evaluation/
│   ├── evaluate_cat1.py          # Category 1 evaluator
│   ├── evaluate_cat1_accel.py    # Category 1 (acceleration sub-type)
│   ├── evaluate_cat1_brake.py    # Category 1 (braking sub-type)
│   ├── evaluate_cat2_simple.py   # Category 2 (simple)
│   ├── evaluate_cat2_simple_accel.py
│   ├── evaluate_cat2_simple_brake.py
│   ├── evaluate_cat2_hard.py     # Category 2 (hard)
│   ├── evaluate_cat3.py          # Category 3
│   ├── evaluate_cat4.py          # Category 4
│   ├── evaluate_cat5.py          # Category 5
│   ├── evaluate_cat6_weather.py  # Category 6 (weather)
│   ├── evaluate_cat7_road.py     # Category 7 (road)
│   ├── evaluate_cat8_obstacles.py# Category 8 (obstacles)
│   ├── evaluate_cat9.py          # Category 9
│   ├── evaluate_cat10.py         # Category 10
│   ├── evaluate_cat11.py         # Category 11
│   ├── evaluate_cat12.py         # Category 12
│   ├── evaluate_cat13.py         # Category 13
│   ├── evaluate_cat14.py         # Category 14
│   └── evaluate_cat15.py         # Category 15
└── README.md
```

---

## Prerequisites

- **Python** 3.10+
- **pip packages** (video generation):
  ```
  pip install requests Pillow
  ```
- **pip packages** (evaluation):
  ```
  pip install google-genai
  ```

---

## Part 1 — Video Generation (`genvideo/`)

### Overview

Each script reads prompt CSVs, uploads reference images to a temporary file
host, submits image-to-video jobs to the respective model API, polls for
completion, and downloads the resulting `.mp4` files.

All scripts are **resume-safe**: they skip any output `.mp4` that already exists.

### Input Format

Prompt CSVs are expected under `genvideo/modelinputs/prompts/` with columns:

```
id, prompt1, prompt2, img_prompt1, img_prompt2
```

Each row produces two videos: `prompt1.mp4` and `prompt2.mp4`.

### Models

| Script | Model | Resolution | Duration |
|--------|-------|------------|----------|
| `videogen_grok.py` | `grok-imagine/image-to-video` | 480p | 6 s |
| `videogen_seedance.py` | `bytedance/seedance-1.5-pro` | 480p | 4 s |
| `videogen_seedance2.py` | `bytedance/seedance-2` | 480p | 4 s |
| `videogen_veo.py` | `veo3_lite` | 720p | — |
| `videogen_kling.py` | `kling-3.0/video` | std | 4 s |

### Configuration

Before running, set the `API_KEY` variable at the top of each script to a
valid bearer token.

### Usage

```bash
python genvideo/videogen_grok.py
python genvideo/videogen_seedance.py
python genvideo/videogen_seedance2.py
python genvideo/videogen_veo.py
python genvideo/videogen_kling.py
```

Output is saved to `genvideo/modeloutputs/<model>results/<subdir>/<id>/prompt{1,2}.mp4`.

The sub-directory structure mirrors the input CSVs:

| CSV stem | Output subdirectory |
|----------|---------------------|
| `weather` | `adenv/Weather/` |
| `road` | `adenv/Road/` |
| `obstacle` | `adenv/Obstacles/` |
| `cat1`–`cat4` | `robotaction/cat{N}/` |
| `env1`–`env3` | `robotenv/env{N}/` |

Kling additionally supports `ad_cat1`–`ad_cat5` CSVs (under `adaction/`)
with a variable number of prompts per row.

---

## Part 2 — Evaluation (`evaluation/`)

### Overview

Each evaluation script sends video pairs to Gemini 2.0 Flash with a
category-specific rubric prompt. The model returns structured JSON scores
covering:

- **Adherence** — does each video match its generation prompt?
- **Outcome** — is the causal difference between the pair physically plausible?
- **Environment** — is environmental consistency maintained?

### Configuration

Set the Gemini API key via environment variable:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

Or edit `GEMINI_API_KEY` at the top of each script.

### Expected Directory Structure

Each evaluation script expects:

- **Reference CSVs** in `evaluation/ReferenceDocs/` (e.g., `cat1.csv`,
  `cat2.csv`, ..., `cat15.csv`) containing `id, prompt1, prompt2` columns.
- **Generated videos** in a sibling directory `grokresult/<catN>/<id>/`
  with filenames `<catN>_<id>_prompt1.mp4` and `<catN>_<id>_prompt2.mp4`.

```
Codesubmission/
├── evaluation/
│   ├── ReferenceDocs/
│   │   ├── cat1.csv
│   │   └── ...
│   └── results/           # auto-created; output CSVs go here
└── grokresult/
    ├── cat1/
    │   ├── 1/
    │   │   ├── cat1_1_prompt1.mp4
    │   │   └── cat1_1_prompt2.mp4
    │   └── ...
    └── ...
```

### Usage

```bash
export GEMINI_API_KEY="your-key"
python evaluation/evaluate_cat1.py
python evaluation/evaluate_cat2_simple.py
# ... etc.
```

Results are written to `evaluation/results/<catN>_eval_results.csv`.

Scripts are resume-safe: rows already present in the output CSV are skipped.

---

## Notes

- All file paths in the scripts are relative (constructed via
  `os.path.dirname(os.path.abspath(__file__))`). No hardcoded absolute paths.
- API keys have been redacted. Replace `<REDACTED>` / `YOUR_API_KEY_HERE`
  with valid credentials before running.
