# Code Submission

This repository contains the code for (1) generating counterfactual video pairs
using five video-generation models and (2) evaluating the generated videos with
an LLM-based rubric (Gemini 3.1 Pro) via Vertex AI.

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
│   ├── evaluate_cat1.py          # Category 1 evaluation rubric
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
│   ├── evaluate_cat15.py         # Category 15
│   ├── run_eval_ad.py            # Batch runner: AD categories (cat1–cat8)
│   └── run_eval_robotic.py       # Batch runner: robotic categories (cat9–cat15)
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
  pip install google-genai google-cloud-storage
  ```
- **Google Cloud** setup (for evaluation batch runners):
  - A GCP project with Vertex AI API enabled
  - A GCS bucket for staging video uploads
  - Application Default Credentials configured (`gcloud auth application-default login`)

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

Evaluation uses the **A-P-O-E** framework (Adherence, Process, Outcome,
Environment) to score each generated video pair via Gemini 3.1 Pro on
Vertex AI. Videos are uploaded to GCS, then sent to the model alongside
category-specific system prompts extracted from the `evaluate_cat*.py` scripts.

### Evaluation Scripts

The `evaluate_cat*.py` files each contain a `SYSTEM_PROMPT` with the
category-specific rubric. They can be run individually (using the Gemini
API directly) or in batch via the two runner scripts.

### Batch Runners

| Script | Categories | Description |
|--------|-----------|-------------|
| `run_eval_ad.py` | cat1–cat8 | Autonomous driving scenarios |
| `run_eval_robotic.py` | cat9–cat15 | Robotic hand scenarios |

Both runners iterate over all configured video-generation models, upload
videos to GCS, call Vertex AI, and write per-model CSV results.

### Configuration

Set the following environment variables:

```bash
export VERTEX_PROJECT="your-gcp-project-id"
export VERTEX_LOCATION="global"
export GCS_BUCKET="your-gcs-bucket-name"
```

Or edit the defaults at the top of `run_eval_ad.py` / `run_eval_robotic.py`.

For the individual `evaluate_cat*.py` scripts, set:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
```

### Expected Directory Structure

The batch runners expect:

- **Prompt CSVs** in a sibling `modelinputs/prompts/` directory
- **Evaluation rubric scripts** in `evaluation/evalutaionscripts/`
- **Generated videos** in sibling model output directories:

```
parent/
├── modelinputs/prompts/        # prompt CSVs (cat1.csv, ad_cat1.csv, etc.)
├── evalutaionscripts/          # evaluate_cat*.py with SYSTEM_PROMPT
├── grokresults/                # video outputs per model
├── seedance2results/
├── klingresults/
├── veoresults/
├── ...
└── evaluation/
    ├── run_eval_ad.py
    ├── run_eval_robotic.py
    └── evaluation_results_new/ # auto-created; output CSVs per model
```

Video files are located at:
`<model>results/<subdir>/<scene_id>/prompt{1,2}.mp4`

### Usage

```bash
# Run all models for AD categories
python evaluation/run_eval_ad.py

# Run specific models only
python evaluation/run_eval_ad.py grok kling

# Run all models for robotic categories
python evaluation/run_eval_robotic.py
```

Results are written to `evaluation/evaluation_results_new/<model>/cat_N.csv`.

All scripts are resume-safe: scenes already evaluated (without error) are
skipped.

---

## Notes

- All file paths in the scripts are relative (constructed via
  `pathlib.Path(__file__).parent` or `os.path.dirname(os.path.abspath(__file__))`).
  No hardcoded absolute paths.
- API keys and GCP project IDs have been redacted. Replace `<REDACTED>` /
  `YOUR_API_KEY_HERE` with valid credentials before running.
