---
title: Drug Discovery OpenEnv Environment
emoji: 🧪
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
tags:
  - openenv
  - reinforcement-learning
  - drug-discovery
---

# Lead Triage OpenEnv

Lead Triage is a chemistry-informed OpenEnv benchmark for budgeted molecular lead triage. An agent selects molecules from a deterministic 500-molecule library under strict step budgets across three tasks (easy, medium, hard).

## 1. What This Benchmark Measures

This environment evaluates sequential decision quality under multi-objective constraints:

- maximize target-specific binding
- minimize toxicity
- preserve solubility
- avoid wasteful actions under a fixed assay budget

It is designed as a policy benchmark, not a wet-lab predictor.

## 2. Data Provenance and Disclosure

This repository uses synthetic, chemistry-informed data.

- no real wet-lab assay labels
- no real docking scores
- deterministic generation with medicinal-chemistry-style priors
- intended for reproducible policy evaluation only

Descriptor fields include:

- molecular weight (MW)
- LogP
- H-bond donors (HBD)
- H-bond acceptors (HBA)
- synthetic accessibility (SA)

## 3. OpenEnv API and Models

Implemented endpoints:

- POST /reset
- POST /step
- GET /state
- GET /health
- GET /grade/{episode_id}

Typed models:

- action model: [models.py](models.py)
- observation model: [models.py](models.py)
- state model: [models.py](models.py)

Environment metadata:

- [openenv.yaml](openenv.yaml)

## 4. Tasks and Thresholds

Task definitions are in [server/tasks.py](server/tasks.py).

| Task | Budget | Objective | Pass Threshold |
|---|---:|---|---:|
| easy | 15 | Kinase inhibitor triage | 0.73 |
| medium | 10 | Protease inhibitor triage | 0.70 |
| hard | 7 | GPCR modulator triage | 0.65 |

Episode IDs support task routing:

- task::easy::<id>
- task::medium::<id>
- task::hard::<id>

## 5. Reward and Grader Logic

Environment reward implementation is in [server/environment.py](server/environment.py).

Per-step reward:

- progress = max(0, normalized_best_t - normalized_best_t-1)
- exploration_bonus = 0.02 for non-repeat actions
- no_progress_penalty = 0.03 if no improvement
- repeat_penalty = 0.10 for repeated molecule
- reward = clamp(progress - no_progress_penalty - repeat_penalty + exploration_bonus, 0, 1)

Terminal reward:

- reward = grader_score

Grader implementation is in [server/graders.py](server/graders.py).

- invalid_rate = invalid_actions / steps
- repeat_rate = repeated_actions / steps
- exploration_rate = unique_molecules / steps
- quality = 0.85 * normalized_best + 0.15 * exploration_rate
- behavior_factor = 1 - (0.35 * invalid_rate + 0.15 * repeat_rate)
- score = clamp(quality * clamp(behavior_factor, 0, 1), 0, 1)

All returned scores are bounded to [0.0, 1.0].

## 6. Inference Script Compliance

Required script path:

- [inference.py](inference.py)

Required env vars:

- API_BASE_URL
- MODEL_NAME
- HF_TOKEN

Defaults are provided only for:

- API_BASE_URL
- MODEL_NAME

HF_TOKEN has no default and must be provided externally.

OpenAI client usage:

- Inference uses OpenAI client for model calls.
- Action selection uses model output first, then a deterministic graph-aware fallback to keep runs robust.

## 7. Required Stdout Contract

The inference script emits strict structured lines to stdout:

- [START] task=<task> env=<benchmark> model=<model>
- [STEP] step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
- [END] success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>

Formatting details:

- booleans are lowercase true or false
- step rewards formatted to 2 decimals
- final score formatted to 3 decimals
- [SUMMARY] logging is disabled by default and only emitted to stderr when PRINT_SUMMARY=1

## 8. Local Run Instructions

Install dependencies:

```bash
pip install -r requirements.txt
```

Start environment:

```bash
PYTHONPATH=$(pwd) uvicorn server.app:app --host 127.0.0.1 --port 7860 --workers 1
```

Run inference:

```bash
DRUG_ENV_URL=http://127.0.0.1:7860 \
API_BASE_URL=https://router.huggingface.co/v1 \
MODEL_NAME=Qwen/Qwen2.5-72B-Instruct \
HF_TOKEN=your_token_here \
python inference.py
```

## 9. Validation and Deployment

Local OpenEnv validation:

```bash
openenv validate . --json
```

Docker build:

```bash
docker build -t drug-discovery:latest .
```

HF Space deploy flow:

1. Create Docker Space.
2. Push this repository.
3. Set HF_TOKEN in Space secrets.
4. Optional vars: API_BASE_URL, MODEL_NAME.
5. Verify POST /reset returns HTTP 200.

Runtime validation against live URL:

```bash
openenv validate --url https://your-space-url.hf.space
```

## 10. Pre-Submission Checklist

- inference.py exists at repo root
- OpenAI client is used for LLM calls
- required env vars are configured in runtime
- stdout logs follow START/STEP/END contract
- local openenv validate passes
- Docker build passes
- HF Space /reset ping returns 200
- baseline run completes and yields per-task scores in [0,1]

## 11. License and Attributions

Project license:

- MIT License (see [LICENSE](LICENSE))

Primary third-party packages used by this repository:

- openenv-core
- fastapi
- uvicorn
- numpy
- pandas
- scikit-learn
- openai
- requests

Attribution note:

- This benchmark uses synthetic, chemistry-informed generated data and does not redistribute any proprietary assay dataset.
- Third-party package licenses remain with their respective authors and projects.
