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

Reinforcement Learning Environment for Budgeted Molecular Lead Triage

Goal: maximize task score by selecting the best molecules within a fixed step budget.

OpenEnv • FastAPI • Docker • MIT License

Train and evaluate agents on sequential molecule selection under realistic discovery tradeoffs.

## Features • Architecture • Getting Started • Tasks • API Documentation

## Table of Contents

- Overview
- Motivation
- Key Features
- Architecture
- Project Structure
- Tasks
- Action Space
- Observation Space
- Reward Function
- Getting Started
- Usage
- Running the Baseline
- API Documentation
- Validation and Deployment
- License and Attributions

## Overview

Lead Triage is a fully OpenEnv-compatible reinforcement learning environment for molecular lead triage. The agent explores a deterministic library of 500 synthetic, chemistry-informed molecules and must optimize a multi-objective score under strict step budgets.

The environment is designed for policy benchmarking, not wet-lab prediction. Agents are evaluated on their ability to balance:

- target-specific binding optimization
- toxicity minimization
- solubility preservation
- efficient decision-making under budget constraints

## Motivation

Lead selection is a high-impact stage in discovery pipelines. In practice, teams must prioritize candidates with imperfect information and limited assay budget. This benchmark captures that constrained decision process in a reproducible RL setting.

Lead Triage enables researchers to:

- benchmark agent behavior on a chemistry-shaped sequential decision task
- train with dense step-level feedback and terminal grading
- compare exploration efficiency vs quality outcomes
- evaluate reproducible policies with deterministic scoring

## Key Features

### 1. Three Budgeted Tasks

- easy: kinase inhibitor triage, 15-step budget, threshold 0.73
- medium: protease inhibitor triage, 10-step budget, threshold 0.70
- hard: GPCR modulator triage, 7-step budget, threshold 0.65

### 2. Chemistry-Informed Synthetic Data

- deterministic generation of 500 molecules
- medicinal-chemistry-style descriptor priors
- explicit disclosure: no real wet-lab assay labels
- explicit disclosure: no real docking scores

### 3. Shaped Rewards + Terminal Grading

- progress-sensitive per-step reward
- exploration bonus for non-repeat actions
- penalties for no progress and repeats
- terminal reward based on deterministic grader score

### 4. Deterministic Evaluation

- bounded grading in [0, 1]
- reproducible task behavior and scoring logic
- stable benchmark comparisons across runs

### 5. Deployment-Ready Implementation

- OpenEnv HTTP contract compatibility
- typed models via Pydantic
- FastAPI service with health and grading endpoints
- Dockerized for Hugging Face Spaces deployment

## Architecture

Lead Triage follows a modular service architecture:

- Agent Client: baseline inference policy using OpenAI-compatible API
- FastAPI Server: OpenEnv-compatible endpoints and episode lifecycle
- Environment Core: step/reset/state transitions and reward shaping
- Grader: deterministic score aggregation with behavior penalties
- Molecule DB: synthetic library, descriptors, and neighbor graph

### Component Responsibilities

Environment (server/environment.py)

- handles episode reset/step/state transitions
- enforces step budgets and action validation
- computes shaped reward each step
- emits terminal reward from grader score

Grader (server/graders.py)

- computes deterministic final score
- combines quality and behavior factors
- penalizes invalid/repeated behavior patterns
- clamps final score to [0.0, 1.0]

Task Config (server/tasks.py)

- stores task definitions and thresholds
- configures objective target per difficulty
- provides benchmark routing metadata

Molecule Data (server/molecule_db.py)

- generates synthetic chemistry-informed candidates
- exposes descriptor and neighborhood access
- supports deterministic seeded starts

## Project Structure

lead-triage/

- inference.py: mandatory baseline inference script
- models.py: typed action, observation, and state schemas
- openenv.yaml: environment manifest
- requirements.txt: dependency list
- README.md: documentation
- server/
- app.py: FastAPI app and routes
- environment.py: environment transition and reward logic
- molecule_db.py: synthetic molecule library and neighbors
- tasks.py: task configs and thresholds
- Dockerfile: Space/container deployment image

## Tasks

| Task | Objective | Budget | Pass Threshold |
|---|---|---:|---:|
| easy | Kinase inhibitor triage | 15 | 0.73 |
| medium | Protease inhibitor triage | 10 | 0.70 |
| hard | GPCR modulator triage | 7 | 0.65 |

Episode ID routing supports:

- task::easy::<id>
- task::medium::<id>
- task::hard::<id>

## Action Space

Action model is defined in models.py.

Primary action payload:

- molecule_id: selected molecule identifier (mol_000 to mol_499)
- action_type: select

The baseline submits actions through POST /step with this payload envelope:

- action: object containing molecule_id and action_type
- request_id: current episode identifier

## Observation Space

Observation model is defined in models.py.

Key fields include:

- current_molecule_id
- binding_score
- toxicity_score
- solubility_score
- similar_molecules
- steps_remaining
- target_name
- best_score_so_far
- normalized_best
- molecular_descriptors
- message

Additional endpoint-level fields:

- reward
- done

## Reward Function

Reward logic is implemented in server/environment.py.

Per-step reward:

- progress = max(0, normalized_best_t - normalized_best_t-1)
- exploration_bonus = 0.02 for non-repeat actions
- no_progress_penalty = 0.03 if no improvement
- repeat_penalty = 0.10 for repeated molecule
- reward = clamp(progress - no_progress_penalty - repeat_penalty + exploration_bonus, 0, 1)

Terminal reward:

- reward = grader_score

Deterministic grader in server/graders.py:

- invalid_rate = invalid_actions / steps
- repeat_rate = repeated_actions / steps
- exploration_rate = unique_molecules / steps
- quality = 0.85 * normalized_best + 0.15 * exploration_rate
- behavior_factor = 1 - (0.35 * invalid_rate + 0.15 * repeat_rate)
- score = clamp(quality * clamp(behavior_factor, 0, 1), 0, 1)

## Getting Started

### Prerequisites

- Python 3.10+
- pip
- Docker (for containerized deployment)
- HF token for model-provider routing if running baseline with external LLM

### Installation

1. Clone repository

- git clone <your-repo-url>
- cd drug-discovery-env

2. Install dependencies

- pip install -r requirements.txt

3. Start environment server

- PYTHONPATH=$(pwd) uvicorn server.app:app --host 127.0.0.1 --port 7860 --workers 1

## Usage

Local reset smoke test:

- curl -X POST http://127.0.0.1:7860/reset -H "Content-Type: application/json" -d "{}"

Run baseline locally against local server:

- DRUG_ENV_URL=http://127.0.0.1:7860 API_BASE_URL=https://router.huggingface.co/v1 MODEL_NAME=Qwen/Qwen2.5-72B-Instruct HF_TOKEN=your_token python inference.py

## Running the Baseline

Required runtime variables in inference.py:

- API_BASE_URL
- MODEL_NAME
- HF_TOKEN

Defaults are provided only for:

- API_BASE_URL
- MODEL_NAME

HF_TOKEN has no default and must be provided externally.

### Baseline Scores (Local)

Collected on 2026-04-12 with:

- BASELINE_RUNS=3
- DRUG_ENV_URL=http://127.0.0.1:7860

| Task | Scores (3 runs) | Mean | Pass Rate | Threshold |
|---|---|---:|---:|---:|
| easy | 0.999, 0.634, 0.848 | 0.827 | 2/3 | 0.73 |
| medium | 0.999, 0.747, 0.850 | 0.865 | 3/3 | 0.70 |
| hard | 0.917, 0.590, 0.637 | 0.715 | 1/3 | 0.65 |

Overall mean score across 9 runs: 0.802

Baseline stdout contract:

- [START] task=<task> env=<benchmark> model=<model>
- [STEP] step=<n> action=<action> reward=<0.00> done=<true|false> error=<msg|null>
- [END] success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>

Formatting guarantees:

- lowercase booleans
- step reward formatted to 2 decimals
- final score formatted to 3 decimals
- summary logs only to stderr when PRINT_SUMMARY=1

## API Documentation

Core endpoints:

- POST /reset
- POST /step
- GET /state
- GET /health
- GET /grade/{episode_id}
- GET /openapi.json
- GET /metadata
- GET /schema
- POST /mcp

## Validation and Deployment

Local manifest validation:

- openenv validate . --json

Docker build:

- docker build -t drug-discovery:latest .

Hugging Face Space deploy flow:

1. Create Docker Space
2. Push repository
3. Add HF_TOKEN to Space secrets
4. Optional vars: API_BASE_URL, MODEL_NAME
5. Verify POST /reset returns HTTP 200

Deployment link:

- Space URL: https://huggingface.co/spaces/janhavidoijad/LeadTriage
- App URL: https://janhavidoijad-LeadTriage.hf.space

Live runtime validation:

- openenv validate --url https://your-space-url.hf.space

## Pre-Submission Checklist

- inference.py exists at repo root
- OpenAI client is used for LLM calls
- required environment variables are configured
- stdout follows START/STEP/END contract
- local openenv validate passes
- live URL openenv validate passes
- Docker deployment succeeds
- HF Space reset endpoint returns HTTP 200

## License and Attributions

Project license:

- MIT License (see LICENSE)

Primary third-party packages used:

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
