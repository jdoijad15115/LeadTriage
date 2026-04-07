"""
inference.py — Drug Discovery OpenEnv Baseline Agent

Runs easy, medium, hard tasks sequentially.
Emits [START], [STEP], [END] per exact contest spec.

Environment variables required:
    API_BASE_URL   LLM endpoint
    MODEL_NAME     Model identifier
    HF_TOKEN       API key
    DRUG_ENV_URL   Running environment URL (default: http://localhost:7860)
"""
import os
import textwrap
from typing import List, Optional
import requests
from openai import OpenAI

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME   = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
API_KEY      = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
ENV_URL      = os.getenv("DRUG_ENV_URL", "http://localhost:7860")

TASKS        = ["easy", "medium", "hard"]
BENCHMARK    = "drug_discovery"
TEMPERATURE  = 0.3
MAX_TOKENS   = 20   # mol IDs are short: "mol_042"

# Pass thresholds mirror tasks.py — must match exactly
PASS_THRESHOLDS = {"easy": 0.70, "medium": 0.60, "hard": 0.50}

SYSTEM_PROMPT = textwrap.dedent("""
    You are an AI drug discovery agent.
    You search a library of 500 molecules (mol_000 to mol_499).
    Each step you receive scores for the current molecule and 5 similar neighbors.
    Your goal: find the molecule with the highest composite score before steps run out.

    Strategy:
    - If current binding is low, explore a neighbor
    - If current binding is high, try its neighbors to find something better
    - Prefer molecules with high binding AND low toxicity AND high solubility
    - You have a limited step budget — do not waste steps on random molecules

    Reply with ONLY the molecule ID. Example: mol_042
    No explanation. No punctuation. Just the ID.
""").strip()


# --- Logging (exact contest format) ---

def log_start(task: str, env: str, model: str):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]):
    err = error if error else "null"
    done_str = str(done).lower()
    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done_str} error={err}", flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    r_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={r_str}", flush=True)


# --- Agent ---

def get_agent_action(client: OpenAI, obs_text: str, history: List[str]) -> str:
    hist = "\n".join(history[-4:]) if history else "None"
    user_msg = (
        f"Current state:\n{obs_text}\n\n"
        f"Recent history:\n{hist}\n\n"
        f"Pick your next molecule ID:"
    )
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        mol_id = (resp.choices[0].message.content or "mol_000").strip().split()[0]
        # Sanitize output
        if not mol_id.startswith("mol_"):
            mol_id = "mol_000"
        # Clamp index to valid range
        try:
            idx = int(mol_id.split("_")[1])
            if idx < 0 or idx > 499:
                mol_id = "mol_000"
        except Exception:
            mol_id = "mol_000"
        return mol_id
    except Exception as e:
        print(f"[DEBUG] LLM error: {e}", flush=True)
        return "mol_000"


# --- Task Runner ---

def run_task(client: OpenAI, task_name: str):
    log_start(task=task_name, env=BENCHMARK, model=MODEL_NAME)

    # Reset — task is set via DRUG_TASK env var on the server
    # We pass task hint in body; server ignores unknown fields gracefully
    try:
        reset_resp = requests.post(
            f"{ENV_URL}/reset",
            json={},
            timeout=30
        )
        reset_resp.raise_for_status()
        obs = reset_resp.json()
    except Exception as e:
        print(f"[DEBUG] Reset failed: {e}", flush=True)
        log_end(success=False, steps=0, score=0.0, rewards=[])
        return

    rewards: List[float] = []
    history: List[str] = []
    steps_taken = 0
    score = 0.0
    success = False

    try:
        done = obs.get("done", False)
        max_steps = 20  # safety ceiling — env enforces its own budget

        for step in range(1, max_steps + 1):
            if done:
                break

            obs_data = obs.get("observation", obs)
            obs_text = (
                f"Molecule: {obs_data.get('current_molecule_id', '?')} | "
                f"Binding: {obs_data.get('binding_score', 0):.3f} | "
                f"Toxicity: {obs_data.get('toxicity_score', 0):.3f} | "
                f"Solubility: {obs_data.get('solubility_score', 0):.3f} | "
                f"Best: {obs_data.get('best_score_so_far', 0):.3f} | "
                f"Normalized: {obs_data.get('normalized_best', 0):.3f} | "
                f"Steps left: {obs_data.get('steps_remaining', 0)} | "
                f"Neighbors: {', '.join(obs_data.get('similar_molecules', []))}"
            )

            mol_id = get_agent_action(client, obs_text, history)

            try:
                step_resp = requests.post(
                    f"{ENV_URL}/step",
                    json={"molecule_id": mol_id, "action_type": "select"},
                    timeout=30
                )
                step_resp.raise_for_status()
                obs = step_resp.json()
            except Exception as e:
                print(f"[DEBUG] Step failed: {e}", flush=True)
                log_step(step=step, action=mol_id, reward=0.0, done=True, error=str(e))
                break

            obs_data = obs.get("observation", obs)
            reward = float(obs.get("reward") or 0.0)
            done = obs.get("done", False)
            msg = obs_data.get("message", "")
            error = msg if "not found" in msg else None

            rewards.append(reward)
            steps_taken = step
            history.append(f"Step {step}: chose {mol_id} -> reward {reward:+.3f}")

            log_step(step=step, action=mol_id, reward=reward, done=done, error=error)

            if done:
                break

        # Score = normalized_best (agent's best / theoretical optimal)
        # This is meaningful, reproducible, and always in [0, 1]
        final_obs = obs.get("observation", obs)
        score = float(final_obs.get("normalized_best", 0.0))
        score = min(max(score, 0.0), 1.0)
        success = score >= PASS_THRESHOLDS.get(task_name, 0.5)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# --- Main ---

def main():
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    for task in TASKS:
        # Each task needs DRUG_TASK set on the server side
        # For local testing, restart server with DRUG_TASK=<task> between runs
        run_task(client, task)


if __name__ == "__main__":
    main()
