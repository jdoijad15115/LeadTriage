import uuid
import os
from typing import Optional, Dict, Any
from openenv.core.env_server import Environment
from models import DrugAction, DrugObservation, DrugState
from server.molecule_db import (
    get_scores, get_neighbors, get_optimal,
    random_mol, mol_exists, get_db, get_descriptors
)
from server.tasks import TASKS, DEFAULT_TASK, parse_task_from_episode_id
from server.graders import grade_episode


_EPISODE_STORE: Dict[str, Dict[str, Any]] = {}
_LAST_EPISODE_ID: str | None = None


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def get_episode_grade(episode_id: str) -> Dict[str, Any] | None:
    payload = _EPISODE_STORE.get(episode_id)
    if not payload:
        return None

    st: DrugState = payload["state"]
    return {
        "episode_id": episode_id,
        "task_name": payload["task_name"],
        "step_count": st.step_count,
        "normalized_best": st.normalized_best,
        "grader_score": st.grader_score,
        "passed": st.passed,
        "invalid_actions": st.invalid_actions,
        "repeated_actions": st.repeated_actions,
    }


def get_latest_state() -> DrugState:
    if _LAST_EPISODE_ID and _LAST_EPISODE_ID in _EPISODE_STORE:
        return _EPISODE_STORE[_LAST_EPISODE_ID]["state"]
    return DrugState()


class DrugDiscoveryEnvironment(Environment):

    def __init__(self):
        super().__init__()  # required — sets rubric, transform on base class
        get_db()            # warm DB at startup, not per-request
        self._task = TASKS[DEFAULT_TASK]
        self._task_name = DEFAULT_TASK
        self._state = DrugState()
        self._current_mol = "mol_000"
        self._best = 0.0
        self._tried = []
        self._optimal_score = 1.0
        self._invalid_actions = 0
        self._repeated_actions = 0

    def _save_episode(self) -> None:
        global _LAST_EPISODE_ID
        if not self._state.episode_id:
            return

        _EPISODE_STORE[self._state.episode_id] = {
            "task": self._task,
            "task_name": self._task_name,
            "state": self._state.model_copy(deep=True),
            "current_mol": self._current_mol,
            "best": self._best,
            "tried": list(self._tried),
            "optimal_score": self._optimal_score,
            "invalid_actions": self._invalid_actions,
            "repeated_actions": self._repeated_actions,
        }
        _LAST_EPISODE_ID = self._state.episode_id

    def _load_episode(self, episode_id: str) -> bool:
        payload = _EPISODE_STORE.get(episode_id)
        if not payload:
            return False

        self._task = payload["task"]
        self._task_name = payload["task_name"]
        self._state = payload["state"].model_copy(deep=True)
        self._current_mol = payload["current_mol"]
        self._best = payload["best"]
        self._tried = list(payload["tried"])
        self._optimal_score = payload["optimal_score"]
        self._invalid_actions = payload.get("invalid_actions", 0)
        self._repeated_actions = payload.get("repeated_actions", 0)
        return True

    def reset(self, seed=None, episode_id=None, **kwargs) -> DrugObservation:
        """
        Task selected via DRUG_TASK env var: "easy", "medium", or "hard"
        Set DRUG_TASK before starting the server for each task run.
        """
        task_key = parse_task_from_episode_id(episode_id) or os.getenv("DRUG_TASK", DEFAULT_TASK)
        if task_key not in TASKS:
            task_key = DEFAULT_TASK

        self._task = TASKS[task_key]
        self._task_name = task_key
        self._best = 0.0
        self._tried = []
        self._invalid_actions = 0
        self._repeated_actions = 0
        sampled_seed = int(seed) if seed is not None else None
        self._current_mol = random_mol(seed=sampled_seed, namespace=task_key)

        if not episode_id:
            episode_id = f"task::{task_key}::{uuid.uuid4().hex[:12]}"

        opt = get_optimal(task_key)
        self._optimal_score = opt["score"]

        self._state = DrugState(
            episode_id=episode_id or str(uuid.uuid4()),
            step_count=0,
            task_name=task_key,
            target_name=self._task["name"],
            max_steps=self._task["max_steps"],
            optimal_score=self._optimal_score,
            optimal_molecule=opt["molecule_id"],
            invalid_actions=0,
            repeated_actions=0,
            unique_molecules=0,
            grader_score=0.0,
            passed=False,
        )

        self._save_episode()

        obs = self._make_obs(
            mol_id=self._current_mol,
            reward=None,
            done=False,
            message=(
                f"New episode. Target: {self._task['name']}. "
                f"Budget: {self._task['max_steps']} steps. "
                f"Valid IDs: mol_000 to mol_499. "
                f"Explore neighbors or any mol_XXX."
            ),
        )
        obs.metadata = {
            "episode_id": episode_id,
            "task": task_key,
        }
        return obs

    def step(self, action: DrugAction, timeout_s=None, **kwargs) -> DrugObservation:
        episode_id = kwargs.get("request_id") or self._state.episode_id or _LAST_EPISODE_ID
        if not episode_id or not self._load_episode(episode_id):
            recovery = self.reset(episode_id=episode_id)
            recovery.reward = 0.0
            recovery.message = "Unknown episode. Auto-reset performed; resend action with valid request_id."
            return recovery

        self._state.step_count += 1
        mol_id = action.molecule_id.strip()
        action_type = (action.action_type or "select").strip().lower()

        steps_rem = self._task["max_steps"] - self._state.step_count
        done = steps_rem <= 0

        prev_normalized = self._state.normalized_best

        # Invalid action type — costs a step, zero reward, stays on current mol
        if action_type != "select":
            self._invalid_actions += 1
            self._state.invalid_actions = self._invalid_actions

            reward = 0.0
            if done:
                grade = grade_episode(self._task_name, self._state)
                self._state.grader_score = float(grade["score"])
                self._state.passed = bool(grade["passed"])
                reward = self._state.grader_score

            self._save_episode()
            obs = self._make_obs(
                mol_id=self._current_mol,
                reward=reward,
                done=done,
                message=(
                    f"Unsupported action_type '{action.action_type}'. "
                    "Only 'select' is accepted."
                ),
            )
            obs.metadata = {
                "episode_id": self._state.episode_id,
                "task": self._task_name,
            }
            return obs

        # Invalid molecule — costs a step, zero reward, stays on current mol
        if not mol_exists(mol_id):
            self._invalid_actions += 1
            self._state.invalid_actions = self._invalid_actions

            reward = 0.0
            if done:
                grade = grade_episode(self._task_name, self._state)
                self._state.grader_score = float(grade["score"])
                self._state.passed = bool(grade["passed"])
                reward = self._state.grader_score

            self._save_episode()
            obs = self._make_obs(
                mol_id=self._current_mol,
                reward=reward,
                done=done,
                message=(
                    f"'{mol_id}' not found. Valid: mol_000 to mol_499. "
                    f"Try a neighbor: {get_neighbors(self._current_mol)}"
                ),
            )
            obs.metadata = {
                "episode_id": self._state.episode_id,
                "task": self._task_name,
            }
            return obs

        scores = get_scores(mol_id, self._task["target_col"])
        composite = self._task["score_fn"](
            scores["binding"], scores["toxicity"], scores["solubility"]
        )

        is_repeat = mol_id in self._tried
        if is_repeat:
            self._repeated_actions += 1

        improvement = max(0.0, composite - self._best)
        self._best = max(self._best, composite)
        self._current_mol = mol_id
        self._tried.append(mol_id)

        normalized = round(self._best / self._optimal_score, 4) if self._optimal_score > 0 else 0.0
        progress = max(0.0, normalized - prev_normalized)

        exploration_bonus = 0.02 if not is_repeat else 0.0
        no_progress_penalty = 0.03 if improvement <= 0 else 0.0
        repeat_penalty = 0.10 if is_repeat else 0.0

        reward = _clamp01(progress - no_progress_penalty - repeat_penalty + exploration_bonus)

        self._state.best_score_so_far = self._best
        self._state.normalized_best = normalized
        self._state.molecules_tried = self._tried[-10:]
        self._state.invalid_actions = self._invalid_actions
        self._state.repeated_actions = self._repeated_actions
        self._state.unique_molecules = len(set(self._tried))

        if done:
            grade = grade_episode(self._task_name, self._state)
            self._state.grader_score = float(grade["score"])
            self._state.passed = bool(grade["passed"])
            reward = self._state.grader_score

        reward = round(_clamp01(reward), 4)

        self._save_episode()

        msg = (
            f"Binding={scores['binding']:.3f} "
            f"Toxicity={scores['toxicity']:.3f} "
            f"Solubility={scores['solubility']:.3f} "
            f"Composite={composite:.3f} "
            f"BestSoFar={self._best:.3f} "
            f"NormalizedBest={normalized:.3f} "
            f"Progress={progress:.3f} "
            f"Repeat={is_repeat}"
        )
        obs = self._make_obs(mol_id=mol_id, reward=reward, done=done, message=msg)
        obs.metadata = {
            "episode_id": self._state.episode_id,
            "task": self._task_name,
            "grader_score": self._state.grader_score,
            "passed": self._state.passed,
        }
        return obs

    def state(self) -> DrugState:
        # Keep state endpoint useful for HTTP mode by returning the latest active episode.
        if _LAST_EPISODE_ID and _LAST_EPISODE_ID in _EPISODE_STORE:
            self._load_episode(_LAST_EPISODE_ID)
        return self._state

    def _make_obs(self, mol_id, reward, done, message) -> DrugObservation:
        scores = get_scores(mol_id, self._task["target_col"])
        steps_rem = max(0, self._task["max_steps"] - self._state.step_count)
        normalized = round(self._best / self._optimal_score, 4) if self._optimal_score > 0 else 0.0
        return DrugObservation(
            done=done,
            reward=reward,
            current_molecule_id=mol_id,
            binding_score=scores["binding"],
            toxicity_score=scores["toxicity"],
            solubility_score=scores["solubility"],
            similar_molecules=get_neighbors(mol_id),
            steps_remaining=steps_rem,
            target_name=self._task["name"],
            best_score_so_far=self._best,
            normalized_best=normalized,
            molecular_descriptors=get_descriptors(mol_id),
            message=message,
        )
