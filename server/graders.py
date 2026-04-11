from typing import Dict

from models import DrugState
from server.tasks import TASKS


_SCORE_EPS = 1e-3


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _clamp_open01(value: float) -> float:
    return max(_SCORE_EPS, min(1.0 - _SCORE_EPS, value))


def grade_episode(task_name: str, state: DrugState) -> Dict[str, float | bool]:
    """
    Deterministic task grader for easy/medium/hard.

    Score combines solution quality (normalized_best), behavior quality
    (repeat/invalid rates), and exploration breadth. Output is always in [0.0, 1.0].
    """
    task_cfg = TASKS.get(task_name, TASKS["easy"])
    steps = max(1, state.step_count)

    invalid_rate = state.invalid_actions / steps
    repeat_rate = state.repeated_actions / steps
    exploration_rate = _clamp01(state.unique_molecules / max(1, steps))

    quality = 0.85 * state.normalized_best + 0.15 * exploration_rate
    behavior_factor = 1.0 - (0.35 * invalid_rate + 0.15 * repeat_rate)

    score = _clamp_open01(_clamp01(quality * _clamp01(behavior_factor)))
    threshold = float(task_cfg["pass_threshold"])
    passed = score >= threshold

    return {
        "score": round(score, 4),
        "passed": passed,
        "threshold": threshold,
        "invalid_rate": round(invalid_rate, 4),
        "repeat_rate": round(repeat_rate, 4),
        "exploration_rate": round(exploration_rate, 4),
    }
