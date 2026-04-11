_SCORE_EPS = 1e-3


def _clamp_open01(value: float) -> float:
    return max(_SCORE_EPS, min(1.0 - _SCORE_EPS, value))


TASKS = {
    "easy": {
        "name": "kinase_inhibitor",
        "target_col": "binding_kinase",
        "max_steps": 15,
        "score_fn": lambda b, t, s: _clamp_open01(round(b * 0.7 + (1 - t) * 0.2 + s * 0.1, 4)),
        "pass_threshold": 0.73,
        "description": "Find a kinase inhibitor. Binding weighted 70%. 15 steps.",
    },
    "medium": {
        "name": "protease_inhibitor",
        "target_col": "binding_protease",
        "max_steps": 10,
        "score_fn": lambda b, t, s: _clamp_open01(round(b * 0.5 + (1 - t) * 0.2 + s * 0.3, 4)),
        "pass_threshold": 0.70,
        "description": "Find a protease inhibitor. Solubility matters equally. 10 steps.",
    },
    "hard": {
        "name": "gpcr_modulator",
        "target_col": "binding_gpcr",
        "max_steps": 7,
        "score_fn": lambda b, t, s: _clamp_open01(round(b * 0.4 + (1 - t) * 0.3 + s * 0.3, 4)),
        "pass_threshold": 0.65,
        "description": "GPCR modulation. Tight 7-step budget. All properties balanced equally.",
    },
}

DEFAULT_TASK = "easy"


def parse_task_from_episode_id(episode_id: str | None) -> str | None:
    """
    Parse task key from an episode ID.

    Supported formats:
    - task::<task_key>::<opaque_id>
    - <task_key>::<opaque_id>
    """
    if not episode_id:
        return None

    if episode_id.startswith("task::"):
        parts = episode_id.split("::", 2)
        if len(parts) >= 2 and parts[1] in TASKS:
            return parts[1]

    if "::" in episode_id:
        candidate = episode_id.split("::", 1)[0]
        if candidate in TASKS:
            return candidate

    return None
