from models import DrugAction, DrugState
from server.environment import DrugDiscoveryEnvironment
from server.graders import grade_episode


def test_grade_episode_score_is_bounded() -> None:
    state = DrugState(
        step_count=10,
        normalized_best=0.62,
        unique_molecules=6,
        invalid_actions=1,
        repeated_actions=2,
    )
    grade = grade_episode("easy", state)
    assert 0.0 <= float(grade["score"]) <= 1.0


def test_step_reward_is_bounded() -> None:
    env = DrugDiscoveryEnvironment()
    episode_id = "task::easy::pytest-bounds"
    env.reset(episode_id=episode_id, seed=123)
    obs = env.step(DrugAction(molecule_id="mol_000", action_type="select"), request_id=episode_id)
    assert obs.reward is not None
    assert 0.0 <= float(obs.reward) <= 1.0


def test_non_select_action_is_counted_invalid() -> None:
    env = DrugDiscoveryEnvironment()
    episode_id = "task::easy::pytest-action-type"
    env.reset(episode_id=episode_id, seed=456)
    obs = env.step(DrugAction(molecule_id="mol_000", action_type="explore"), request_id=episode_id)
    assert "Unsupported action_type" in obs.message
    assert env.state().invalid_actions == 1
