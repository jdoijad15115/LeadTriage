from openenv.core.env_server import Action, Observation, State
from pydantic import BaseModel
from pydantic import Field
from typing import Dict, List, Optional

class DrugAction(Action):
    molecule_id: str
    action_type: str = "select"
    # Current environment implementation only accepts "select".
    # metadata already inherited from Action base class

class DrugObservation(Observation):
    # done, reward, metadata already inherited from Observation base class
    current_molecule_id: str = ""
    binding_score: float = 0.0
    toxicity_score: float = 0.0
    solubility_score: float = 0.0
    similar_molecules: List[str] = Field(default_factory=list)
    steps_remaining: int = 0
    target_name: str = ""
    best_score_so_far: float = 0.0
    normalized_best: float = 0.0
    molecular_descriptors: Dict[str, float] = Field(default_factory=dict)
    message: str = ""


class DrugReward(BaseModel):
    value: float = 0.0
    step_value: float = 0.0
    terminal_value: float = 0.0
    penalty_value: float = 0.0
    normalized_best: float = 0.0
    passed: bool = False

class DrugState(State):
    # episode_id, step_count already inherited from State base class
    task_name: str = ""
    target_name: str = ""
    best_score_so_far: float = 0.0
    normalized_best: float = 0.0
    optimal_score: float = 0.0
    optimal_molecule: str = ""
    molecules_tried: List[str] = Field(default_factory=list)
    invalid_actions: int = 0
    repeated_actions: int = 0
    unique_molecules: int = 0
    grader_score: float = 0.0
    passed: bool = False
    max_steps: int = 10
