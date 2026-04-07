from typing import List, Optional, Dict, Any
from pydantic import Field
from openenv.core.env_server import Action, Observation, State

class DrugAction(Action):
    molecule_id: str
    action_type: str = "select"

class DrugObservation(Observation):
    current_molecule_id: str = ""
    binding_score: float = 0.0
    toxicity_score: float = 0.0
    solubility_score: float = 0.0
    similar_molecules: List[str] = Field(default_factory=list)
    steps_remaining: int = 0
    target_name: str = ""
    best_score_so_far: float = 0.0
    normalized_best: float = 0.0       # agent's best / optimal — KEY METRIC
    message: str = ""

class DrugState(State):
    task_name: str = ""
    target_name: str = ""
    best_score_so_far: float = 0.0
    normalized_best: float = 0.0       # best / optimal_score
    optimal_score: float = 0.0         # precomputed ceiling for this task
    optimal_molecule: str = ""         # which mol_XXX is the best possible
    molecules_tried: List[str] = Field(default_factory=list)
    max_steps: int = 10
