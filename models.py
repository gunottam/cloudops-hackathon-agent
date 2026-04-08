from enum import Enum
from typing import List, Dict, Optional
from pydantic import BaseModel, Field

# Assuming these base types come from an 'openenv' module, mocking them for this implementation.
class Action(BaseModel):
    pass

class Observation(BaseModel):
    done: bool = False
    reward: float = 0.0

class State(BaseModel):
    episode_id: str
    step_count: int = 0

class ActionType(str, Enum):
    RESTART_SERVICE = "RESTART_SERVICE"
    SCALE_UP = "SCALE_UP"
    SCALE_DOWN = "SCALE_DOWN"
    NO_OP = "NO_OP"

class CloudOpsAction(Action):
    action_type: ActionType
    target_id: Optional[str] = None

class CloudOpsObservation(Observation):
    cluster_health_score: float = 0.0
    active_alerts: List[str] = Field(default_factory=list)
    metrics: Dict[str, Dict[str, float]] = Field(default_factory=dict) # e.g. {"service-a": {"cpu": 80.0, "mem": 60.0}}

class CloudOpsState(State):
    max_steps: int = 15
    resolved_alerts: int = 0
    total_alerts: int = 0
