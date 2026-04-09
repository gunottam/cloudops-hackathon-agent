from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from enum import Enum

class ActionType(str, Enum):
    SCALE_UP = "scale_up"
    RESTART = "restart"
    THROTTLE = "throttle"
    OPTIMIZE_CODE = "optimize_code"
    NO_OP = "no_op"

class CloudOpsAction(BaseModel):
    action_type: ActionType
    target_service: str
    parameters: Optional[Dict] = Field(default_factory=dict)

class ServiceMetrics(BaseModel):
    cpu_usage: float
    memory_usage: float
    error_rate: float
    replica_count: int = 1
    latency_ms: float = 0.0

class CloudOpsObservation(BaseModel):
    metrics: Dict[str, ServiceMetrics]
    active_alerts: List[str]
    total_cost: float = 0.0
    stability_score: float = 0.0
    step_count: int = 0
    current_reward: float = 0.0
    reward: Optional[float] = 0.0
    done: bool = False

class CloudOpsState(BaseModel):
    services: Dict[str, ServiceMetrics]
    step_count: int = 0
    total_cost_penalty: float = 0.0
    budget: float = 100.0
    cumulative_penalty: float = 0.0