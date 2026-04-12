"""
Type-safe Pydantic models for the Stochastic CloudOps Environment.

Defines the Action, Observation, and State types per the OpenEnv specification.
All models use strict validation to catch invalid agent inputs early.
"""
from pydantic import BaseModel, Field
from typing import List, Dict, Optional
from enum import Enum


# ─────────────────────────── Action Space ───────────────────────────

class ActionType(str, Enum):
    """Available SRE remediation actions.

    Each action carries distinct trade-offs in cost, latency, and side-effects,
    forcing the agent to reason about root-cause vs. symptoms.
    """
    SCALE_UP    = "scale_up"       # +replicas — delayed 2 steps, expensive, effective
    SCALE_DOWN  = "scale_down"     # -replicas — saves cost, risks overload
    RESTART     = "restart"        # Immediate effect, causes brief error spike
    THROTTLE    = "throttle"       # Rate-limit traffic — reduces CPU, spikes latency
    OPTIMIZE    = "optimize"       # Code-level fix — small steady improvement, cheap
    ROLLBACK    = "rollback"       # Revert config — fixes config-drift failures
    NO_OP       = "no_op"          # Observe only — sometimes the wisest choice


class CloudOpsAction(BaseModel):
    """An SRE remediation action targeting a specific service."""
    action_type: ActionType
    target_service: str
    parameters: Optional[Dict] = Field(default_factory=dict)


# ──────────────────────────── Metrics ────────────────────────────

class ServiceMetrics(BaseModel):
    """Observable telemetry for a single microservice."""
    cpu_usage: float = 0.0        # 0-100 %
    memory_usage: float = 0.0     # 0-100 %
    error_rate: float = 0.0       # 0.0-1.0
    latency_ms: float = 0.0       # milliseconds
    replica_count: int = 1        # current replica count
    request_queue: int = 0        # pending requests in queue


# ──────────────────────────── Observation ────────────────────────────

class CloudOpsObservation(BaseModel):
    """What the agent can see — noisy, partial, and sometimes misleading."""
    metrics: Dict[str, ServiceMetrics]
    active_alerts: List[str]
    step_count: int = 0
    current_reward: float = 0.0
    reward: Optional[float] = 0.0
    done: bool = False
    # Budget visibility — agent must consider cost
    budget_remaining: float = 1.0
    # Textual incident context for the LLM agent
    incident_summary: str = ""


# ──────────────────────────── State ────────────────────────────

class CloudOpsState(BaseModel):
    """Full ground-truth state (hidden from agent, used by grader)."""
    services: Dict[str, ServiceMetrics]
    step_count: int = 0
    total_cost: float = 0.0
    budget: float = 1.0
    # Trajectory tracking for grading
    action_history: List[Dict] = Field(default_factory=list)
    # Incident tracking
    root_causes: List[str] = Field(default_factory=list)
    root_causes_fixed: List[str] = Field(default_factory=list)
    services_healthy_steps: Dict[str, int] = Field(default_factory=dict)
    # Config drift tracking (for rollback action)
    config_drifted: Dict[str, bool] = Field(default_factory=dict)