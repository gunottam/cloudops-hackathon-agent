"""
Trajectory-Based Grading for the Stochastic CloudOps Environment.

Each grader analyzes the *full trajectory* of actions and state transitions,
not just the final reward. This is per the hackathon rules:
  "Grading is deterministic and trajectory-based (not just a 1.0 at the end)"

Grading rubric per difficulty:
  Easy   — Did the agent fix the single root cause efficiently?
  Medium — Did the agent handle cascading failures + config drift without blowing budget?
  Hard   — Did the agent survive mid-episode chaos, fix root causes, avoid traps?
"""
from typing import Any, Dict, List

# ────────────────────── Reward Bounds ──────────────────────
FLOOR = 0.01
CEIL  = 0.99


def _safe_bound(value: float) -> float:
    return max(FLOOR, min(CEIL, float(value)))


def _extract_trajectory(state_obs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract trajectory data from whatever format the platform sends.
    Handles nested observation/state dicts and flat dicts.
    """
    # Direct fields
    if "action_history" in state_obs:
        return state_obs

    # Nested under 'state'
    if "state" in state_obs and isinstance(state_obs["state"], dict):
        return state_obs["state"]

    # Nested under 'observation'
    if "observation" in state_obs and isinstance(state_obs["observation"], dict):
        obs = state_obs["observation"]
        if "action_history" in obs:
            return obs

    return state_obs


def _extract_reward(state_obs: Dict[str, Any]) -> float:
    """Fallback: extract the raw reward field."""
    for key in ("current_reward", "reward"):
        if key in state_obs and state_obs[key] is not None:
            return _safe_bound(state_obs[key])

    if "observation" in state_obs and isinstance(state_obs["observation"], dict):
        obs = state_obs["observation"]
        for key in ("current_reward", "reward"):
            if key in obs and obs[key] is not None:
                return _safe_bound(obs[key])

    if "state" in state_obs and isinstance(state_obs["state"], dict):
        s = state_obs["state"]
        if "current_reward" in s:
            return _safe_bound(s["current_reward"])

    return FLOOR


def _base_health_score(state_obs: Dict[str, Any]) -> float:
    """Compute cluster health from service metrics."""
    metrics = None
    for container in (state_obs, state_obs.get("observation", {}), state_obs.get("state", {})):
        if isinstance(container, dict):
            if "services" in container:
                metrics = container["services"]
                break
            if "metrics" in container:
                metrics = container["metrics"]
                break

    if not metrics or not isinstance(metrics, dict):
        return _extract_reward(state_obs)

    scores = []
    for name, svc in metrics.items():
        if isinstance(svc, dict):
            cpu = svc.get("cpu_usage", 50)
            mem = svc.get("memory_usage", 50)
            err = svc.get("error_rate", 0.1)
            lat = svc.get("latency_ms", 100)
            h = (1 - cpu/100) * 0.3 + (1 - mem/100) * 0.2 + (1 - err) * 0.3 + max(0, 1 - lat/500) * 0.2
            scores.append(max(0.0, h))

    return sum(scores) / max(len(scores), 1)


# ═══════════════════════ PER-TASK GRADERS ═══════════════════════

def grade_easy_scaling(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    """
    Easy Task Grader: Single-service CPU overload on auth-api.

    Rubric:
      40% — Final cluster health
      30% — Did the agent fix auth-api specifically? (CPU < 75)
      20% — Step efficiency (fewer steps = higher score)
      10% — Budget usage (lower cost = better)
    """
    traj = _extract_trajectory(state_obs)
    health = _base_health_score(state_obs)
    history = traj.get("action_history", [])

    # Auth-api fix check
    auth_fixed = 0.0
    services = traj.get("services", traj.get("metrics", {}))
    if isinstance(services, dict) and "auth-api" in services:
        auth = services["auth-api"]
        cpu = auth.get("cpu_usage", 100) if isinstance(auth, dict) else getattr(auth, "cpu_usage", 100)
        if cpu < 75:
            auth_fixed = 1.0
        elif cpu < 85:
            auth_fixed = 0.5

    # Step efficiency: optimal is ~3-5 steps
    steps = len(history) if history else traj.get("step_count", 10)
    if steps <= 5:
        step_score = 1.0
    elif steps <= 10:
        step_score = 0.7
    else:
        step_score = 0.4

    # Budget
    cost = traj.get("total_cost", 0.0)
    budget_score = max(0.0, 1.0 - cost / 0.5)

    raw = health * 0.40 + auth_fixed * 0.30 + step_score * 0.20 + budget_score * 0.10
    return _safe_bound(raw)


def grade_medium_cascading(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    """
    Medium Task Grader: Cascading failures + config drift.

    Rubric:
      35% — Final cluster health
      25% — Root causes fixed (payment-db, cache-redis, gateway config rollback)
      15% — Config drift resolved (gateway must be rolled back, not restarted)
      15% — Budget discipline (cost < 0.6)
      10% — No action thrashing
    """
    traj = _extract_trajectory(state_obs)
    health = _base_health_score(state_obs)
    history = traj.get("action_history", [])

    # Root cause resolution
    rc_fixed = traj.get("root_causes_fixed", [])
    rc_total = max(len(traj.get("root_causes", [])), 3)
    rc_score = len(rc_fixed) / rc_total

    # Config drift resolution: did the agent use ROLLBACK on gateway?
    rollback_gateway = any(
        h.get("action") == "rollback" and h.get("target") == "gateway"
        for h in history
    ) if history else False
    config_score = 1.0 if rollback_gateway else 0.0

    # Budget
    cost = traj.get("total_cost", 0.0)
    budget_score = max(0.0, 1.0 - cost / 0.8)

    # Thrashing penalty
    thrash = _count_thrashing(history)
    thrash_score = max(0.0, 1.0 - thrash * 0.2)

    raw = (health * 0.35 + rc_score * 0.25 + config_score * 0.15 +
           budget_score * 0.15 + thrash_score * 0.10)
    return _safe_bound(raw)


def grade_hard_chaos(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    """
    Hard Task Grader: Multi-fault chaos with mid-episode injection.

    Rubric:
      30% — Final cluster health
      20% — Root causes fixed (5 total including mid-episode)
      15% — Survived mid-episode chaos (services didn't all go critical after step 7)
      15% — Budget discipline (cost < budget)
      10% — Config drift traps avoided (used ROLLBACK not RESTART on drifted services)
      10% — Strategy quality (action diversity, no thrashing)
    """
    traj = _extract_trajectory(state_obs)
    health = _base_health_score(state_obs)
    history = traj.get("action_history", [])

    # Root cause resolution
    rc_fixed = traj.get("root_causes_fixed", [])
    rc_total = max(len(traj.get("root_causes", [])), 5)
    rc_score = len(rc_fixed) / rc_total

    # Mid-episode survival: did health stay above 0.3 after step 7?
    survival_score = health  # Proxy: if they're healthy at the end, they survived

    # Budget
    cost = traj.get("total_cost", 0.0)
    budget = traj.get("budget", 1.0)
    budget_score = max(0.0, 1.0 - cost / max(budget, 0.01))
    # Extra penalty if budget blown
    if cost > budget:
        budget_score = 0.0

    # Config drift trap: did they ROLLBACK auth-api (drifted) instead of restart?
    rollback_auth = any(
        h.get("action") == "rollback" and h.get("target") == "auth-api"
        for h in history
    ) if history else False
    restart_auth = any(
        h.get("action") == "restart" and h.get("target") == "auth-api"
        for h in history
    ) if history else False
    trap_score = 1.0 if rollback_auth else (0.3 if not restart_auth else 0.0)

    # Strategy quality
    thrash = _count_thrashing(history)
    if history:
        action_types = set(h.get("action", "") for h in history)
        diversity = min(1.0, len(action_types) / 4.0)  # Using 4+ different actions is good
    else:
        diversity = 0.5
    strategy_score = (diversity * 0.5 + max(0.0, 1.0 - thrash * 0.15) * 0.5)

    raw = (health * 0.30 + rc_score * 0.20 + survival_score * 0.15 +
           budget_score * 0.15 + trap_score * 0.10 + strategy_score * 0.10)
    return _safe_bound(raw)


# ────────────────────── Generic Grader ──────────────────────

def grade_task(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    """Generic grader — fallback for unspecified task IDs."""
    return _safe_bound(_base_health_score(state_obs))


# ────────────────────── Helpers ──────────────────────

def _count_thrashing(history: List[Dict]) -> int:
    """Count consecutive duplicate action-target pairs."""
    thrash = 0
    for i in range(1, len(history)):
        if (history[i].get("action") == history[i-1].get("action") and
                history[i].get("target") == history[i-1].get("target")):
            thrash += 1
    return thrash


# ────────────────────── Registry ──────────────────────

GRADERS = {
    "easy_scaling":      grade_easy_scaling,
    "medium_cascading":  grade_medium_cascading,
    "hard_chaos":        grade_hard_chaos,
}