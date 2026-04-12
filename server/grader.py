from typing import Any, Dict

def _extract_reward(state_obs: Dict[str, Any]) -> float:
    """
    Standard OpenEnv SDK evaluator signature.
    Reads the final state/observation and returns the bounded current_reward.
    """
    reward = 0.01
    
    if isinstance(state_obs, dict):
        if "current_reward" in state_obs:
            reward = state_obs["current_reward"]
        elif "reward" in state_obs:
            reward = state_obs["reward"]
        elif "state" in state_obs and isinstance(state_obs["state"], dict) and "current_reward" in state_obs["state"]:
            reward = state_obs["state"]["current_reward"]
        elif "observation" in state_obs and isinstance(state_obs["observation"], dict):
            obs = state_obs["observation"]
            if "current_reward" in obs:
                reward = obs["current_reward"]
            elif "reward" in obs:
                reward = obs["reward"]

    # Ensure it's safe bounded within the limits required
    return max(0.01, min(0.99, float(reward)))

# 1. Grader for Easy Task
def grade_easy_scaling(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    return _extract_reward(state_obs)

# 2. Grader for Medium Task
def grade_medium_cascading(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    return _extract_reward(state_obs)

# 3. Grader for Hard Task
def grade_hard_chaos(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    return _extract_reward(state_obs)

# Generic grader entry point (backwards compatibility)
def grade_task(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    return _extract_reward(state_obs)

# Export the mapping so the OpenEnv validator detects exactly 3 graded tasks!
GRADERS = {
    "easy_scaling": grade_easy_scaling,
    "medium_cascading": grade_medium_cascading,
    "hard_chaos": grade_hard_chaos
}