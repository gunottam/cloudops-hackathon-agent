from typing import Any, Dict

def grade_task(state_obs: Dict[str, Any], *args, **kwargs) -> float:
    """
    Standard OpenEnv SDK evaluator signature.
    Reads the final state/observation and returns the bounded current_reward.
    """
    # Extract current_reward from the state or observation payload
    # OpenEnv may pass the unwrapped state dict or a nested object
    reward = 0.01
    
    if isinstance(state_obs, dict):
        if "current_reward" in state_obs:
            reward = state_obs["current_reward"]
        elif "state" in state_obs and isinstance(state_obs["state"], dict) and "current_reward" in state_obs["state"]:
            reward = state_obs["state"]["current_reward"]

    # Ensure it's safe bounded within the limits required
    return max(0.01, min(0.99, float(reward)))
