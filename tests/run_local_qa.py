import requests
import json
import time

BASE_URL = "http://127.0.0.1:7860"

def run_tests():
    print("Starting QA Sanity Checks against OpenEnv server...")
    
    # Test A: POST /reset with hard_chaos
    print("\n--- TEST A: Reset Environment with hard_chaos ---")
    reset_payload = {"task_id": "hard_chaos"}
    try:
        reset_resp = requests.post(f"{BASE_URL}/reset", json=reset_payload, timeout=5)
        reset_resp.raise_for_status()
        data = reset_resp.json()
        
        print("Reset Response 200 OK ✅")
        
        # Check if auth-api CPU is > 90
        observation = data.get("observation", {})
        metrics = observation.get("metrics", {})
        auth_api = metrics.get("auth-api", {})
        cpu = auth_api.get("cpu_usage", 0.0)
        
        if cpu > 90.0:
            print(f"auth-api CPU is {cpu} (> 90) ✅")
        else:
            print(f"auth-api CPU is {cpu} (FAILED, expected > 90) ❌")
            
    except Exception as e:
        print(f"Test A Failed: {e}")
        return

    # Test B: POST /step with no_op action
    print("\n--- TEST B & C: Step Environment with no_op ---")
    step_payload = {
        "action": {
            "action_type": "no_op",
            "target_service": "gateway"
        }
    }
    try:
        step_resp = requests.post(f"{BASE_URL}/step", json=step_payload, timeout=5)
        step_resp.raise_for_status()
        step_data = step_resp.json()
        
        print("Step Response 200 OK ✅")
        
        # Test C: Check reward
        # OpenEnv /step typically returns observation, reward, done, etc.
        reward = step_data.get("reward")
        # Just in case observation contains it
        if reward is None:
             reward = step_data.get("state", {}).get("current_reward")
             
        if reward is None:
            # Let's try observation.reward if observation is dict
            obs = step_data.get("observation", {})
            if isinstance(obs, dict):
                reward = obs.get("current_reward")
                
        print(f"Parsed Reward type: {type(reward)}, Value: {reward}")
        
        if isinstance(reward, float) and 0.0 < reward < 1.0:
             print(f"Reward satisfies constraint 0.0 < {reward} < 1.0 ✅")
        else:
             print(f"Reward Constraint Failed ❌")

    except Exception as e:
        print(f"Test B or C Failed: {e}")

if __name__ == "__main__":
    run_tests()
