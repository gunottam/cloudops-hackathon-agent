import os
import requests
import yaml
import sys

API_URL = "http://127.0.0.1:7860"

def print_step(msg):
    print(f"\n⏳ {msg}...")

def print_pass(msg):
    print(f"✅ PASS: {msg}")

def print_fail(msg):
    print(f"❌ FAIL: {msg}")
    sys.exit(1)

def run_ultimate_validation():
    print("========================================")
    print("🚀 STARTING LOCAL META GRADER SIMULATION")
    print("========================================")

    # 1. Check openenv.yaml
    print_step("Parsing openenv.yaml manifest")
    if not os.path.exists("openenv.yaml"):
        print_fail("openenv.yaml not found!")
    
    with open("openenv.yaml", "r") as f:
        manifest = yaml.safe_load(f)
    
    tasks = manifest.get("tasks", [])
    if len(tasks) < 3:
        print_fail(f"Found {len(tasks)} tasks. Meta requires at least 3.")
    
    task_ids = []
    for t in tasks:
        if "grader" not in t:
            print_fail(f"Task '{t.get('id')}' is missing the 'grader' property!")
        task_ids.append(t["id"])
    print_pass(f"Manifest valid. Found 3+ tasks with graders: {task_ids}")

    # 2. Check grader.py
    print_step("Verifying server/grader.py exists")
    if not os.path.exists("server/grader.py"):
        print_fail("server/grader.py is missing!")
    print_pass("Grader script found.")

    # 3. Test API and Reward Bounds
    print_step("Testing Live API and Reward Bounds")
    try:
        # Loop through the exact tasks the manifest promised
        for t_id in task_ids:
            # Test /reset
            resp = requests.post(f"{API_URL}/reset", json={"task_id": t_id}, timeout=5)
            if resp.status_code != 200:
                print_fail(f"/reset failed for task '{t_id}' with status {resp.status_code}")
            
            # Test /step
            step_payload = {
                "action": {
                    "action_type": "no_op",
                    "target_service": "gateway"
                }
            }
            resp = requests.post(f"{API_URL}/step", json=step_payload, timeout=5)
            if resp.status_code != 200:
                print_fail(f"/step failed with status {resp.status_code}")
            
            data = resp.json()
            reward = data.get("reward")
            
            if reward is None:
                print_fail("API did not return a 'reward' field in the JSON.")
            
            if not isinstance(reward, float):
                print_fail(f"Reward must be a float, got {type(reward)}")
            
            if reward <= 0.0 or reward >= 1.0:
                print_fail(f"Phase 2 Violation! Reward {reward} is not strictly between 0 and 1.")
            
            print_pass(f"Task '{t_id}' simulated successfully. Reward: {reward}")

    except requests.exceptions.ConnectionError:
        print_fail("Could not connect to the API. Is your server running on port 7860?")

    print("\n========================================")
    print("🏆 ALL CHECKS PASSED. YOU ARE READY TO SUBMIT.")
    print("========================================\n")

if __name__ == "__main__":
    run_ultimate_validation()
