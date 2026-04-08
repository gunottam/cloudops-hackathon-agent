import os
import re
import json
import time
from typing import List
from openai import OpenAI
from client import EnvClient
from models import CloudOpsAction, ActionType

API_BASE_URL = os.getenv("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4-turbo")
HF_TOKEN = os.getenv("HF_TOKEN")
API_KEY = os.getenv("OPENAI_API_KEY", HF_TOKEN or "dummy-key")

def parse_llm_action(text: str) -> CloudOpsAction:
    action_type = ActionType.NO_OP
    target_id = None
    
    text_upper = text.upper()
    if "RESTART_SERVICE" in text_upper:
        action_type = ActionType.RESTART_SERVICE
    elif "SCALE_UP" in text_upper:
        action_type = ActionType.SCALE_UP
    elif "SCALE_DOWN" in text_upper:
        action_type = ActionType.SCALE_DOWN
        
    match = re.search(r"target[\s:=]+([a-zA-Z0-9_-]+)", text, re.IGNORECASE)
    if match:
        target_id = match.group(1)
        
    return CloudOpsAction(action_type=action_type, target_id=target_id)

def main():
    task_level = os.getenv("TASK_LEVEL", "easy")
    env_name = "self-healing-cloudops"
    
    # [START] tag strictly formatted
    print(f"[START] task={task_level} env={env_name} model={MODEL_NAME}", flush=True)
    
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env_client = EnvClient("http://127.0.0.1:7860").sync()
    time.sleep(2)
    
    try:
        result = env_client.reset(task_level=task_level)
        obs = result.observation
        done = result.done
    except Exception as e:
        print(f"Failed to reset environment: {e}")
        return
        
    system_prompt = (
        "You are an automated DevOps SRE. You will receive cluster telemetry and must issue remediation actions.\n"
        "Available actions: RESTART_SERVICE, SCALE_UP, SCALE_DOWN, NO_OP.\n"
        "Output format must include 'action=<ACTION_NAME>' and 'target=<SERVICE_NAME>'.\n"
        "Valid services: web-frontend, payment-api, auth-service, db-cache."
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    
    step_count = 0
    rewards: List[float] = []
    score_total = 0.0
    success = False
    
    while not done and step_count < 15:
        step_count += 1
        
        user_message = (
            f"Health: {obs.cluster_health_score}\n"
            f"Alerts: {len(obs.active_alerts)} -> {', '.join(obs.active_alerts)}\n"
            f"Metrics: {json.dumps(obs.metrics)}\n"
            "What action do you take?"
        )
        messages.append({"role": "user", "content": user_message})
        
        error_msg = "null"
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.0
            )
            llm_text = response.choices[0].message.content
            messages.append({"role": "assistant", "content": llm_text})
            
            action = parse_llm_action(llm_text)
            action_str = f"{action.action_type.value}:{action.target_id}"
            
        except Exception as e:
            # Replaces spaces/newlines with underscores so the space-delimited logger doesn't break
            error_msg = str(e).replace('\n', '_').replace(' ', '_') 
            action = CloudOpsAction(action_type=ActionType.NO_OP)
            action_str = "ERROR"
            
        if error_msg == "null":
            try:
                result = env_client.step(action)
                obs = result.observation
                done = result.done
                reward = result.reward or 0.0
                rewards.append(reward)
                score_total += reward
            except Exception as e:
                error_msg = str(e).replace('\n', '_').replace(' ', '_')
                done = True
                reward = 0.0
                rewards.append(0.0)
        else:
            reward = 0.0
            done = True
            
        print(f"[STEP] step={step_count} action={action_str} reward={reward:.2f} done={str(done).lower()} error={error_msg}", flush=True)
        
        if score_total >= 1.0 or obs.cluster_health_score >= 100.0:
            success = True
            done = True
            
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={step_count} score={max(0.0, min(1.0, score_total)):.3f} rewards={rewards_str}", flush=True)

if __name__ == "__main__":
    main()