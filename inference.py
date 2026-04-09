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
    """Robust parser for SRE reasoning and action extraction."""
    action_type = ActionType.NO_OP
    target_service = "gateway" # Default target
    
    text_upper = text.upper()
    # Updated to match the new ActionType Enum
    if "RESTART" in text_upper:
        action_type = ActionType.RESTART
    elif "SCALE_UP" in text_upper:
        action_type = ActionType.SCALE_UP
    elif "THROTTLE" in text_upper:
        action_type = ActionType.THROTTLE
    elif "OPTIMIZE" in text_upper:
        action_type = ActionType.OPTIMIZE_CODE
        
    # Regex to find auth-api, payment-db, or gateway in the text
    match = re.search(r"(auth-api|payment-db|gateway)", text, re.IGNORECASE)
    if match:
        target_service = match.group(1).lower()
        
    return CloudOpsAction(action_type=action_type, target_service=target_service)

def main():
    task_level = os.getenv("TASK_LEVEL", "easy")
    env_name = "stochastic-cloudops-v2"
    
    print(f"[START] task={task_level} env={env_name} model={MODEL_NAME}", flush=True)
    
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env_client = EnvClient("http://127.0.0.1:7860").sync()
    
    try:
        result = env_client.reset(task_level=task_level)
        obs = result.observation
        done = result.done
    except Exception as e:
        print(f"Failed to reset environment: {e}")
        return
        
    system_prompt = (
        "You are an Advanced SRE Agent. You are managing a cluster with 3 services: auth-api, payment-db, gateway.\n"
        "Your goal is to maintain system health while minimizing cost and operational noise.\n\n"
        "CRITICAL SYSTEM DYNAMICS:\n"
        "1. Metrics are noisy and may have missing signals. Cross-reference CPU, Memory, and Error rates.\n"
        "2. SCALE_UP is effective but has a 1-step deployment delay and high cost.\n"
        "3. RESTART is immediate but causes a temporary spike in error rates.\n"
        "4. Dependencies: auth-api CPU spikes cause gateway errors. payment-db load affects latency.\n\n"
        "ACTIONS: RESTART, SCALE_UP, THROTTLE, OPTIMIZE_CODE, NO_OP.\n"
        "FORMAT: Your response must conclude with 'action=<ACTION> target=<SERVICE>'."
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    step_count = 0
    score_total = 0.0
    success = False
    rewards = []
    
    while not done and step_count < 15:
        step_count += 1
        
        # Format metrics clearly for the LLM
        metrics_summary = "\n".join([
            f"- {name}: CPU={m.cpu_usage:.1f}%, Mem={m.memory_usage:.1f}%, Err={m.error_rate:.2f}, Lat={m.latency_ms}ms"
            for name, m in obs.metrics.items()
        ])
        
        user_message = (
            f"--- STEP {step_count} ---\n"
            f"Active Alerts: {', '.join(obs.active_alerts) if obs.active_alerts else 'None'}\n"
            f"Telemetry:\n{metrics_summary}\n"
            "Analyze metrics and dependencies. What remediation do you apply?"
        )
        
        messages.append({"role": "user", "content": user_message})
        
        error_msg = "null"
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.2 # Slight temperature for better reasoning
            )
            llm_text = response.choices[0].message.content
            messages.append({"role": "assistant", "content": llm_text})
            
            action = parse_llm_action(llm_text)
            action_str = f"{action.action_type.value}:{action.target_service}"
            
        except Exception as e:
            error_msg = str(e).replace('\n', '_').replace(' ', '_') 
            action = CloudOpsAction(action_type=ActionType.NO_OP, target_service="gateway")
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
                done, reward = True, 0.0
        else:
            reward, done = 0.0, True
            
        print(f"[STEP] step={step_count} action={action_str} reward={reward:.2f} done={str(done).lower()} error={error_msg}", flush=True)
        
        # A 0.85 total score is a very strong pass in this stochastic environment
        if score_total >= 0.85 and not obs.active_alerts:
            success = True
            
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    # Final score normalization to ensure (0, 1) range
    final_score = max(0.01, min(0.99, score_total / step_count if step_count > 0 else 0))
    print(f"[END] success={str(success).lower()} steps={step_count} score={final_score:.3f} rewards={rewards_str}", flush=True)

if __name__ == "__main__":
    main()