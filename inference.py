"""
LLM-powered SRE Agent for the Stochastic CloudOps Environment.

Uses structured reasoning to:
  1. Analyze service telemetry and active alerts
  2. Identify root causes vs. symptoms using dependency knowledge
  3. Choose cost-efficient remediation actions
  4. Avoid trap states (config drift requires ROLLBACK, not RESTART)

Mandatory environment variables:
  API_BASE_URL   The API endpoint for the LLM
  MODEL_NAME     The model identifier to use for inference
  HF_TOKEN       Your Hugging Face / API key

Outputs follow the mandatory Meta logging format:
  [START] task=<task_name> env=<benchmark> model=<model_name>
  [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>
"""
import os
import json
import re
from openai import OpenAI
from client import EnvClient
from models import CloudOpsAction, ActionType

# ─── Mandatory environment variables ───
API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
MODEL_NAME   = os.getenv("MODEL_NAME") or "Qwen/Qwen2.5-72B-Instruct"
HF_TOKEN     = os.getenv("HF_TOKEN", "")

# Use HF_TOKEN as the API key (as per hackathon instructions)
# Fall back to OPENAI_API_KEY for local development
API_KEY = HF_TOKEN or os.getenv("OPENAI_API_KEY", "dummy-key")

# Environment URL
ENV_URL = os.getenv("ENV_URL", "http://127.0.0.1:7860")

VALID_ACTIONS  = [a.value for a in ActionType]
VALID_SERVICES = ["gateway", "auth-api", "payment-db", "cache-redis", "worker-queue"]

SYSTEM_PROMPT = """You are an expert Site Reliability Engineer (SRE) Agent managing a production Kubernetes cluster with 5 microservices.

## CLUSTER ARCHITECTURE (Dependency Graph)
  gateway → auth-api → cache-redis
  gateway → payment-db
  worker-queue → payment-db, cache-redis

When an upstream service is sick, its dependents cascade-fail. Fix root causes first.

## AVAILABLE ACTIONS
| Action      | Effect                                  | Cost  | Delay  |
|-------------|-----------------------------------------|-------|--------|
| scale_up    | Reduces CPU load significantly          | HIGH  | 2 steps|
| scale_down  | Frees budget but increases load risk    | LOW   | instant|
| restart     | Resets memory/queue, brief error spike  | MED   | instant|
| throttle    | Reduces CPU load, increases latency     | LOW   | instant|
| optimize    | Small steady improvement, no side-effects| LOW  | instant|
| rollback    | ONLY fix for config-drift failures      | MED   | instant|
| no_op       | Observe — sometimes the wisest choice   | FREE  | instant|

## CRITICAL RULES
1. If a service has config drift, ONLY rollback fixes it. restart/scale_up will NOT help.
2. Fix upstream services (auth-api, payment-db) BEFORE downstream (gateway).
3. Watch your budget — overspending terminates the episode.
4. Don't thrash: repeating the same action on the same target is penalized.
5. SCALE_UP is delayed 2 steps — plan ahead.

## YOUR RESPONSE FORMAT
Respond with a JSON object only:
{"reasoning": "brief analysis", "action": "<action_type>", "target": "<service_name>"}
"""


def parse_llm_response(text: str) -> CloudOpsAction:
    """Parse LLM response — tries JSON first, falls back to keyword extraction."""
    # Try JSON parsing
    try:
        json_match = re.search(r'\{[^}]+\}', text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
            action_str = data.get("action", "no_op").lower().strip()
            target_str = data.get("target", "gateway").lower().strip()

            if action_str in VALID_ACTIONS and target_str in VALID_SERVICES:
                return CloudOpsAction(
                    action_type=ActionType(action_str),
                    target_service=target_str,
                )
    except (json.JSONDecodeError, ValueError):
        pass

    # Fallback: keyword extraction
    text_lower = text.lower()
    action_type = ActionType.NO_OP
    target_service = "gateway"

    for at in [ActionType.ROLLBACK, ActionType.SCALE_UP, ActionType.SCALE_DOWN,
               ActionType.RESTART, ActionType.THROTTLE, ActionType.OPTIMIZE]:
        if at.value in text_lower:
            action_type = at
            break

    for svc in VALID_SERVICES:
        if svc in text_lower:
            target_service = svc
            break

    return CloudOpsAction(action_type=action_type, target_service=target_service)


def format_metrics(obs) -> str:
    """Format observation metrics into a clear table for the LLM."""
    lines = []
    for name, m in obs.metrics.items():
        lat_str = f"{m.latency_ms:.0f}ms" if m.latency_ms > 0 else "N/A (missing)"
        lines.append(
            f"  {name:15s}  CPU={m.cpu_usage:5.1f}%  MEM={m.memory_usage:5.1f}%  "
            f"ERR={m.error_rate:.3f}  LAT={lat_str:>8s}  "
            f"REPLICAS={m.replica_count}  QUEUE={m.request_queue}"
        )
    return "\n".join(lines)


def main():
    task_id = os.getenv("TASK_ID", "easy_scaling")
    task_level = os.getenv("TASK_LEVEL", "easy")
    env_name = "stochastic-cloudops-v2"

    print(f"[START] task={task_id} env={env_name} model={MODEL_NAME}", flush=True)

    # OpenAI Client — mandatory per hackathon rules
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    env_client = EnvClient(ENV_URL).sync()

    try:
        result = env_client.reset(task_id=task_id, task_level=task_level)
        obs = result.observation
        done = result.done
    except Exception as e:
        print(f"[END] success=false steps=0 score=0.000 rewards=", flush=True)
        return

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    rewards = []
    step_count = 0

    while not done and step_count < 20:
        step_count += 1
        error_msg = "null"

        # Build context-rich user message
        user_msg = (
            f"--- STEP {step_count} ---\n"
            f"Budget Remaining: {obs.budget_remaining:.2f}\n"
            f"Alerts: {', '.join(obs.active_alerts) if obs.active_alerts else 'None'}\n"
            f"Incident: {obs.incident_summary}\n"
            f"Telemetry:\n{format_metrics(obs)}\n\n"
            f"Decide your next action. Respond with JSON: "
            f'{{"reasoning": "...", "action": "...", "target": "..."}}'
        )
        messages.append({"role": "user", "content": user_msg})

        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                temperature=0.15,
                max_tokens=300,
            )
            llm_text = response.choices[0].message.content
            messages.append({"role": "assistant", "content": llm_text})
            action = parse_llm_response(llm_text)
        except Exception as e:
            error_msg = str(e).replace('\n', ' ')[:100]
            action = CloudOpsAction(action_type=ActionType.NO_OP, target_service="gateway")

        action_str = f"{action.action_type.value}:{action.target_service}"

        # Always step the environment (even if LLM failed — use NO_OP fallback)
        try:
            result = env_client.step(action)
            obs = result.observation
            done = result.done
            reward = result.reward or 0.0
            rewards.append(reward)
        except Exception as e:
            error_msg = str(e).replace('\n', ' ')[:100]
            done = True
            reward = 0.0
            rewards.append(reward)

        print(
            f"[STEP] step={step_count} action={action_str} "
            f"reward={reward:.2f} done={str(done).lower()} error={error_msg}",
            flush=True,
        )

    # Final score: average of all step rewards, clamped (0, 1)
    if rewards:
        final_score = max(0.01, min(0.99, sum(rewards) / len(rewards)))
    else:
        final_score = 0.01

    success = str(final_score >= 0.5).lower()
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={success} steps={step_count} "
        f"score={final_score:.3f} rewards={rewards_str}",
        flush=True,
    )


if __name__ == "__main__":
    main()