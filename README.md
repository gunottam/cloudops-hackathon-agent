---
title: Self Healing CloudOps
emoji: 🚀
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags: [openenv]
---

# Stochastic SRE CloudOps Environment

## Environment Description & Motivation

This stochastic environment simulates a real-world Site Reliability Engineering (SRE) and DevOps scenario. The agent is tasked with monitoring a lightweight, simulated Kubernetes-style microservice cluster. It must diagnose degraded states, investigate alerts, and execute the correct remediation actions (scaling, throttling, rollback, resetting) to restore the cluster to optimal health. 

This environment tackles a core OpenEnv requirement by simulating complex tasks humans actually perform: triaging production incidents, navigating dependency cascade failures, handling stochastic drift, adhering to tight budgets, and deploying non-destructive fixes.

## Action & Observation Spaces

- **Action Space:** Uses strict Pydantic validation (`CloudOpsAction`).
  - `action_type`: Can be `scale_up`, `scale_down`, `restart`, `throttle`, `optimize`, `rollback`, or `no_op`.
  - `target_service`: The specific service to target (`gateway`, `auth-api`, `payment-db`, `cache-redis`, `worker-queue`).
- **Observation Space:** Uses strict Pydantic validation (`CloudOpsObservation`).
  - `metrics`: Real-time CPU usage, Memory usage, Error Rates, Latency, and Replica counts for all 5 microservices.
  - `active_alerts`: A list of current system warnings (e.g., "CRITICAL:CPU:auth-api").
  - `incident_summary`: An analysis of ongoing incidents payload.
  - `budget_remaining`: Actions cost budget. Exhausting this forces negative rewards.

## Task Descriptions & Difficulty

- **Task 1 (Easy - `easy_scaling`):** `Single-Fault CPU Overload`. The `auth-api` service is experiencing a CPU overload (94%). The agent must identify and fix the root cause efficiently within budget.
- **Task 2 (Medium - `medium_cascading`):** `Cascading Failure with Config Drift`. `payment-db` is overloaded, `cache-redis` has memory pressure, and `gateway` has config drift. The agent must systematically fix root causes in dependency order and use `ROLLBACK` (not `RESTART`) on the config-drifted gateway.
- **Task 3 (Hard - `hard_chaos`):** `Chaos Engineering with Mid-Episode Injection`. Multiple simultaneous failures across `auth-api`, `payment-db`, `cache-redis`, and `worker-queue`, plus config drift traps. At step 7, a surprise fault injects new failures. Tight budget constraints require strategic triage over pure scale-up spamming.

## Setup & Usage Instructions

To run this environment locally:

1. **Build the Docker container:**
   `docker build -t cloudops-env .`
2. **Run the container (mapped to Hugging Face's default port):**
   `docker run -p 7860:7860 cloudops-env`
3. **Set your API Key:**
   `export HF_TOKEN="your_hf_token_here"`
4. **Run the inference baseline:**
   `export TASK_ID="hard_chaos"`
   `python inference.py`

## Baseline Scores (Model: Qwen/Qwen2.5-72B-Instruct)

- **Easy:** 0.673
- **Medium:** 0.185
- **Hard:** 0.256
