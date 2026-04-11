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

This stochastic environment simulates a real-world Site Reliability Engineering (SRE) and DevOps scenario. The agent is tasked with monitoring a lightweight, simulated Kubernetes-style microservice cluster. It must diagnose degraded states, investigate alerts, and execute the correct remediation actions (scaling, optimizing code, or restarting) to restore the cluster to 100% health.

This tackles a core OpenEnv requirement by simulating a task humans actually do: triaging production incidents, navigating false positives, handling stochastic drift, and deploying fixes without destroying system stability.

## Action & Observation Spaces

- **Action Space:** Uses strict Pydantic validation (`CloudOpsAction`).
  - `action_type`: Can be `RESTART_SERVICE`, `SCALE_UP`, `SCALE_DOWN`, or `NO_OP`.
  - `target_id`: The specific service to target (`web-frontend`, `payment-api`, `auth-service`, `db-cache`).
- **Observation Space:** Uses strict Pydantic validation (`CloudOpsObservation`).
  - `metrics`: Real-time CPU usage, Memory usage, and Replica counts for all 4 microservices.
  - `active_alerts`: A list of current system warnings (e.g., "OOM risk", "High CPU").
  - `cluster_health_score`: A float from 0.0 to 100.0.

## Task Descriptions & Difficulty

- **Task 1 (Easy):** Fix a single degraded service. The `web-frontend` experiences a massive CPU spike (95%) generating a single alert.
- **Task 2 (Medium):** Handle multiple distinct failures. The `db-cache` service crashes completely (0 replicas) while the `payment-api` faces an imminent Out-Of-Memory (OOM) risk.
- **Task 3 (Hard):** Diagnose cascading cluster failure. All services experience global CPU overloads (98%) while the `auth-service` goes offline simultaneously.

## Setup & Usage Instructions

To run this environment locally:

1. **Build the Docker container:**
   `docker build -t cloudops-env .`
2. **Run the container (mapped to Hugging Face's default port):**
   `docker run -p 7860:7860 cloudops-env`
3. **Set your API Key:**
   `export OPENAI_API_KEY="your_api_key_here"`
4. **Run the inference baseline:**
   `export TASK_LEVEL="hard"`
   `python inference.py`

## Baseline Scores (Model: Qwen/Qwen2.5-72B-Instruct)

- **Easy:** 0.600 _(Solved in 1 step)_
- **Medium:** 0.300 _(Solved in 6 steps - Agent successfully penalized for incorrect scaling attempts before applying the correct restart remediation)_
- **Hard:** 1.000 _(Solved in 5 steps)_
