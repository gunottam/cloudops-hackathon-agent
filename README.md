---
title: Stochastic CloudOps SRE Environment
emoji: 🔧
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
app_port: 7860
tags:
  - openenv
---

# 🔧 Stochastic CloudOps v2 — A Production-Grade SRE Environment

An OpenEnv-compliant reinforcement learning environment that simulates a **real-world Site Reliability Engineering (SRE)** incident response scenario. An LLM agent must monitor, diagnose, and remediate failures across a 5-service Kubernetes-style cluster with cascading dependencies, stochastic dynamics, and adversarial trap states.

## Why This Environment?

Production incident response is one of the hardest tasks to automate — it requires **causal reasoning** (not just pattern matching), **multi-step planning** (fix root causes before symptoms), and **resource awareness** (every action has a cost). This environment captures those challenges:

- **Cascading failures** propagate through a realistic dependency graph
- **Config drift traps** punish agents that apply the wrong fix
- **Partial observability** with noisy metrics and delayed alerts
- **Budget constraints** force cost-efficient decision-making
- **Mid-episode fault injection** (Hard mode) tests adaptive reasoning

## Cluster Architecture

```
            ┌─────────────┐
            │   gateway    │
            └──┬───────┬───┘
               │       │
        ┌──────▼──┐  ┌─▼──────────┐
        │ auth-api │  │ payment-db │
        └────┬────┘  └─────┬──────┘
             │             │
        ┌────▼─────┐       │
        │cache-redis│◄─────┘
        └────▲─────┘
             │
     ┌───────┴───────┐
     │ worker-queue   │
     └───────────────┘
```

**Dependency rules:**
- `gateway` → depends on `auth-api` and `payment-db`
- `auth-api` → depends on `cache-redis`
- `worker-queue` → depends on `payment-db` and `cache-redis`

When an upstream service degrades, all dependents cascade-fail. Fixing downstream symptoms without addressing the root cause is a **trap** that wastes budget.

## Action Space

| Action       | Effect                                          | Cost   | Delay   |
|--------------|------------------------------------------------|--------|---------|
| `scale_up`   | Adds replicas, reduces CPU load significantly  | HIGH   | 2 steps |
| `scale_down` | Removes replicas, saves budget, risks overload | LOW    | Instant |
| `restart`    | Clears memory/queue, brief error spike         | MEDIUM | Instant |
| `throttle`   | Rate-limits traffic, reduces CPU, adds latency | LOW    | Instant |
| `optimize`   | Code-level fix, small steady improvement       | LOW    | Instant |
| `rollback`   | **Only** fix for config-drift failures         | MEDIUM | Instant |
| `no_op`      | Observe — sometimes the wisest choice          | FREE   | Instant |

## Observation Space

Each step returns:
- **Per-service metrics**: `cpu_usage`, `memory_usage`, `error_rate`, `latency_ms`, `replica_count`, `request_queue`
- **Active alerts**: `CRITICAL:CPU:auth-api`, `WARNING:QUEUE:worker-queue`, etc.
- **Incident summary**: Human-readable description of active incidents
- **Budget remaining**: How much budget the agent has left
- **Partial observability**: Metrics include ±3% Gaussian noise, 12% chance of missing latency data, and occasional red-herring alerts

## Task Descriptions & Difficulty

### Task 1: Easy — Single-Fault CPU Overload
- `auth-api` CPU spikes to 94% with rising error rate
- **Optimal strategy**: SCALE_UP or THROTTLE on auth-api
- **Grading**: 40% cluster health, 30% auth-api fix, 20% step efficiency, 10% budget

### Task 2: Medium — Cascading Failure + Config Drift
- `payment-db` overloaded (CPU 92%, latency 350ms)
- `cache-redis` memory pressure (93%)
- `gateway` has **config drift** — only ROLLBACK fixes it (RESTART is a trap!)
- **Grading**: 35% health, 25% root causes fixed, 15% config rollback, 15% budget, 10% no thrashing

### Task 3: Hard — Chaos Engineering
- 4 services degraded simultaneously, config drift on `auth-api`
- **Step 7 surprise**: Gateway config drift + worker-queue spike injected mid-episode
- Budget is tight — overspending terminates the episode
- **Grading**: 30% health, 20% root causes, 15% chaos survival, 15% budget, 10% trap avoidance, 10% strategy diversity

## Setup & Usage

### 1. Build and Run
```bash
docker build -t cloudops-env .
docker run -p 7860:7860 cloudops-env
```

### 2. Run the Inference Agent
```bash
export OPENAI_API_KEY="your_key"
export TASK_ID="hard_chaos"
export TASK_LEVEL="hard"
python inference.py
```

### 3. Validate
```bash
# Local structure validation
openenv validate

# Runtime validation (server must be running)
openenv validate http://localhost:7860
```

## Baseline Scores

Scored using a scripted "alert-chasing" policy (no LLM reasoning) with `seed=42`:

| Task | Score | Steps | Notes |
|------|-------|-------|-------|
| Easy | **0.673** | 20 | Throttles the highest-CPU service reactively |
| Medium | **0.185** | 18 | Fails to ROLLBACK config drift — uses wrong actions on gateway |
| Hard | **0.256** | 15 | Cannot adapt to mid-episode chaos injection |

These scores demonstrate that:
- **Easy** is solvable with basic reactive logic (~0.67)
- **Medium** requires understanding config drift — naive strategies fail (~0.19)
- **Hard** requires adaptive planning — the scripted baseline collapses after step 7 (~0.26)

An LLM agent with the full system prompt (dependency graph + config drift rules) should score **0.7–0.9** on Easy, **0.5–0.7** on Medium, and **0.4–0.6** on Hard.

## Key Design Decisions

1. **Trajectory-based grading**: Graders analyze full action history — not just final reward. Thrashing, budget waste, and wrong-fix-for-root-cause are all penalized.

2. **Trap states**: Config drift can only be fixed with ROLLBACK. Agents that blindly RESTART or SCALE_UP drifted services get penalized — testing causal reasoning.

3. **Delayed effects**: SCALE_UP takes 2 steps to deploy. This forces planning ahead rather than reactive firefighting.

4. **Seed reproducibility**: `reset(seed=42)` produces identical episodes for deterministic evaluation.

5. **Budget pressure**: Medium and Hard modes terminate on budget overrun, preventing brute-force-everything strategies.

## Technical Stack

- **Runtime**: FastAPI + Uvicorn on Python 3.11
- **SDK**: OpenEnv (`openenv-core`) for HTTP/WebSocket/MCP protocol compliance
- **Models**: Pydantic v2 for type-safe Action/Observation/State
- **Inference**: OpenAI-compatible API with structured JSON output
- **Deployment**: Docker container on HuggingFace Spaces (2 vCPU, 8GB RAM)
