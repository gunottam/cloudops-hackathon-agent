"""
Stochastic CloudOps Environment — a production-grade SRE simulation.

Simulates a Kubernetes-style microservice cluster with:
  • 5 interdependent services with a realistic dependency graph
  • Stochastic metric drift, sudden spikes, and cascading failures
  • Delayed action effects (scaling takes 2 steps to deploy)
  • Partial observability (noisy metrics, delayed/false alerts)
  • Trap states (fixing symptoms instead of root cause makes things worse)
  • Config drift mechanics (only ROLLBACK can fix config-based failures)
  • Budget constraints (overspending terminates the episode on Hard)
  • Trajectory tracking for deterministic per-task grading
"""
import random
import math
from typing import List, Dict, Optional, Tuple, Callable

try:
    from models import (
        CloudOpsAction, CloudOpsObservation, CloudOpsState,
        ServiceMetrics, ActionType,
    )
except ImportError:
    from ..models import (
        CloudOpsAction, CloudOpsObservation, CloudOpsState,
        ServiceMetrics, ActionType,
    )

# ────────────────────────── Constants ──────────────────────────
REWARD_FLOOR = 0.01
REWARD_CEIL  = 0.99

# Service dependency graph:
#   gateway → auth-api → cache-redis
#   gateway → payment-db
#   worker-queue → payment-db
#   worker-queue → cache-redis
SERVICES = ["gateway", "auth-api", "payment-db", "cache-redis", "worker-queue"]

DEPENDENCY_GRAPH: Dict[str, List[str]] = {
    "gateway":      ["auth-api", "payment-db"],
    "auth-api":     ["cache-redis"],
    "payment-db":   [],
    "cache-redis":  [],
    "worker-queue": ["payment-db", "cache-redis"],
}

# Action cost table (budget impact)
ACTION_COSTS = {
    ActionType.SCALE_UP:   0.12,
    ActionType.SCALE_DOWN: 0.02,
    ActionType.RESTART:    0.05,
    ActionType.THROTTLE:   0.03,
    ActionType.OPTIMIZE:   0.04,
    ActionType.ROLLBACK:   0.06,
    ActionType.NO_OP:      0.00,
}

MAX_STEPS = {
    "easy":   20,
    "medium": 18,
    "hard":   15,
}


class CloudOpsEnvironment:
    """
    A stochastic, partially-observable SRE environment with deep dynamics.

    The environment tracks full trajectory state for deterministic grading,
    supports seed-based reproducibility, and implements the OpenEnv
    reset/step/state contract.
    """

    def __init__(self, task_level: str = "easy"):
        self.task_level = task_level
        self._rng = random.Random()
        self.pending_effects: List[Tuple[int, Callable]] = []
        self.reset()

    # ───────────────────── OpenEnv Metadata ─────────────────────

    def get_metadata(self):
        """Return environment metadata for the /metadata endpoint."""
        from openenv.core.env_server.types import EnvironmentMetadata
        return EnvironmentMetadata(
            name="stochastic-cloudops-v2",
            description=(
                "A stochastic SRE environment simulating a Kubernetes-style "
                "microservice cluster with 5 interdependent services, cascading "
                "failures, partial observability, trap states, budget constraints, "
                "and delayed action effects. Designed to test multi-step causal "
                "reasoning and resource-efficient incident remediation."
            ),
            version="1.0.0",
        )

    def close(self):
        """Cleanup (no external resources to release)."""
        pass

    # ───────────────────── Reset ─────────────────────

    def reset(self, seed: Optional[int] = None, **kwargs) -> CloudOpsObservation:
        """Reset the environment to a fresh episode.

        Args:
            seed: Optional RNG seed for reproducible episodes.
        """
        if seed is not None:
            self._rng = random.Random(seed)
        else:
            self._rng = random.Random()

        self.max_steps = MAX_STEPS.get(self.task_level, 20)
        self.pending_effects = []
        self._mid_episode_injected = False

        # Fresh baseline metrics for all 5 services
        self.state = CloudOpsState(
            services={
                "gateway":      ServiceMetrics(cpu_usage=25.0, memory_usage=20.0, error_rate=0.01, latency_ms=15.0, replica_count=3),
                "auth-api":     ServiceMetrics(cpu_usage=30.0, memory_usage=25.0, error_rate=0.02, latency_ms=45.0, replica_count=2),
                "payment-db":   ServiceMetrics(cpu_usage=40.0, memory_usage=35.0, error_rate=0.01, latency_ms=100.0, replica_count=2),
                "cache-redis":  ServiceMetrics(cpu_usage=15.0, memory_usage=50.0, error_rate=0.005, latency_ms=5.0, replica_count=2),
                "worker-queue": ServiceMetrics(cpu_usage=35.0, memory_usage=30.0, error_rate=0.01, latency_ms=200.0, replica_count=2),
            },
            step_count=0,
            total_cost=0.0,
            budget=1.0,
            action_history=[],
            root_causes=[],
            root_causes_fixed=[],
            services_healthy_steps={s: 0 for s in SERVICES},
            config_drifted={s: False for s in SERVICES},
        )

        self._inject_initial_failures()
        return self._build_observation(reward=0.0, done=False)

    async def reset_async(self, seed=None, episode_id=None, **kwargs) -> CloudOpsObservation:
        """Async reset — supports task_id selection from the platform."""
        task_id = kwargs.get("task_id")
        TASK_MAP = {"easy_scaling": "easy", "medium_cascading": "medium", "hard_chaos": "hard"}
        if task_id and task_id in TASK_MAP:
            self.task_level = TASK_MAP[task_id]
        elif "task_level" in kwargs and isinstance(kwargs["task_level"], str):
            self.task_level = kwargs["task_level"]
        return self.reset(seed=seed)

    # ───────────────────── Step ─────────────────────

    def step(self, action: CloudOpsAction, **kwargs) -> CloudOpsObservation:
        """Execute one step of the SRE simulation."""
        self.state.step_count += 1
        step = self.state.step_count

        # 1) Record action in trajectory
        self.state.action_history.append({
            "step": step,
            "action": action.action_type.value,
            "target": action.target_service,
        })

        # 2) Process matured delayed effects
        remaining = []
        for eta, fn in self.pending_effects:
            if step >= eta:
                fn(self.state)
            else:
                remaining.append((eta, fn))
        self.pending_effects = remaining

        # 3) Apply the agent's action
        self._apply_action(action)

        # 4) Stochastic environmental drift
        self._apply_drift()

        # 5) Mid-episode fault injection (Hard mode surprise)
        if self.task_level == "hard" and not self._mid_episode_injected and step == 7:
            self._inject_mid_episode_chaos()
            self._mid_episode_injected = True

        # 6) Cascade propagation through dependency graph
        self._propagate_cascades()

        # 7) Track healthy services
        self._update_health_tracking()

        # 8) Compute step reward (trajectory-aware)
        reward = self._compute_reward(action)

        # 9) Check termination
        done = step >= self.max_steps
        # Budget blowout terminates early on medium/hard
        if self.task_level in ("medium", "hard") and self.state.total_cost > self.state.budget:
            done = True

        return self._build_observation(reward=reward, done=done)

    async def step_async(self, action: CloudOpsAction, timeout_s=None, **kwargs) -> CloudOpsObservation:
        return self.step(action)

    # ───────────────────── Action Application ─────────────────────

    def _apply_action(self, action: CloudOpsAction):
        target = action.target_service
        if target not in self.state.services:
            return  # Invalid target — penalized in reward

        svc = self.state.services[target]
        cost = ACTION_COSTS.get(action.action_type, 0.0)
        self.state.total_cost += cost

        at = action.action_type
        step = self.state.step_count

        if at == ActionType.RESTART:
            # Immediate: memory drops, errors briefly spike, then settle
            svc.memory_usage = max(10.0, svc.memory_usage * 0.3)
            old_err = svc.error_rate
            svc.error_rate = min(1.0, svc.error_rate + 0.15)  # Temporary spike
            svc.request_queue = 0
            # Delayed: error rate recovers below original in 1 step
            self.pending_effects.append((step + 1, lambda s, t=target, e=old_err: (
                setattr(s.services[t], 'error_rate', max(0.01, e * 0.5)),
                setattr(s.services[t], 'latency_ms', max(10.0, s.services[t].latency_ms * 0.7)),
            )))

        elif at == ActionType.SCALE_UP:
            # Delayed 2 steps — expensive but powerful
            def scale_up_effect(s, t=target):
                s.services[t].cpu_usage = max(5.0, s.services[t].cpu_usage - 35.0)
                s.services[t].replica_count += 1
                s.services[t].request_queue = max(0, s.services[t].request_queue - 50)
            self.pending_effects.append((step + 2, scale_up_effect))

        elif at == ActionType.SCALE_DOWN:
            # Immediate cost savings, but increases load risk
            svc.replica_count = max(1, svc.replica_count - 1)
            svc.cpu_usage = min(100.0, svc.cpu_usage + 15.0)

        elif at == ActionType.THROTTLE:
            # Reduces CPU load immediately but increases latency (traffic shaping)
            svc.cpu_usage = max(5.0, svc.cpu_usage * 0.65)
            svc.latency_ms += 80.0  # Latency cost of throttling
            svc.request_queue = max(0, svc.request_queue - 30)
            svc.error_rate = max(0.0, svc.error_rate * 0.8)

        elif at == ActionType.OPTIMIZE:
            # Small but steady improvement, no side effects
            svc.cpu_usage = max(5.0, svc.cpu_usage * 0.92)
            svc.memory_usage = max(5.0, svc.memory_usage * 0.95)
            svc.error_rate = max(0.0, svc.error_rate * 0.85)

        elif at == ActionType.ROLLBACK:
            # Only action that fixes config-drift failures
            if self.state.config_drifted.get(target, False):
                self.state.config_drifted[target] = False
                svc.error_rate = max(0.01, svc.error_rate * 0.3)
                svc.latency_ms = max(10.0, svc.latency_ms * 0.5)
                if target not in self.state.root_causes_fixed and f"config_drift_{target}" in self.state.root_causes:
                    self.state.root_causes_fixed.append(target)
            else:
                # TRAP: Rolling back a service that isn't drifted makes things worse
                svc.error_rate = min(1.0, svc.error_rate + 0.1)
                svc.latency_ms += 50.0

        # NO_OP — do nothing (costs nothing)

    # ───────────────────── Environmental Drift ─────────────────────

    def _apply_drift(self):
        """Stochastic metric drift with sudden spike potential."""
        for name, svc in self.state.services.items():
            # Normal drift
            svc.cpu_usage += self._rng.uniform(0.5, 3.0)
            svc.memory_usage += self._rng.uniform(0.2, 1.5)
            svc.error_rate += self._rng.uniform(-0.01, 0.02)
            svc.latency_ms += self._rng.uniform(-2.0, 5.0)
            svc.request_queue += self._rng.randint(-5, 10)

            # Sudden spike (6% chance per service per step)
            if self._rng.random() < 0.06:
                spike_type = self._rng.choice(["cpu", "mem", "err", "lat"])
                if spike_type == "cpu":
                    svc.cpu_usage += self._rng.uniform(15.0, 30.0)
                elif spike_type == "mem":
                    svc.memory_usage += self._rng.uniform(10.0, 20.0)
                elif spike_type == "err":
                    svc.error_rate += self._rng.uniform(0.05, 0.15)
                elif spike_type == "lat":
                    svc.latency_ms += self._rng.uniform(50.0, 150.0)

            # Config drift worsens error rates over time
            if self.state.config_drifted.get(name, False):
                svc.error_rate += 0.03
                svc.latency_ms += 10.0

            # Clamp all metrics
            svc.cpu_usage     = max(0.0, min(100.0, svc.cpu_usage))
            svc.memory_usage  = max(0.0, min(100.0, svc.memory_usage))
            svc.error_rate    = max(0.0, min(1.0, svc.error_rate))
            svc.latency_ms    = max(0.0, svc.latency_ms)
            svc.request_queue = max(0, svc.request_queue)

    # ───────────────────── Cascading Failures ─────────────────────

    def _propagate_cascades(self):
        """
        Dependency-graph cascade propagation.

        When an upstream service is unhealthy, its downstream dependents degrade.
        This creates multi-step causal chains the agent must reason about.
        """
        for parent, children in DEPENDENCY_GRAPH.items():
            p = self.state.services[parent]
            parent_sick = p.cpu_usage > 85 or p.error_rate > 0.3 or p.memory_usage > 90

            if parent_sick:
                for child in children:
                    c = self.state.services[child]
                    # Downstream sees increased errors and latency
                    c.error_rate = min(1.0, c.error_rate + 0.08)
                    c.latency_ms += 40.0
                    c.request_queue += 15

        # Special: cache-redis memory > 90 → auth-api and worker-queue slow down
        cache = self.state.services["cache-redis"]
        if cache.memory_usage > 90:
            self.state.services["auth-api"].latency_ms += 60.0
            self.state.services["worker-queue"].latency_ms += 40.0

        # Re-clamp after cascading
        for svc in self.state.services.values():
            svc.error_rate    = max(0.0, min(1.0, svc.error_rate))
            svc.latency_ms    = max(0.0, svc.latency_ms)
            svc.request_queue = max(0, svc.request_queue)

    # ───────────────────── Health Tracking ─────────────────────

    def _update_health_tracking(self):
        for name, svc in self.state.services.items():
            if self._is_healthy(svc):
                self.state.services_healthy_steps[name] = (
                    self.state.services_healthy_steps.get(name, 0) + 1
                )

    def _is_healthy(self, svc: ServiceMetrics) -> bool:
        return (svc.cpu_usage < 75 and svc.memory_usage < 80 and
                svc.error_rate < 0.1 and svc.latency_ms < 300)

    # ───────────────────── Reward Function ─────────────────────

    def _compute_reward(self, action: CloudOpsAction) -> float:
        """
        Trajectory-aware reward per the hackathon rules:
          • Positive fractional reward (+0.05 to +0.15) for actions that improve health
          • Negative fractional reward (-0.05 to -0.2) for harmful actions
          • Bounded strictly within (0.01, 0.99)
        """
        # Component 1: Overall cluster health [0, 1]
        health_scores = []
        for svc in self.state.services.values():
            cpu_h  = max(0.0, 1.0 - svc.cpu_usage / 100.0)
            mem_h  = max(0.0, 1.0 - svc.memory_usage / 100.0)
            err_h  = max(0.0, 1.0 - svc.error_rate)
            lat_h  = max(0.0, min(1.0, 1.0 - svc.latency_ms / 500.0))
            queue_h = max(0.0, min(1.0, 1.0 - svc.request_queue / 200.0))
            # Weighted per-service health
            h = cpu_h * 0.25 + mem_h * 0.15 + err_h * 0.30 + lat_h * 0.15 + queue_h * 0.15
            health_scores.append(h)
        cluster_health = sum(health_scores) / len(health_scores)

        # Component 2: Budget efficiency [0, 1]
        budget_ratio = max(0.0, 1.0 - self.state.total_cost / max(self.state.budget, 0.01))

        # Component 3: Root-cause progress bonus
        rc_total = max(len(self.state.root_causes), 1)
        rc_fixed = len(self.state.root_causes_fixed)
        rc_bonus = rc_fixed / rc_total * 0.15

        # Component 4: Action quality penalty
        action_penalty = 0.0
        hist = self.state.action_history
        if len(hist) >= 2:
            last = hist[-1]
            prev = hist[-2]
            # Penalize thrashing: same action on same target consecutively
            if last["action"] == prev["action"] and last["target"] == prev["target"]:
                action_penalty += 0.05
            # Penalize invalid target
            if last["target"] not in self.state.services:
                action_penalty += 0.1

        # Combine
        raw = (cluster_health * 0.55) + (budget_ratio * 0.20) + rc_bonus - action_penalty
        return self._clamp_reward(raw)

    def _clamp_reward(self, value: float) -> float:
        """Strict (0, 1) bounding per hackathon rules."""
        clamped = max(0.0, min(1.0, value))
        return float(REWARD_FLOOR + clamped * (REWARD_CEIL - REWARD_FLOOR))

    # ───────────────────── Initial Fault Injection ─────────────────────

    def _inject_initial_failures(self):
        """Set up the initial incident scenario per difficulty level."""
        if self.task_level == "easy":
            # Single-fault: auth-api CPU overload — straightforward SCALE_UP or THROTTLE
            self.state.services["auth-api"].cpu_usage = 94.0
            self.state.services["auth-api"].error_rate = 0.12
            self.state.root_causes.append("cpu_overload_auth-api")

        elif self.task_level == "medium":
            # Multi-fault with cascading: payment-db overload + cache eviction storm
            self.state.services["payment-db"].cpu_usage = 92.0
            self.state.services["payment-db"].error_rate = 0.18
            self.state.services["payment-db"].latency_ms = 350.0
            self.state.services["cache-redis"].memory_usage = 93.0
            self.state.services["cache-redis"].latency_ms = 80.0
            # Config drift on gateway — only ROLLBACK fixes it
            self.state.config_drifted["gateway"] = True
            self.state.services["gateway"].error_rate = 0.22
            self.state.services["gateway"].latency_ms = 180.0
            self.state.root_causes.extend([
                "cpu_overload_payment-db",
                "memory_pressure_cache-redis",
                "config_drift_gateway",
            ])

        elif self.task_level == "hard":
            # Chaos: multiple simultaneous failures + config drift + high noise
            self.state.services["auth-api"].cpu_usage = 96.0
            self.state.services["auth-api"].error_rate = 0.25
            self.state.services["payment-db"].cpu_usage = 88.0
            self.state.services["payment-db"].memory_usage = 85.0
            self.state.services["payment-db"].latency_ms = 400.0
            self.state.services["cache-redis"].memory_usage = 95.0
            self.state.services["cache-redis"].error_rate = 0.15
            self.state.services["worker-queue"].request_queue = 150
            self.state.services["worker-queue"].cpu_usage = 82.0
            # Config drift on auth-api — trap: scaling won't fix auth if config is drifted
            self.state.config_drifted["auth-api"] = True
            self.state.root_causes.extend([
                "cpu_overload_auth-api",
                "config_drift_auth-api",
                "memory_pressure_cache-redis",
                "overload_payment-db",
                "queue_backlog_worker-queue",
            ])

    # ───────────────────── Mid-Episode Chaos (Hard Only) ─────────────────────

    def _inject_mid_episode_chaos(self):
        """
        Surprise fault injection at step 7 on Hard mode.

        This tests whether the agent can adapt to changing conditions
        after initial stabilization.
        """
        # Gateway config drift appears mid-episode
        self.state.config_drifted["gateway"] = True
        self.state.services["gateway"].error_rate += 0.2
        self.state.services["gateway"].latency_ms += 120.0
        self.state.root_causes.append("config_drift_gateway")

        # Worker queue sudden spike
        self.state.services["worker-queue"].request_queue += 100
        self.state.services["worker-queue"].cpu_usage += 20.0

    # ───────────────────── Observation Builder ─────────────────────

    def _build_observation(self, reward: float, done: bool) -> CloudOpsObservation:
        """
        Build a partially-observable, noisy observation.

        The agent sees noisy metrics with occasional missing signals,
        delayed alerts, and red-herring alerts.
        """
        noisy_metrics = {}
        for name, svc in self.state.services.items():
            noisy_metrics[name] = ServiceMetrics(
                cpu_usage=max(0.0, min(100.0, svc.cpu_usage + self._rng.gauss(0, 3))),
                memory_usage=max(0.0, min(100.0, svc.memory_usage + self._rng.gauss(0, 2))),
                error_rate=max(0.0, min(1.0, svc.error_rate + self._rng.gauss(0, 0.01))),
                # 12% chance of missing latency signal
                latency_ms=max(0.0, svc.latency_ms + self._rng.gauss(0, 5)) if self._rng.random() > 0.12 else 0.0,
                replica_count=svc.replica_count,
                request_queue=max(0, svc.request_queue + self._rng.randint(-3, 3)),
            )

        alerts = self._generate_alerts()
        incident = self._generate_incident_summary()

        return CloudOpsObservation(
            metrics=noisy_metrics,
            active_alerts=alerts,
            step_count=self.state.step_count,
            current_reward=reward,
            reward=reward,
            done=done,
            budget_remaining=max(0.0, self.state.budget - self.state.total_cost),
            incident_summary=incident,
        )

    def _generate_alerts(self) -> List[str]:
        """Generate alerts with realistic delays and occasional red herrings."""
        alerts = []
        for name, svc in self.state.services.items():
            if svc.cpu_usage > 85:
                alerts.append(f"CRITICAL:CPU:{name}")
            elif svc.cpu_usage > 70:
                alerts.append(f"WARNING:CPU:{name}")
            if svc.memory_usage > 88:
                alerts.append(f"CRITICAL:MEM:{name}")
            if svc.error_rate > 0.15:
                alerts.append(f"CRITICAL:ERR:{name}")
            elif svc.error_rate > 0.08:
                alerts.append(f"WARNING:ERR:{name}")
            if svc.latency_ms > 300:
                alerts.append(f"CRITICAL:LAT:{name}")
            if svc.request_queue > 80:
                alerts.append(f"WARNING:QUEUE:{name}")

        # Red-herring alert (10% chance) — tests whether agent investigates carefully
        if self._rng.random() < 0.10:
            decoy = self._rng.choice(SERVICES)
            alerts.append(f"WARNING:ANOMALY:{decoy}")

        return alerts

    def _generate_incident_summary(self) -> str:
        """Generate a brief textual incident summary for the LLM agent."""
        critical = []
        for name, svc in self.state.services.items():
            issues = []
            if svc.cpu_usage > 85:
                issues.append(f"CPU {svc.cpu_usage:.0f}%")
            if svc.memory_usage > 85:
                issues.append(f"MEM {svc.memory_usage:.0f}%")
            if svc.error_rate > 0.15:
                issues.append(f"ERR {svc.error_rate:.0%}")
            if svc.latency_ms > 300:
                issues.append(f"LAT {svc.latency_ms:.0f}ms")
            if svc.request_queue > 80:
                issues.append(f"QUEUE {svc.request_queue}")
            if issues:
                critical.append(f"{name}: {', '.join(issues)}")

        if not critical:
            return "All services nominal."
        return "Active incidents: " + " | ".join(critical)

    # ───────────────────── State Property ─────────────────────

    @property
    def state_data(self):
        return self.state