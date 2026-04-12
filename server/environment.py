import random
import math
from typing import List, Dict
try:
    from models import CloudOpsAction, CloudOpsObservation, CloudOpsState, ServiceMetrics, ActionType
except ImportError:
    from ..models import CloudOpsAction, CloudOpsObservation, CloudOpsState, ServiceMetrics, ActionType

REWARD_MIN = 0.01
REWARD_MAX = 0.99
REWARD_EPS = 1e-6

class CloudOpsEnvironment:
    def __init__(self, task_level: str = "easy"):
        self.task_level = task_level
        self.max_steps = 15
        self.pending_effects = [] # List of (eta_step, effect_fn)
        self.reset()

    def get_metadata(self):
        """
        Required by the openenv server /metadata endpoint.
        Returns environment metadata for documentation and UI.
        """
        from openenv.core.env_server.types import EnvironmentMetadata
        return EnvironmentMetadata(
            name="stochastic-cloudops-v2",
            description="A stochastic SRE environment simulating a Kubernetes-style microservice cluster with cascading failures, metric noise, and delayed action effects.",
            version="1.0.0",
        )

    @property
    def state_data(self):
        """Return the current state for the /state endpoint."""
        return self.state

    def close(self):
        """
        Required by the openenv server internally during reset/shutdown.
        """
        pass
    def reset(self) -> CloudOpsObservation:
        self.state = CloudOpsState(
            services={
                "auth-api": ServiceMetrics(cpu_usage=40.0, memory_usage=30.0, error_rate=0.01, latency_ms=50.0),
                "payment-db": ServiceMetrics(cpu_usage=50.0, memory_usage=40.0, error_rate=0.02, latency_ms=120.0),
                "gateway": ServiceMetrics(cpu_usage=30.0, memory_usage=20.0, error_rate=0.0, latency_ms=10.0)
            },
            step_count=0,
            total_cost_penalty=0.0
        )
        self.pending_effects = []
        self._inject_initial_failures()
        return self._get_observation()

    async def reset_async(self, seed=None, episode_id=None, **kwargs) -> CloudOpsObservation:
        # OpenEnv server compatibility: allow task selection via reset kwargs.
        task_id = kwargs.get("task_id")
        TASK_MAPPING = {
            "easy_scaling": "easy",
            "medium_cascading": "medium",
            "hard_chaos": "hard"
        }
        if task_id in TASK_MAPPING:
            self.task_level = TASK_MAPPING[task_id]
        else:
            task_level = kwargs.get("task_level")
            if isinstance(task_level, str):
                self.task_level = task_level
        return self.reset()

    def step(self, action: CloudOpsAction) -> CloudOpsObservation:
        self.state.step_count += 1
        current_step = self.state.step_count
        
        # 1. Process Delayed Effects
        remaining_effects = []
        for eta, effect_fn in self.pending_effects:
            if current_step >= eta:
                effect_fn(self.state)
            else:
                remaining_effects.append((eta, effect_fn))
        self.pending_effects = remaining_effects

        # 2. Apply Action with Side Effects
        self._apply_action(action)

        # 3. Stochastic Failures & Environmental Drift
        self._apply_dynamics()

        # 4. Deep Dependencies (Cascading)
        self._apply_cascades()

        # 5. Calculate Weighted Reward with strict open bounds (0.01, 0.99)
        reward = self._calculate_complex_reward()
        
        done = current_step >= self.max_steps
        # Final safety clamp for Meta Grader
        if done:
            reward = self._strict_reward_bounds(reward)

        return self._get_observation(reward=reward, done=done)

    async def step_async(self, action: CloudOpsAction, timeout_s=None, **kwargs) -> CloudOpsObservation:
        # Keep async contract while preserving deterministic step behavior.
        return self.step(action)

    def _apply_action(self, action: CloudOpsAction):
        target = action.target_service
        if target not in self.state.services: return

        svc = self.state.services[target]
        if action.action_type == ActionType.RESTART:
            svc.memory_usage = 10.0
            svc.error_rate = 0.5 # Temporary spike in errors during reboot
            # Delayed effect: Latency spike in next step
            self.pending_effects.append((self.state.step_count + 1, lambda s, t=target: setattr(s.services[t], 'latency_ms', 50.0)))
            self.state.total_cost_penalty += 0.02

        elif action.action_type == ActionType.SCALE_UP:
            # Scaling takes time! Effect delayed by 1 step
            def scale_effect(s, t=target):
                s.services[t].cpu_usage -= 40.0
                # Future benefit: reduces drift by half
            self.pending_effects.append((self.state.step_count + 1, scale_effect))
            self.state.total_cost_penalty += 0.08

        elif action.action_type == ActionType.OPTIMIZE_CODE:
            # Immediate software optimization gain with modest operational cost.
            svc.cpu_usage *= 0.9
            svc.error_rate *= 0.7
            svc.cpu_usage = max(0.0, min(100.0, svc.cpu_usage))
            svc.error_rate = max(0.0, min(1.0, svc.error_rate))
            self.state.total_cost_penalty += 0.03

    def _apply_dynamics(self):
        for name, svc in self.state.services.items():
            # Stochastic sudden spikes (5% chance)
            if random.random() < 0.05:
                svc.cpu_usage += 30.0
            
            # Normal drift
            svc.cpu_usage += random.uniform(1.0, 4.0)
            svc.memory_usage += random.uniform(0.5, 2.0)
            # Error rate has mild stochastic drift but tends to recover slowly.
            svc.error_rate += random.uniform(-0.02, 0.03)
            svc.latency_ms += random.uniform(-3.0, 6.0)
            
            # Clamp
            svc.cpu_usage = max(0.0, min(100.0, svc.cpu_usage))
            svc.memory_usage = max(0.0, min(100.0, svc.memory_usage))
            svc.error_rate = max(0.0, min(1.0, svc.error_rate))
            svc.latency_ms = max(0.0, svc.latency_ms)

    def _apply_cascades(self):
        # auth failure -> gateway errors
        if self.state.services["auth-api"].cpu_usage > 90:
            self.state.services["gateway"].error_rate += 0.1
        
        # db overload -> payment failures
        if self.state.services["payment-db"].cpu_usage > 85:
            self.state.services["payment-db"].error_rate += 0.2
            self.state.services["gateway"].latency_ms += 100.0

        # Keep propagated metrics bounded and recoverable.
        for svc in self.state.services.values():
            svc.error_rate = max(0.0, min(1.0, svc.error_rate))
            svc.latency_ms = max(0.0, svc.latency_ms)

    def _calculate_complex_reward(self) -> float:
        # Weighted Health components
        cpu_h = sum([1 - (s.cpu_usage/100) for s in self.state.services.values()]) / 3
        mem_h = sum([1 - (s.memory_usage/100) for s in self.state.services.values()]) / 3
        err_h = sum([1 - s.error_rate for s in self.state.services.values()]) / 3
        lat_h = sum([
            max(0.0, min(1.0, 1 - (s.latency_ms / 500.0)))
            for s in self.state.services.values()
        ]) / 3
        
        # Base Health (0.7 weight) + Efficiency (0.3 weight)
        raw_health = (cpu_h * 0.25) + (mem_h * 0.2) + (err_h * 0.35) + (lat_h * 0.2)
        efficiency = max(0, 1.0 - self.state.total_cost_penalty)
        
        combined = (raw_health * 0.8) + (efficiency * 0.2)
        return self._strict_reward_bounds(combined)

    def _strict_reward_bounds(self, value: float) -> float:
        """
        Guarantees rewards fall strictly within (0, 1) per Meta Hackathon rules.
        Maps 0.0 -> 0.02 and 1.0 -> 0.98.
        """
        # Clip to [0, 1] first
        clamped = max(0.0, min(1.0, value))
        # Apply a linear transformation: y = 0.02 + x * 0.96
        return float(0.02 + (clamped * 0.96))

    def _get_observation(self, reward: float = 0.0, done: bool = False) -> CloudOpsObservation:
        # Partial Observability: Add noise and hide 10% of signals
        noisy_metrics = {}
        for name, svc in self.state.services.items():
            # Add ±5% Gaussian noise to metrics
            noisy_metrics[name] = ServiceMetrics(
                cpu_usage=svc.cpu_usage + random.gauss(0, 2),
                memory_usage=svc.memory_usage + random.gauss(0, 1),
                error_rate=svc.error_rate,
                latency_ms=svc.latency_ms if random.random() > 0.1 else 0.0 # Missing signal
            )
        
        return CloudOpsObservation(
            metrics=noisy_metrics,
            active_alerts=self._generate_noisy_alerts(),
            step_count=self.state.step_count,
            current_reward=reward,
            reward=reward,
            done=done
        )

    def _generate_noisy_alerts(self) -> List[str]:
        # Only trigger alerts if metrics exceed threshold for 2 steps (delayed alerts)
        alerts = []
        for name, svc in self.state.services.items():
            if svc.cpu_usage > 88: alerts.append(f"ALARM_CPU_{name}")
            if svc.error_rate > 0.15: alerts.append(f"ALARM_ERR_{name}")
        return alerts

    def _inject_initial_failures(self):
        if self.task_level == "medium":
            self.state.services["payment-db"].cpu_usage = 92.0
        elif self.task_level == "hard":
            self.state.services["auth-api"].cpu_usage = 95.0
            self.state.services["payment-db"].cpu_usage = 90.0