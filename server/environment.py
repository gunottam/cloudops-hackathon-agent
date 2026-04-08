import uuid
import random
from typing import Optional, Dict, Any
from models import CloudOpsAction, ActionType, CloudOpsObservation, CloudOpsState
from openenv.core.env_server import Environment

class CloudOpsEnvironment(Environment):
    def __init__(self):
        self._state_data = {
            "services": {
                "web-frontend": {"cpu": 10.0, "mem": 20.0, "replicas": 2},
                "payment-api": {"cpu": 15.0, "mem": 15.0, "replicas": 3},
                "auth-service": {"cpu": 5.0, "mem": 10.0, "replicas": 2},
                "db-cache": {"cpu": 30.0, "mem": 40.0, "replicas": 1}
            },
            "alerts": [],
            "cluster_health_score": 100.0
        }
        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        
    def reset(self, seed: Optional[int] = None, episode_id: Optional[str] = None, **kwargs) -> CloudOpsObservation:
        self.episode_id = episode_id or str(uuid.uuid4())
        self.step_count = 0
        if seed is not None:
            random.seed(seed)
            
        task_level = kwargs.get("task_level", "easy").lower()
        
        # Base healthy state
        self._state_data = {
            "services": {
                "web-frontend": {"cpu": 10.0, "mem": 20.0, "replicas": 2},
                "payment-api": {"cpu": 15.0, "mem": 15.0, "replicas": 3},
                "auth-service": {"cpu": 5.0, "mem": 10.0, "replicas": 2},
                "db-cache": {"cpu": 30.0, "mem": 40.0, "replicas": 1}
            },
            "alerts": [],
            "cluster_health_score": 100.0
        }
        
        # Inject faults based on difficulty
        if task_level == "easy":
            self._state_data["services"]["web-frontend"]["cpu"] = 95.0
            self._state_data["alerts"].append("High CPU on web-frontend")
        elif task_level == "medium":
            self._state_data["services"]["payment-api"]["mem"] = 99.0
            self._state_data["alerts"].append("OOM risk on payment-api")
            self._state_data["services"]["db-cache"]["replicas"] = 0
            self._state_data["alerts"].append("Service down: db-cache")
        elif task_level == "hard":
            for svc in self._state_data["services"]:
                self._state_data["services"][svc]["cpu"] = 98.0
                self._state_data["alerts"].append(f"Overload on {svc}")
            self._state_data["services"]["auth-service"]["replicas"] = 0
            self._state_data["alerts"].append("Service down: auth-service")
            
        self._update_health_score()
            
        return self._get_observation(reward=0.0)
        
    def _update_health_score(self):
        alert_penalty = len(self._state_data["alerts"]) * 10.0
        self._state_data["cluster_health_score"] = max(0.0, 100.0 - alert_penalty)

    def _get_observation(self, reward: float = 0.0, done: bool = False) -> CloudOpsObservation:
        metrics = {
            k: {"cpu": v["cpu"], "mem": v["mem"], "replicas": v["replicas"]} 
            for k, v in self._state_data["services"].items()
        }
        return CloudOpsObservation(
            done=done,
            reward=reward,
            cluster_health_score=self._state_data["cluster_health_score"],
            active_alerts=list(self._state_data["alerts"]),
            metrics=metrics
        )

    def step(self, action: CloudOpsAction, timeout_s: Optional[int] = None, **kwargs) -> CloudOpsObservation:
        self.step_count += 1
        reward = 0.0
        target_id = action.target_id
        
        initial_alerts_count = len(self._state_data["alerts"])
        
        valid_targets = self._state_data["services"].keys()
        
        if action.action_type != ActionType.NO_OP and target_id not in valid_targets:
            reward = -0.1 # Invalid action penalty
        else:
            if action.action_type == ActionType.RESTART_SERVICE:
                if target_id == "db-cache" and "Service down: db-cache" in self._state_data["alerts"]:
                    self._state_data["services"][target_id]["replicas"] = 1
                    self._state_data["alerts"].remove("Service down: db-cache")
                    reward += 0.1
                elif target_id == "auth-service" and "Service down: auth-service" in self._state_data["alerts"]:
                    self._state_data["services"][target_id]["replicas"] = 2
                    self._state_data["alerts"].remove("Service down: auth-service")
                    reward += 0.1
                elif target_id == "payment-api" and "OOM risk on payment-api" in self._state_data["alerts"]:
                    self._state_data["services"][target_id]["mem"] = 15.0
                    self._state_data["alerts"].remove("OOM risk on payment-api")
                    reward += 0.1
                else:
                    reward -= 0.1 # Ineffective action
                    
            elif action.action_type == ActionType.SCALE_UP:
                if target_id == "web-frontend" and "High CPU on web-frontend" in self._state_data["alerts"]:
                    self._state_data["services"][target_id]["replicas"] += 2
                    self._state_data["services"][target_id]["cpu"] = 20.0
                    self._state_data["alerts"].remove("High CPU on web-frontend")
                    reward += 0.1
                elif "Overload on " + target_id in self._state_data["alerts"]:
                    self._state_data["services"][target_id]["replicas"] += 1
                    self._state_data["services"][target_id]["cpu"] = 20.0
                    self._state_data["alerts"].remove("Overload on " + target_id)
                    reward += 0.1
                else:
                    reward -= 0.1
                    
            elif action.action_type == ActionType.NO_OP:
                reward -= 0.1 # Time penalty
        
        self._update_health_score()
        
        done = False
        if self._state_data["cluster_health_score"] >= 100.0:
            reward += 0.5
            done = True
        
        if self.step_count >= 15:
            done = True
            
        return self._get_observation(reward=reward, done=done)

    @property
    def state(self) -> CloudOpsState:
        return CloudOpsState(
            episode_id=self.episode_id,
            step_count=self.step_count,
            max_steps=15,
            resolved_alerts=0, 
            total_alerts=0
        )