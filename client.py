"""
Type-safe EnvClient for the Stochastic CloudOps Environment.

Translates between our Pydantic models and the OpenEnv wire format.
"""
from openenv.core.env_client import EnvClient
from openenv.core.client_types import StepResult
from models import CloudOpsAction, CloudOpsObservation, CloudOpsState


class CloudOpsEnvClient(EnvClient[CloudOpsAction, CloudOpsObservation, CloudOpsState]):

    def _step_payload(self, action: CloudOpsAction) -> dict:
        """Serialize our action into the JSON dict sent over the wire."""
        return {
            "action_type": action.action_type.value,
            "target_service": action.target_service,
            "parameters": action.parameters or {},
        }

    def _parse_result(self, payload: dict) -> StepResult:
        """Deserialize the wire response into our type-safe StepResult."""
        obs_data = payload.get("observation", {})
        observation = CloudOpsObservation(
            done=payload.get("done", False),
            reward=payload.get("reward"),
            step_count=obs_data.get("step_count", 0),
            active_alerts=obs_data.get("active_alerts", []),
            metrics=obs_data.get("metrics", {}),
            current_reward=obs_data.get("current_reward", payload.get("reward") or 0.0),
            budget_remaining=obs_data.get("budget_remaining", 1.0),
            incident_summary=obs_data.get("incident_summary", ""),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: dict) -> CloudOpsState:
        """Deserialize the state response."""
        return CloudOpsState(
            services=payload.get("services", {}),
            step_count=payload.get("step_count", 0),
            total_cost=payload.get("total_cost", 0.0),
            budget=payload.get("budget", 1.0),
            action_history=payload.get("action_history", []),
            root_causes=payload.get("root_causes", []),
            root_causes_fixed=payload.get("root_causes_fixed", []),
            services_healthy_steps=payload.get("services_healthy_steps", {}),
            config_drifted=payload.get("config_drifted", {}),
        )


# Re-export so inference.py can `from client import EnvClient`
EnvClient = CloudOpsEnvClient