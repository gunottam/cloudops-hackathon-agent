from openenv.core.env_client import EnvClient
from openenv.core.client_types import StepResult
from models import CloudOpsAction, CloudOpsObservation, CloudOpsState

class CloudOpsEnvClient(EnvClient[CloudOpsAction, CloudOpsObservation, CloudOpsState]):
    def _step_payload(self, action: CloudOpsAction) -> dict:
        # Translates our Pydantic action into the JSON dict sent over the wire
        return {
            "action_type": action.action_type.value,
            "target_service": action.target_service,
            "parameters": action.parameters or {},
        }

    def _parse_result(self, payload: dict) -> StepResult:
        # Translates the raw JSON response back into our type-safe StepResult
        obs_data = payload.get("observation", {})
        observation = CloudOpsObservation(
            done=payload.get("done", False),
            reward=payload.get("reward"),
            step_count=obs_data.get("step_count", 0),
            active_alerts=obs_data.get("active_alerts", []),
            metrics=obs_data.get("metrics", {}),
            total_cost=obs_data.get("total_cost", 0.0),
            stability_score=obs_data.get("stability_score", 0.0),
            current_reward=obs_data.get("current_reward", payload.get("reward") or 0.0),
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False)
        )

    def _parse_state(self, payload: dict) -> CloudOpsState:
        # Translates the metadata state into our CloudOpsState model
        return CloudOpsState(
            services=payload.get("services", {}),
            step_count=payload.get("step_count", 0),
            total_cost_penalty=payload.get("total_cost_penalty", 0.0),
            budget=payload.get("budget", 100.0),
            cumulative_penalty=payload.get("cumulative_penalty", 0.0),
        )

# Maintain the 'EnvClient' name for your inference script import
EnvClient = CloudOpsEnvClient