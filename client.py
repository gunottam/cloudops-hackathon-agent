from openenv.core.env_client import EnvClient
from openenv.core.client_types import StepResult
from models import CloudOpsAction, CloudOpsObservation, CloudOpsState

class CloudOpsEnvClient(EnvClient[CloudOpsAction, CloudOpsObservation, CloudOpsState]):
    def _step_payload(self, action: CloudOpsAction) -> dict:
        # Translates our Pydantic action into the JSON dict sent over the wire
        return {
            "action_type": action.action_type.value,
            "target_id": getattr(action, "target_id", None)
        }

    def _parse_result(self, payload: dict) -> StepResult:
        # Translates the raw JSON response back into our type-safe StepResult
        obs_data = payload.get("observation", {})
        observation = CloudOpsObservation(
            done=payload.get("done", False),
            reward=payload.get("reward"),
            cluster_health_score=obs_data.get("cluster_health_score", 0.0),
            active_alerts=obs_data.get("active_alerts", []),
            metrics=obs_data.get("metrics", {})
        )
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False)
        )

    def _parse_state(self, payload: dict) -> CloudOpsState:
        # Translates the metadata state into our CloudOpsState model
        return CloudOpsState(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
            max_steps=payload.get("max_steps", 15),
            resolved_alerts=payload.get("resolved_alerts", 0),
            total_alerts=payload.get("total_alerts", 0)
        )

# Maintain the 'EnvClient' name for your inference script import
EnvClient = CloudOpsEnvClient