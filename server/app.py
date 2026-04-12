"""
FastAPI entry point for the Stochastic CloudOps OpenEnv environment.

Uses the OpenEnv SDK's create_fastapi_app factory to register all standard
endpoints (/health, /schema, /metadata, /mcp, /ws, /openapi.json).
We override /reset, /step, and /state to support task_id mapping,
episode-persistent trajectory tracking, and full state inspection.
"""
import os
import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from openenv.core.env_server import create_fastapi_app
from server.environment import CloudOpsEnvironment
from models import CloudOpsAction, CloudOpsObservation

# ─── Create the SDK-managed FastAPI app ───
# This registers /health, /schema, /metadata, /mcp, /ws, /openapi.json,
# plus default /reset, /step, /state which we will override below.
app = create_fastapi_app(
    CloudOpsEnvironment,
    CloudOpsAction,
    CloudOpsObservation,
)

# Remove SDK-registered /reset, /step, /state routes so our overrides take priority.
# We keep /health, /schema, /metadata, /mcp, /ws, /openapi.json from the SDK.
_override_paths = {"/reset", "/step", "/state"}
app.routes[:] = [
    route for route in app.routes
    if not (hasattr(route, "path") and route.path in _override_paths)
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Persistent environment instance ───
# We store a single env instance on app.state so that /reset creates it
# and /step uses the same one, preserving trajectory for grading.
app.state.env = CloudOpsEnvironment("easy")
app.state.env.reset()

# ─── Task ID mapping ───
TASK_MAPPING = {
    "easy_scaling":      "easy",
    "medium_cascading":  "medium",
    "hard_chaos":        "hard",
}


@app.post("/reset", tags=["Environment Control"])
async def custom_reset(request: Request):
    """
    Reset the environment for a new episode.

    Accepts task_id (from Meta's grader) or task_level, plus optional seed
    for reproducible episodes.
    """
    import json
    try:
        data = await request.json()
    except json.JSONDecodeError:
        data = {}
    
    task_id = data.get("task_id")
    task_level = TASK_MAPPING.get(task_id, data.get("task_level", "easy"))
    seed = data.get("seed")

    env = CloudOpsEnvironment(task_level=task_level)
    observation = env.reset(seed=seed)
    app.state.env = env

    obs_dict = observation.model_dump()
    return {
        "observation": obs_dict,
        "done": False,
        "reward": 0.0,
    }


@app.post("/step", tags=["Environment Control"])
async def custom_step(request: Request):
    """
    Execute one step in the environment.

    Uses the persistent env instance from /reset so that the full trajectory
    is tracked for trajectory-based grading.
    """
    import json
    try:
        data = await request.json()
    except json.JSONDecodeError:
        data = {}
        
    action_data = data.get("action", data)

    action = CloudOpsAction(
        action_type=action_data.get("action_type", "no_op"),
        target_service=action_data.get("target_service", "gateway"),
        parameters=action_data.get("parameters", {}),
    )

    env = app.state.env
    observation = env.step(action)

    obs_dict = observation.model_dump()
    return {
        "observation": obs_dict,
        "done": observation.done,
        "reward": observation.reward,
    }


@app.get("/state", tags=["State Management"])
async def get_state():
    """
    Return the full ground-truth state including trajectory history.

    This is used by the grader to evaluate the agent's full action sequence,
    not just the final reward.
    """
    env = app.state.env
    state = env.state
    return state.model_dump()


# ─── Entry point ───

def main():
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()