import uvicorn
import os
from fastapi import Request
from fastapi.middleware.cors import CORSMiddleware
from openenv.core.env_server import create_fastapi_app
from server.environment import CloudOpsEnvironment
from models import CloudOpsAction, CloudOpsObservation

# Initialize the base app
app = create_fastapi_app(
    CloudOpsEnvironment,
    CloudOpsAction,
    CloudOpsObservation
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# HELPER: Meta's grader often sends 'task_id'. 
# We need to map those IDs back to our levels.
TASK_MAPPING = {
    "easy_scaling": "easy",
    "medium_cascading": "medium",
    "hard_chaos": "hard"
}

@app.post("/reset")
async def custom_reset(request: Request):
    """
    Override the default reset to ensure task_id from Meta 
    is correctly mapped to our Environment levels.
    """
    data = await request.json()
    # Check for Meta's task_id first, then fallback to task_level
    task_id = data.get("task_id")
    task_level = TASK_MAPPING.get(task_id, data.get("task_level", "easy"))
    
    # Get the environment instance from the app state
    # The SDK usually stores it in app.state.env
    env = app.state.env
    # Set the task_level then call reset (reset() takes no args)
    env.task_level = task_level
    observation = env.reset()
    
    return {
        "observation": observation.model_dump() if hasattr(observation, 'model_dump') else observation,
        "done": False,
        "reward": 0.0,
        "info": {"task_id": task_id, "task_level": task_level}
    }

def main():
    # Use the port from environment variable (HF default is 7860)
    port = int(os.getenv("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)

if __name__ == "__main__":
    main()