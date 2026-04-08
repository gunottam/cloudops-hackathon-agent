import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from openenv.core.env_server import create_fastapi_app
from .environment import CloudOpsEnvironment
from models import CloudOpsAction, CloudOpsObservation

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

def main():
    # This is the entry point the validator is looking for
    uvicorn.run(app, host="0.0.0.0", port=7860)

if __name__ == "__main__":
    main()