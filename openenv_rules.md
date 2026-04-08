# OpenEnv Hackathon: Strict Execution Rules

## 1. The OpenEnv Interface (CRITICAL)
Do NOT use standard OpenAI Gym or Gymnasium interfaces. 
OpenEnv environments operate as containerized microservices communicating via WebSocket/HTTP. 
Every environment MUST expose exactly three methods in the server logic:
- `reset(seed=None, episode_id=None, **kwargs) -> Observation`
- `step(action: Action, timeout_s=None, **kwargs) -> Observation`
- `@property state() -> State`

## 2. Type-Safe Pydantic Models
All inputs and outputs must be strict Pydantic models subclassing OpenEnv base types:
- `Action`: Must define exact parameters (e.g., `service_id: str`, `delta: int`).
- `Observation`: Must inherit `done: bool` and `reward: Optional[float]`. Contains state info visible to the agent.
- `State`: Must inherit `episode_id` and `step_count`. Contains total truth.

## 3. The 3 Difficulty Levels & Trajectory Grading
The environment must support 3 tasks: Easy, Medium, Hard. 
Grading is deterministic and trajectory-based (not just a 1.0 at the end).
- Give positive fractional rewards (+0.1) for actions that move the state closer to resolution.
- Give negative fractional rewards (-0.1 to -0.5) for destructive actions or infinite loops.
- The total accumulated reward across the episode must naturally sum to a value clamped between 0.0 and 1.0.

## 4. Strict Hardware Limits
The Docker container will run on 2 vCPU and 8GB RAM. 
Do NOT spin up actual external VMs or heavy databases. The entire CloudOps cluster must be simulated in memory using lightweight Python dictionaries and state machines.

## 5. Mandatory Logging Format for inference.py
The Phase 1 automated grader reads stdout. The inference script MUST output exactly this format:
`[START] task=<task_name> env=<benchmark> model=<model_name>`
`[STEP] step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>`
`[END] success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...,rn>`
*Note: boolean values must be lowercase true/false. Rewards formatted to 2 decimal places.*