from __future__ import annotations

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

"""FastAPI ASGI application: Hugging Face Spaces + OpenEnv HTTP API."""

from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(_PROJECT_ROOT / ".env")
load_dotenv()

import json
import logging
import os

logging.basicConfig(level=logging.INFO)

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from models import Action, EnvironmentState, Observation, RCAReport, ServiceMetrics
from server.environment import RCAEnvironment, _metrics_row_to_model
from server.grader import grade
from server.llm import is_llm_configured

logger = logging.getLogger(__name__)

SCENARIOS: dict[str, dict] = {}
sessions: dict[str, RCAEnvironment] = {}


def _load_all_scenarios() -> None:
    global SCENARIOS
    SCENARIOS.clear()
    base = _PROJECT_ROOT / "scenarios"
    for key, name in (
        ("easy", "easy.json"),
        ("medium", "medium.json"),
        ("hard", "hard.json"),
        ("data_breach", "data_breach.json"),
        ("ddos", "ddos.json"),
    ):
        with (base / name).open(encoding="utf-8") as f:
            SCENARIOS[key] = json.load(f)


def _service_metrics_from_scenario(scenario: dict) -> dict[str, ServiceMetrics]:
    out: dict[str, ServiceMetrics] = {}
    for name, data in scenario.get("service_metrics", {}).items():
        out[name] = _metrics_row_to_model(name, data)
    return out


def _environment_state_for_grader(
    scenario: dict,
    report: RCAReport,
    queries_used: int,
) -> EnvironmentState:
    max_q = int(scenario.get("max_queries", 25))
    return EnvironmentState(
        scenario_id=scenario["scenario_id"],
        difficulty=scenario["difficulty"],
        alert=scenario["alert"],
        service_metrics=_service_metrics_from_scenario(scenario),
        queries_remaining=max(0, max_q - queries_used),
        max_queries=max_q,
        hypotheses=[],
        rca_submitted=True,
        submitted_report=report,
        current_step=0,
        episode_reward=0.0,
    )


app = FastAPI(title="RCAAgent-Env", version="2.0.0")

static_dir = _PROJECT_ROOT / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.on_event("startup")
def startup_event() -> None:
    _load_all_scenarios()
    if not is_llm_configured():
        logger.warning(
            "LLM not configured: set HF_TOKEN (and API_BASE_URL / MODEL_NAME) for baseline, "
            "grader report_quality, and inference.py."
        )
    else:
        logger.info("LLM client configured (HF_TOKEN set).")
    logger.info("RCAAgent-Env ready (scenarios=%s)", list(SCENARIOS.keys()))


@app.get("/")
def root():
    return {"status": "ok"}


class TaskMeta(BaseModel):
    id: str
    name: str
    difficulty: str
    max_steps: int
    optimal_steps: int


class TasksResponse(BaseModel):
    tasks: list[TaskMeta]
    action_schema: dict


class GraderRequest(BaseModel):
    difficulty: str
    report: RCAReport
    queries_used: int | None = Field(default=None)


@app.get("/tasks", response_model=TasksResponse)
def list_tasks() -> TasksResponse:
    out: list[TaskMeta] = []
    for diff in ("easy", "medium", "hard", "data_breach", "ddos"):
        sc = SCENARIOS[diff]
        gt = sc.get("ground_truth", {})
        out.append(
            TaskMeta(
                id=sc["scenario_id"],
                name=f"RCA {sc['scenario_id']}",
                difficulty=sc["difficulty"],
                max_steps=int(sc.get("max_queries", 25)),
                optimal_steps=int(gt.get("optimal_queries", 0)),
            )
        )
    return TasksResponse(tasks=out, action_schema=Action.model_json_schema())


@app.post("/reset/{difficulty}", response_model=EnvironmentState)
def reset_session(difficulty: str) -> EnvironmentState:
    d = difficulty.lower()
    if d not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown difficulty: {difficulty}")
    env = RCAEnvironment(d)
    sessions[d] = env
    return env.reset()


def _get_session(difficulty: str) -> RCAEnvironment:
    d = difficulty.lower()
    env = sessions.get(d)
    if env is None:
        raise HTTPException(
            status_code=404,
            detail=f"No session for {difficulty}; call POST /reset/{difficulty} first",
        )
    return env


@app.post("/step/{difficulty}", response_model=Observation)
def take_step(difficulty: str, body: Action) -> Observation:
    env = _get_session(difficulty)
    return env.step(body)


@app.get("/state/{difficulty}", response_model=EnvironmentState)
def get_state(difficulty: str) -> EnvironmentState:
    env = _get_session(difficulty)
    return env.state()


def _run_grade(body: GraderRequest) -> dict:
    d = body.difficulty.lower()
    if d not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown difficulty: {body.difficulty}")
    scenario = SCENARIOS[d]
    qu = body.queries_used if body.queries_used is not None else 0
    state = _environment_state_for_grader(scenario, body.report, qu)
    return grade(body.report, state, scenario)


@app.post("/grader")
def post_grader(body: GraderRequest) -> dict:
    return _run_grade(body)


@app.get("/baseline")
async def get_baseline(
    difficulty: str = Query(..., description="Task difficulty: easy, medium, or hard"),
) -> dict:
    from baseline.agent import run_baseline

    d = difficulty.lower()
    if d not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown difficulty: {difficulty}")
    return await asyncio.to_thread(run_baseline, d)


class BaselineBody(BaseModel):
    difficulty: str = Field(description="easy, medium, or hard")


class CustomScenarioRequest(BaseModel):
    data: dict = Field(description="Custom scenario JSON payload")


@app.post("/baseline")
async def post_baseline(body: BaselineBody) -> dict:
    from baseline.agent import run_baseline

    d = body.difficulty.lower()
    if d not in SCENARIOS:
        raise HTTPException(status_code=404, detail=f"Unknown difficulty: {body.difficulty}")
    return await asyncio.to_thread(run_baseline, d)


@app.post("/api/investigate/custom")
async def post_custom_investigation(body: CustomScenarioRequest) -> dict:
    from baseline.agent import run_baseline

    if not isinstance(body.data, dict) or not body.data:
        raise HTTPException(status_code=400, detail="Custom scenario data must be a non-empty JSON object")
    return await asyncio.to_thread(run_baseline, "custom", body.data)