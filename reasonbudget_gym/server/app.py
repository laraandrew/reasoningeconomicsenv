"""
OpenEnv-compatible FastAPI server for ReasonBudgetEnv.
Entry point: reasonbudget_gym.server.app:app
"""
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ..env.config import EnvConfig
from ..env.models import Observation
from ..env.reason_budget_env import ReasonBudgetEnv


class ResetRequest(BaseModel):
    seed: Optional[int] = None


class StepRequest(BaseModel):
    token_allocation: int


class ObsResponse(BaseModel):
    question_embedding: List[float]
    remaining_budget: int
    questions_remaining: int
    budget_per_remaining: float
    accuracy_so_far: float
    history: List[dict]
    done: bool
    episode_id: Optional[str] = None


class StepResponse(BaseModel):
    observation: ObsResponse
    reward: float
    done: bool
    info: Dict[str, Any]


def _to_obs_response(obs: Observation) -> ObsResponse:
    return ObsResponse(
        question_embedding=obs.question_embedding,
        remaining_budget=obs.remaining_budget,
        questions_remaining=obs.questions_remaining,
        budget_per_remaining=obs.budget_per_remaining,
        accuracy_so_far=obs.accuracy_so_far,
        history=[
            {"tokens_allocated": s.tokens_allocated,
             "tokens_used": s.tokens_used,
             "was_correct": s.was_correct}
            for s in obs.history
        ],
        done=obs.done,
        episode_id=obs.episode_id,
    )


def _landing_page() -> str:
    return """<!DOCTYPE html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>ReasoningEconomicsEnv</title>
    <style>
      :root {
        color-scheme: light;
        --bg: #f6f4ec;
        --card: #fffdf6;
        --ink: #182022;
        --muted: #536067;
        --accent: #0e7c66;
        --border: #d8d1c0;
      }
      body {
        margin: 0;
        font-family: "Iowan Old Style", "Palatino Linotype", serif;
        background:
          radial-gradient(circle at top left, rgba(14, 124, 102, 0.16), transparent 30%),
          linear-gradient(180deg, #f8f6ef 0%, var(--bg) 100%);
        color: var(--ink);
      }
      main {
        max-width: 840px;
        margin: 0 auto;
        padding: 48px 24px 64px;
      }
      .eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.12em;
        font-size: 0.78rem;
        color: var(--accent);
        margin-bottom: 12px;
      }
      h1 {
        font-size: clamp(2.2rem, 6vw, 4.2rem);
        line-height: 0.95;
        margin: 0 0 18px;
      }
      p {
        font-size: 1.08rem;
        line-height: 1.65;
        color: var(--muted);
        margin: 0 0 18px;
      }
      .card {
        margin-top: 32px;
        background: var(--card);
        border: 1px solid var(--border);
        border-radius: 18px;
        padding: 24px;
        box-shadow: 0 14px 50px rgba(24, 32, 34, 0.08);
      }
      .links {
        display: flex;
        flex-wrap: wrap;
        gap: 12px;
        margin: 24px 0 12px;
      }
      a {
        color: inherit;
      }
      .button {
        display: inline-block;
        text-decoration: none;
        border-radius: 999px;
        padding: 12px 18px;
        border: 1px solid var(--border);
        background: white;
        font-weight: 600;
      }
      .button.primary {
        background: var(--accent);
        border-color: var(--accent);
        color: white;
      }
      ul {
        margin: 18px 0 0;
        padding-left: 20px;
        color: var(--muted);
      }
      code {
        font-family: "SFMono-Regular", "Menlo", monospace;
        font-size: 0.95em;
      }
    </style>
  </head>
  <body>
    <main>
      <div class="eyebrow">AgentX–AgentBeats / OpenEnv</div>
      <h1>ReasoningEconomicsEnv</h1>
      <p>
        A reinforcement learning environment for allocating reasoning tokens across
        multi-question episodes under a fixed compute budget.
      </p>
      <p>
        This Space serves the environment as an API-first FastAPI app. Use the links
        below to inspect the schema, check runtime health, or query environment metadata.
      </p>

      <div class="links">
        <a class="button primary" href="/docs">Open API Docs</a>
        <a class="button" href="/health">Health Check</a>
        <a class="button" href="/info">Environment Info</a>
      </div>

      <section class="card">
        <p><strong>Core endpoints</strong></p>
        <ul>
          <li><code>GET /health</code> returns service status.</li>
          <li><code>GET /info</code> returns observation/action-space metadata.</li>
          <li><code>POST /reset</code> starts a fresh episode.</li>
          <li><code>POST /step</code> advances the environment by one allocation decision.</li>
        </ul>
      </section>
    </main>
  </body>
</html>
"""


def create_fastapi_app() -> FastAPI:
    app = FastAPI(title="ReasoningEconomicsEnv", version="0.1.0")
    config = EnvConfig()
    env = ReasonBudgetEnv(config)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _landing_page()

    @app.get("/health")
    def health():
        return {"status": "ok", "env": "ReasonBudgetEnv", "version": "0.1.0"}

    @app.get("/info")
    def info():
        return {
            "name": "ReasoningEconomicsEnv",
            "observation_dim": env.observation_dim,
            "action_space": {"type": "integer", "min": config.min_tokens, "max": config.max_tokens},
            "total_budget": config.total_budget,
            "questions_per_episode": config.questions_per_episode,
        }

    @app.post("/reset", response_model=ObsResponse)
    def reset(req: ResetRequest):
        if req.seed is not None:
            env.config.seed = req.seed
            env.sampler.rng.seed(req.seed)
        return _to_obs_response(env.reset())

    @app.post("/step", response_model=StepResponse)
    def step(req: StepRequest):
        try:
            result = env.step(req.token_allocation)
        except RuntimeError as e:
            raise HTTPException(status_code=400, detail=str(e))
        return StepResponse(
            observation=_to_obs_response(result.observation),
            reward=result.reward,
            done=result.done,
            info=result.info,
        )

    return app


# OpenEnv looks for `app` at module level
app = create_fastapi_app()
# backwards-compat alias
create_app = create_fastapi_app
