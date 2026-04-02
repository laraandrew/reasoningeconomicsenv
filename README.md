---
title: ReasoningEconomicsEnv
sdk: docker
app_port: 8000
tags:
  - openenv
  - reasoning-economic-env
  - rl
  - math
---

# ReasoningEconomicsEnv

ReasoningEconomicsEnv is a reinforcement learning environment for allocating reasoning
compute under a fixed budget.

The agent does not solve math directly. Instead, it learns a policy for deciding how many
reasoning tokens to spend on each question in a multi-question episode.

This repo is meant to be useful in three ways:

- as an RL research environment
- as an offline-safe demo with bundled cached data
- as an interactive terminal learning lab

Built on [Meta's OpenEnv framework](https://github.com/meta-pytorch/OpenEnv) for the
[AgentX-AgentBeats Competition](https://rdi.berkeley.edu/agentx-agentbeats) hosted by
Berkeley RDI.

## The Idea

Modern reasoning models can spend more internal tokens to improve answers. More reasoning can
help, but it also costs money and latency.

This project turns that tradeoff into a sequential decision problem:

- each episode contains multiple questions
- the total token budget is fixed
- spending too much early can hurt later questions
- the agent must trade off correctness against compute usage

That makes this a resource-allocation RL problem rather than a standard QA system.

## RL Mapping

| RL concept | In this repo |
|---|---|
| Observation | question embedding + remaining budget + questions remaining + running accuracy + history |
| Action | integer token allocation |
| Reward | correctness minus token cost plus efficiency bonus |
| Episode | 10 questions under one shared token budget |
| Policy | heuristic baseline or PPO-trained neural network |

## How One Episode Works

```text
Episode (10 questions, 4000 token budget)

1. Observe: current question embedding and budget state
2. Act: choose an integer token allocation from 50 to 800
3. Solve: run the solver with that token limit
4. Reward: correctness - cost + efficiency bonus
5. Repeat until questions run out or budget is exhausted
```

Default reward structure:

`R = correctness_term - beta * (tokens_used / total_budget) + gamma * (savings / total_budget)`

Default values:

- correct answer: `+1.0`
- wrong answer: `-0.1`
- cost penalty weight: `0.0002`
- efficiency bonus weight: `0.3`

## What Is In The Repo

```text
reasonbudget_gym/
  env/         config, sampler, reward, main environment
  solver/      cached and live solver backends
  baselines/   heuristic and contextual bandit agents
  policy/      PPO policy network
  training/    PPO training loop
  eval/        evaluation and plotting
  server/      FastAPI / OpenEnv app
  data/        bundled cache and embeddings
scripts/       shell launchers for the CLI and server
docs/          generated evaluation plots
```

Most important files:

- `reasonbudget_gym/env/reason_budget_env.py`
- `reasonbudget_gym/env/episode_sampler.py`
- `reasonbudget_gym/env/reward.py`
- `reasonbudget_gym/solver/cached_solver.py`
- `reasonbudget_gym/policy/allocation_policy.py`
- `reasonbudget_gym/training/ppo_train.py`
- `reasonbudget_gym/server/app.py`
- `HANDOFF.md`

## Quick Start

Install the package:

```bash
pip install -e .
```

If you want PPO training support too:

```bash
pip install -e ".[train]"
```

### Fastest Way To Explore The Project

Open the terminal lab:

```bash
./scripts/rl-lab.sh
```

Or directly:

```bash
python -m reasonbudget_gym.cli menu
```

Useful launcher scripts:

```bash
./scripts/rl-overview.sh
./scripts/rl-demo.sh uniform
./scripts/rl-server.sh 8000
```

### Fastest Way To Run The API

```bash
uvicorn reasonbudget_gym.server.app:app --port 8000
```

Then in another terminal:

```bash
python -c "
from reasonbudget_gym.client import ReasonBudgetClient
client = ReasonBudgetClient()
obs = client.reset()
result = client.step(200)
print(result.reward, result.done)
"
```

### Fastest Way To Compare Baselines

```bash
python -m reasonbudget_gym.eval.evaluate --n_episodes 50 --seed 42 --output eval_results.json
python -m reasonbudget_gym.eval.plots eval_results.json
```

### Fastest Way To Run A PPO Smoke Test

```bash
python -m reasonbudget_gym.cli train-smoke --episodes 100
```

## Terminal Lab

The repo includes a CLI designed to make the environment easier to understand from the
terminal.

Available commands:

```bash
python -m reasonbudget_gym.cli overview
python -m reasonbudget_gym.cli episode --agent uniform --pause
python -m reasonbudget_gym.cli baselines --episodes 10
python -m reasonbudget_gym.cli train-smoke --episodes 100
python -m reasonbudget_gym.cli serve --port 8000
python -m reasonbudget_gym.cli menu
```

What it gives you:

- an interactive menu for navigating the project
- guided episode walkthroughs that make the RL loop visible step by step
- baseline comparison tables with accuracy, reward, and budget usage
- one-command entry points for smoke training and local serving

## Environment Details

The main environment is `ReasonBudgetEnv`.

At reset time:

- internal episode state is cleared
- a fresh sequence of questions is sampled
- the first observation is returned

At each step:

- the action is clamped to the valid token range
- the solver is called with the selected budget
- the environment updates budget, history, and step index
- reward is computed
- the next observation is returned
- the episode ends when questions finish or the budget drops below the minimum step size

Observation fields:

| Field | Shape | Description |
|---|---|---|
| `question_embedding` | 384-dim | MiniLM sentence embedding for the current question |
| `remaining_budget` | int | tokens left in the episode |
| `questions_remaining` | int | number of questions left |
| `budget_per_remaining` | float | average available spend per remaining question |
| `accuracy_so_far` | float | running episode accuracy |
| `history` | list | prior `(allocated, used, correct)` records |

Action space:

- integer token allocation
- clamped to `[min_tokens, max_tokens]`
- additionally limited by remaining budget

Default config:

| Key | Value |
|---|---|
| `total_budget` | `4000` |
| `min_tokens` | `50` |
| `max_tokens` | `800` |
| `budget_tiers` | `[50, 100, 200, 400, 800]` |
| `questions_per_episode` | `10` |
| `embedding_dim` | `384` |
| `solver_type` | `cached` |

## Offline Data Story

The repo ships with a deterministic offline bundle so demos and tests can run without
external services.

Key files:

- `reasonbudget_gym/data/response_cache.json`
- `reasonbudget_gym/data/embeddings.npy`

This is what currently makes the project stable for:

- local demos
- CLI walkthroughs
- tests
- reproducible evaluation

If the live dataset or embedding model is unavailable, the code falls back gracefully rather
than hard failing.

To regenerate the synthetic cache:

```bash
python reasonbudget_gym/data/generate_synthetic_cache.py
```

## Baselines

Current checked-in baseline results from `eval_results.json` with `--n_episodes 50 --seed 42`:

| Agent | Mean Accuracy | Mean Reward | Budget Used |
|---|---:|---:|---:|
| `uniform` | 0.780 | 7.620 | 100.0% |
| `greedy_max` | 0.840 | 4.163 | 100.0% |
| `oracle` | 0.728 | 6.933 | 98.3% |
| `bandit` | 0.744 | 6.526 | 98.8% |

How to read them:

- `uniform` is the simple sanity-check baseline
- `greedy_max` spends aggressively and improves raw accuracy, but often hurts reward
- `oracle` gets difficulty information a real agent would not have, so it acts as a useful upper-bound heuristic
- `bandit` uses question embeddings to learn a lightweight contextual allocation rule

![Baseline comparison](docs/agent_comparison.png)

![Budget pacing](docs/budget_pacing.png)

## Training

PPO training lives in `reasonbudget_gym/training/ppo_train.py`.

Run a standard training job:

```bash
python -m reasonbudget_gym.training.ppo_train --n_episodes 500 --output_dir runs/ppo_run1
```

What the trainer does:

- collects rollout episodes from the current policy
- computes returns and GAE advantages
- updates the actor-critic network with PPO
- logs metrics and saves checkpoints

For a smaller run:

```bash
python -m reasonbudget_gym.cli train-smoke --episodes 100
```

## API And Serving

The project can be served as a FastAPI app compatible with OpenEnv expectations.

Main endpoints:

- `GET /`
- `GET /health`
- `GET /info`
- `POST /reset`
- `POST /step`

Run locally:

```bash
uvicorn reasonbudget_gym.server.app:app --port 8000
```

Or with the launcher:

```bash
./scripts/rl-server.sh 8000
```

## Testing

Run the test suite:

```bash
.venv/bin/python -m pytest reasonbudget_gym/tests -v
```

The current suite covers:

- config defaults and overrides
- reward behavior
- full-episode environment integration
- CLI smoke tests

## Docker And Hugging Face Spaces

Build and run locally:

```bash
docker build -t reasoning-economic-env .
docker run -p 8000:8000 reasoning-economic-env
curl http://localhost:8000/health
```

The Docker image is intentionally slim for serving, not full training.

## Development Notes

- keep `reasonbudget_gym/data/response_cache.json` and `reasonbudget_gym/data/embeddings.npy`
  unless the offline story is intentionally being redesigned
- keep the Docker image lean for serving
- if live solver support is enabled later, use deployment secrets rather than hard-coded credentials
- for internal contributor context and roadmap, see `HANDOFF.md`

## Related Work

- **[MAS-TTS](https://github.com/jincan333/MAS-TTS):** allocates reasoning across agents on
  one problem rather than across multiple questions for one agent
- **[AgentTTS](https://arxiv.org/abs/2508.00890):** test-time compute-optimal scaling across
  multi-stage complex tasks

## Citation

Part of the AgentX-AgentBeats Competition (Berkeley RDI, 2026). Built on
[OpenEnv](https://github.com/meta-pytorch/OpenEnv) by Meta/PyTorch.
