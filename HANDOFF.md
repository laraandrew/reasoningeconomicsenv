# HANDOFF

## What We Are Building

We are building `ReasoningEconomicsEnv`, a reinforcement learning environment for learning
how to allocate reasoning compute under a fixed budget.

The core idea:

- an episode is a sequence of math questions
- the agent does not solve the math directly
- instead, the agent decides how many reasoning tokens to spend on each question
- the environment rewards correctness, but penalizes wasted compute

This makes the project a resource-allocation RL problem rather than a standard QA model.

## Why This Project Matters

Reasoning models increasingly trade extra internal tokens for better answers. That creates a
real optimization problem:

- when should the system spend heavily?
- when should it conserve budget?
- how should early decisions affect later questions in the same episode?

This repo exists to turn that tradeoff into a clean environment that can be:

- evaluated offline
- trained against with PPO
- served through FastAPI / OpenEnv
- explored by humans from the CLI

## Current Phase

We are in the `polish-and-productize` phase.

The environment itself is already functional. The current work is about making it easier to
understand, demonstrate, evaluate, and ship.

Right now the project is no longer just a raw environment prototype. It is becoming a usable
research artifact with:

- stable offline behavior
- reproducible baselines
- a serving story
- a terminal-based onboarding story

## What Is Working Today

### Core Environment

- `reasonbudget_gym/env/reason_budget_env.py` implements the main RL loop
- `reset()` starts an episode and returns the first observation
- `step(token_allocation)` applies an action, calls the solver, computes reward, and advances the episode

### Offline-Safe Data Path

- `reasonbudget_gym/data/response_cache.json` provides cached solver responses
- `reasonbudget_gym/data/embeddings.npy` provides cached MiniLM embeddings
- `EpisodeSampler` uses bundled deterministic questions when running against the cached solver

This is important because it keeps demos, tests, and onboarding stable even without external services.

### Evaluation and Baselines

- baseline agents exist for `uniform`, `greedy_max`, `oracle`, and `bandit`
- evaluation code lives in `reasonbudget_gym/eval/evaluate.py`
- evaluation plots are already generated in `docs/`

Current measured numbers from the checked-in eval output:

| Agent | Mean Accuracy | Mean Reward | Budget Used |
|---|---:|---:|---:|
| `uniform` | 0.780 | 7.620 | 100.0% |
| `greedy_max` | 0.840 | 4.163 | 100.0% |
| `oracle` | 0.728 | 6.933 | 98.3% |
| `bandit` | 0.744 | 6.526 | 98.8% |

### Training

- PPO training exists in `reasonbudget_gym/training/ppo_train.py`
- smoke training has already been run successfully in local testing
- the policy network lives in `reasonbudget_gym/policy/allocation_policy.py`

### Serving

- FastAPI/OpenEnv app exists in `reasonbudget_gym/server/app.py`
- `/health`, `/info`, `/reset`, and `/step` are implemented
- a landing page was added for `/`
- Docker build exists and is tuned for serving, not full training

### Quality / Verification

- CI exists under `.github/workflows/ci.yml`
- the existing environment and reward tests pass

## In-Flight Local Work

There is currently an uncommitted terminal-learning layer in the workspace:

- `reasonbudget_gym/cli.py`
- `scripts/rl-lab.sh`
- `scripts/rl-overview.sh`
- `scripts/rl-demo.sh`
- `scripts/rl-server.sh`
- `reasonbudget_gym/tests/test_cli.py`
- updates to `README.md`
- updates to `pyproject.toml`

This CLI layer turns the repo into an interactive lab, not just a library. It provides:

- an interactive menu
- guided episode walkthroughs
- baseline comparison from the terminal
- one-command smoke training
- one-command server launch

This work has already been smoke-tested locally and the CLI-specific tests pass.

## Best Mental Model For New Developers

Think of the project as four layers:

1. `Environment`
   The RL world, state transitions, reward, and episode structure.

2. `Solver`
   The mechanism that turns a question plus a token budget into an answer and metadata.

3. `Agents`
   Baselines or learned policies that choose the token allocation.

4. `Interfaces`
   CLI, evaluation scripts, tests, FastAPI server, Docker, and deployment surface area.

If you understand those four layers, the repo becomes much easier to navigate.

## Key Files To Read First

- `README.md`
- `reasonbudget_gym/env/reason_budget_env.py`
- `reasonbudget_gym/env/episode_sampler.py`
- `reasonbudget_gym/env/reward.py`
- `reasonbudget_gym/solver/cached_solver.py`
- `reasonbudget_gym/eval/evaluate.py`
- `reasonbudget_gym/training/ppo_train.py`
- `reasonbudget_gym/server/app.py`

If you are touching onboarding or demos, also read:

- `reasonbudget_gym/cli.py`
- `scripts/rl-lab.sh`

## Immediate Next Steps

These are the highest-value next moves:

1. Consolidate docs into a single strong `README.md`
2. Commit the CLI onboarding layer
3. Merge everything cleanly onto `main`
4. Remove stale branches and leave the repo in a single obvious state
5. Make sure GitHub reflects the current working product, not just the original scaffold

## What Still Needs To Be Built

### Short Term

- clearer README structure for first-time developers
- one obvious happy path for install, run, evaluate, and train
- consolidation of branch history and repo cleanup
- documentation of the current offline/demo assumptions

### Medium Term

- stronger experiment tracking for PPO runs
- trained-policy evaluation alongside baselines
- better explanation of reward design and why reward differs from accuracy
- optional human-play mode where a user allocates budget manually in the CLI

### Longer Term

- live solver support with proper secrets management
- more realistic datasets and difficulty signals
- comparison against stronger learned policies
- clearer benchmark framing for competition/demo submissions

## Risks / Things To Be Careful About

- Do not remove `reasonbudget_gym/data/response_cache.json` or `reasonbudget_gym/data/embeddings.npy`
  unless the offline story is intentionally being redesigned.
- The Docker image should stay lean for serving.
- If live solver support is enabled later, secrets should live in deployment settings, not in code.
- Reward design is delicate. Small changes can alter agent behavior a lot, so test carefully.

## Good First Commands

```bash
python -m reasonbudget_gym.eval.evaluate --n_episodes 10 --seed 42 --output eval_results.json
.venv/bin/python -m pytest reasonbudget_gym/tests -v
python -m reasonbudget_gym.cli overview
python -m reasonbudget_gym.cli episode --agent uniform --pause
```

## Bottom Line

The hard part of the project is no longer “can we make an RL environment at all?”

We already have that.

The current challenge is turning it into a polished, legible, reproducible project that:

- teaches itself quickly
- runs reliably offline
- exposes a clean API
- supports training and evaluation
- is easy for new contributors to extend
