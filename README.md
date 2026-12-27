# Level Up: Dynamic Difficulty-Reward Balancing
A research about learning optimization on the AI Super Mario Bros. Framework.

## Abstract

Difficulty adjustment is a core design decision in games and education alike. The video game industry has studied how to balance difficulty to maintain player engagement for decades, leading to a specialized field focused on automatic adjustment: Dynamic Difficulty Adjustment (DDA). Although DDA is extensively studied in games, it originated in cognitive science as Csikszentmihalyi's flow theory (1970). However, the transition from flow theory to DDA has lost both applicability to other contexts (such as education) and explicit consideration of factors beyond difficulty that are equally relevant to dynamic adjustment.

This project reconceptualizes DDA as an abstract learning problem grounded in flow theory, proposing it as a new paradigm for AI-supported educational systems. Specifically, we present a Dynamic Difficulty-Reward Balancing (DDRB) pipeline that encourages flow-theoretic conditions and extends automatic adjustment to consider both task challenge and environmental economy. By doing so, the dynamic balancing system implicitly addresses more complex aspects of frustration and boredom, moving beyond binary task feasibility to evaluate whether a task is worthwhile in the learner's context.

As an initial experiment, we use the Super Mario Bros framework (a widely studied computational benchmark) reframing it not as an engaging game but as a learning task with an optimal learning curve. Rather than training from human gameplay, which would be prohibitively ambitious, we leverage the extensive literature on SMB agents to train and test our model. Our core hypothesis is that DDRB improves agent robustness and convergence compared to existing methods. We additionally hypothesize that agent behaviour provides sufficient diversity to correlate with human learning experience.

See [WorkingPaper.md](./WorkingPaper.md) for the research paper.

# DDRB Lab

DDRB Lab is a research workspace for Super Mario Bros. procedural content generation, level evaluation, and reinforcement learning. The repository combines a FastAPI-based world-generation service with a custom Gymnasium-style Mario environment for training, benchmarking, and human play.

## What this repository contains

- `world_generation/`: Map-Elites style level generation, evaluation functions, diversity analysis, and the HTTP API.
- `mario_rl_env/`: A pure-Python Mario environment with built-in heuristic and trainable agents.
- `Super_Mario_Brothers_Maps/`: Source maps, processed maps, annotated paths, and generated output sets.
- `main.py`: End-to-end example that requests levels from the API and runs an agent on them.
- `PLAYME.md`: Quick start for launching the human-play mode.

## Quick start

Create a virtual environment and install the root dependencies.

### PowerShell

```powershell
python -m venv .venv
& .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Bash

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Main workflows

For the complete copy-pasteable experiment matrix, see [docs/EXPERIMENTS.md](./docs/EXPERIMENTS.md).

### Mario physics and controls

The custom environment defaults to the `nes` physics profile. Pass
`physics_profile="legacy"` to `MarioEnv` or `GameState` to reproduce the
previous movement constants and jump-buffer/coyote-time behavior. The default
eight discrete action indices remain unchanged; pass `action_set="extended"`
to enable left+run, left+run+jump, run-only, run+jump, and down actions.

NES-profile jumps are edge-triggered: a discrete agent must emit a non-jump
action for at least one frame before it can jump again. Holding jump across a
landing does not initiate another jump. A held low-speed jump reaches at least
four tiles; counter-steering from full run speed takes about six frames to
cancel horizontal momentum before accelerating in the new direction.

### 1. Start the world-generation API

The root `main.py` workflow expects the API to be running on `http://127.0.0.1:8000`.

```bash
uvicorn world_generation.API:app --reload --host 0.0.0.0 --port 8000
```

You can also start it with Docker Compose:

```bash
docker compose up --build world-gen-api
```

Container versioning and editability:

- Set `WORLD_GEN_API_VERSION` in `.env` to control the local image tag used by Compose.
- The `world_generation/` folder is bind-mounted into `/app/world_generation`, so code edits on the host are reflected in the running container.
- The API runs with `--reload` in Compose for live-reload behavior during development.

Core endpoints:

- `GET /`: health check plus available functions and variety domains
- `POST /instances`: create a generation instance
- `GET /instances`: list active instances
- `GET /instances/{instance_id}`: inspect one instance
- `POST /instances/{instance_id}/generate_mapping`: populate a search batch
- `POST /instances/{instance_id}/pool_manager`: fetch a level tilemap for an agent
- `POST /str_to_tilemap`: convert a serialized level string into a tilemap
- `POST /performance/history`: append agent history for the performance model
- `POST /performance/train`: train the performance predictor
- `POST /performance/predict`: score a level with the performance model
- `POST /instances/{instance_id}/generate_mapping/jobs`: start an asynchronous generation job
- `POST /instances/{instance_id}/pool_manager/jobs`: start an asynchronous pool request
- `GET /jobs/{job_id}`: inspect job status
- `GET /jobs/{job_id}/result`: retrieve a completed job result
- `GET /instances/{instance_id}/dead_letters`: inspect failed queued work

### 2. Run the integrated generation plus agent pipeline

With the API running, execute the root runner:

```bash
python main.py --agent smart_heuristic --episodes 50 --batch-size 10
```

What `main.py` does:

1. Waits for the API.
2. Creates a `Performance` generation instance.
3. Generates level mappings.
4. Pulls levels from `pool_manager`.
5. Runs the selected agent in `mario_rl_env`.
6. Prints a report with run metrics and level-diversity summaries.

Supported agent names for `main.py`:

- Heuristic agents: `random`, `right`, `right_jump`, `smart_heuristic`
- Trainable agents: `tabular_q`, `linear_sarsa_fa`, `torch_dqn`, `cnn_ddqn_dueling`

Notes for trainable agents:

- `tabular_q` uses the exposed Q-learning hyperparameters. It requires `features_layers` observations, which it reduces to a compact discrete state; the runner switches to them automatically.
- `torch_dqn` is a PyTorch DDQN agent and is only registered when the PyTorch stack is installed successfully.
- `cnn_ddqn_dueling` is the same DDQN agent with a dueling head (separate `V(s)` and `A(s,a)` streams). It accepts the same hyperparameters.
- `linear_sarsa_fa` is on-policy SARSA(λ) with one readable weight per named feature and action. It runs on the CPU and requires `features_layers` observations; the runner switches to them automatically.
- `torch_dqn` and `cnn_ddqn_dueling` require image observations; the runner automatically switches them to `rgb` mode when needed.
- Existing checkpoint files are resumed automatically when passed through `--checkpoint-path` in `main.py` or `--save-agent` in `run_agent.py`.

Useful options:

- `--agent`: agent name to run
- `--episodes`: number of episodes
- `--batch-size`: number of levels requested/retried per cache batch; environments and levels are refreshed once per episode
- `--render`: render every episode
- `--render-last`: render only the last episode in each batch
- `--checkpoint-path`: resume a trainable agent from disk
- `--report-file`: save the final report as JSON
- `--skip-self-tests`: skip agent-load and checkpoint persistence checks
- `--mode`: choose `training`, `testing`, `validation`, or `inference`
- `--case-id`: group related runs for experiment comparisons
- `--quiet`: reduce custom logging output
- `--no-color`: disable ANSI colors in logs

### 2a. Compare procedural and fixed-domain training

The procedural `main.py` workflow uses a shared benchmark protocol for its
custom-simulator training runs. The benchmark uses the repository's fixed
levels under `Super_Mario_Brothers_Maps/Domains` with the local Mario engine.
Install the project dependencies with Python 3.13:

```bash
python -m pip install -r requirements.txt
```

No external Mario emulator or ROM is required. The `train-classic` benchmark
command name is retained for compatibility; its stages now load fixed domain
maps in the local engine.

Train the procedural baseline using the existing API workflow:

```bash
python main.py --agent torch_dqn --episodes 500 --batch-size 10 --seed 0 \
  --checkpoint-path checkpoints/benchmark-procedural-v1.pt \
  --report-file procedural_training.json
```

Train a fresh model on rotating fixed-domain stages:

```bash
python -m mario_rl_env.benchmark train-classic \
  --stages 1-1 1-2 2-1 4-2 --episodes 500 --batch-size 10 \
  --checkpoint checkpoints/benchmark-classic-v1.pt
```

Evaluate both models on the same fixed-domain stages and episode seeds:

```bash
python -m mario_rl_env.benchmark compare \
  --model procedural=checkpoints/benchmark-procedural-v1.pt \
  --training-env procedural=procedural_custom_simulator \
  --model classic=checkpoints/benchmark-classic-v1.pt \
  --training-env classic=local_mario_engine \
  --stages 1-1 1-2 2-1 4-2 --episodes 5 \
  --report benchmark/classic_comparison.json
```

The comparison command accepts `torch_dqn`, `cnn_ddqn_dueling`, `linear_sarsa_fa` and `tabular_q` checkpoints
(each evaluated on the observations it was trained with) with the protocol's eight-action output layer. The evaluation JSON records
training-environment labels, library versions, seeds, per-stage
episodes, rewards, win/death rates, and progress. It also aggregates results
by training environment and includes pairwise mean-reward, progress, and win-rate
differences. Procedural training reports record hashes of generated levels;
fixed-domain training reports record the map used for each episode.

Each benchmark command also writes validated episode records to
`checkpoints/experiments.sqlite3` by default; override this with
`--schema-store`. The root `main.py` runner writes its `--report-file` summary
from those persisted records and keeps the existing JSON report format.

### Structured experiment data

`mario_rl_env.schema` defines Pydantic v2 models for experiment runs, agent
snapshots, levels, per-episode performance, and trajectory-sidecar metadata.
Training runs write an initial snapshot, periodic snapshots every 500 episodes,
full checkpoint snapshots every 1,000 episodes, and a light cycle-end save
point when a run ends between full checkpoints. Episode records remain at
one-row-per-episode granularity in SQLite; trajectory steps are written
separately as `.jsonl.gz`.

The level representation stores integer tile IDs column-by-column. The
repository's tilemap/API convention is rows top-to-bottom, so conversion
methods explicitly translate between that convention and the representation's
default bottom-to-top column order. Generate JSON Schema documents with:

```python
from mario_rl_env.schema import export_json_schemas

export_json_schemas("schemas")
```

Human freeplay can opt in to SQLite logging and trajectory sidecars with
`--log-schema` and `--save-trajectories`. The root `requirements.txt` includes
the optional `rliable` evaluation metrics package.

Benchmark protocol conditions:

- The same eight action indices and corresponding controls, in the existing
  custom environment's order; one environment/emulator frame per action.
- A 500,000-step episode cap; completion and death are recorded as termination,
  while the cap is truncation.
- One reward function on both backends: +1 per newly reached tile of horizontal
  progress, +2 per coin, -0.01 per step, +100 for a stage win, and -15 for
  death. Native backend rewards are retained separately in step info.
- Progress is reported as horizontal tile widths advanced, with the first
  environment step as the zero point. Use the same `--seed` value in both
  training commands for reproducible initialization and episode resets.
- DQN receives RGB frames and applies its existing grayscale/84x84
  preprocessing in the local engine.

The benchmark runs the same local engine on fixed domain maps; the optional
procedural/OOD level set remains a separate evaluation input.

### 3. Run an agent on an existing map

To evaluate or train directly against a fixed map file, use the agent runner:

```bash
python -m mario_rl_env.run_agent Super_Mario_Brothers_Maps/generated_levels/Performance_opt=0.1.txt --agent right_jump --episodes 20
```

Built-in heuristic agents include:

- `random`
- `right`
- `right_jump`
- `smart_heuristic`

Trainable agents registered through `AGENT_MANAGER` in `mario_rl_env/ml_agents.py`:

- `tabular_q`: tabular Q-learning with `alpha`, `gamma`, `epsilon`, `epsilon_decay`, and `min_epsilon`, over the compact state of `mario_rl_env/tabular_features.py`. `run_agent` decays epsilon once per episode; `train-classic` uses `--learning-rate` and `--exploration-*`, decayed once per decision as for the other agents. `TabularQAgent.load(path).top_states()` lists its most visited states. The experiment lives in `tabular_q_experiment_workflow.ipynb`
- `linear_sarsa_fa`: true online SARSA(λ) over the binary features of `mario_rl_env/linear_features.py`. `run_agent` uses its default hyperparameters; set them with `train-classic` (`--learning-rate`, `--trace-decay`, `--exploration-*`). `LinearSarsaAgent.load(path).top_weights(action)` lists its strongest weights by name. The experiment lives in `linear_sarsa_fa_experiment_workflow.ipynb`
- `torch_dqn`: PyTorch DDQN with CNN-based pixel input, replay buffer, target network syncing, and checkpoint persistence for model weights plus exploration state
- `cnn_ddqn_dueling`: `torch_dqn` with a dueling network head; checkpoints record which agent wrote them. The experiment lives in `cnn_ddqn_dueling_experiment_workflow.ipynb`

The four `*_experiment_workflow.ipynb` notebooks share `mario_rl_env/experiments.py`. Edit the episode budget, seed, parallelism, hyperparameters and email reports there; each notebook only sets its agent, its range of combinations, whether to train and, optionally, `episodes_per_set`. Email credentials are read from the environment (`SMTP_USER`, `SMTP_PASSWORD`; `EMAIL_ENABLED=false` turns the reports off).

Example training commands:

```bash
python -m mario_rl_env.run_agent Super_Mario_Brothers_Maps/generated_levels/Performance_opt=0.1.txt --agent tabular_q --episodes 200 --history-file checkpoints/tabular_q_history.json --save-agent checkpoints/tabular_q.pt

python -m mario_rl_env.run_agent Super_Mario_Brothers_Maps/generated_levels/Performance_opt=0.1.txt --agent torch_dqn --episodes 200 --obs rgb --history-file checkpoints/agent_performance_history.json --save-agent checkpoints/performance_transformer.pt
```

Checkpoint behavior:

- `--save-agent FILE` writes the trained agent checkpoint.
- If `FILE` already exists, training resumes from it.
- For `torch_dqn` and `cnn_ddqn_dueling`, the checkpoint restores network weights, exploration rate, current step, and initialization parameters. `linear_sarsa_fa` restores the same with its feature weights, and refuses weights trained on a different feature set. `tabular_q` restores its Q-table and visit counts, and refuses tables built on a different state encoding, including pickle checkpoints from earlier versions.

Useful options:

- `--obs features|features_layers|tiles|rgb`
- `--render`
- `--render-last`
- `--save-csv`
- `--save-replay`
- `--history-file`
- `--save-agent`
- `--alpha`
- `--gamma`
- `--epsilon`
- `--epsilon-decay`
- `--min-epsilon`
- `--analyse replay.json`

### 4. Play as a human

Without arguments a selector opens with the levels registered in `Super_Mario_Brothers_Maps/Domains/domains_manifest.json`. Press `I` there to start the infinite run instead (it needs the API running). Levels can also be chosen from the command line and are played in order:

```bash
python mario_rl_env/run_human.py
python mario_rl_env/run_human.py --levels 1-1 4-2 gen_n-2_A
python mario_rl_env/run_human.py --domain underground
python mario_rl_env/run_human.py --list-levels
```

Clearing a level leads to the next one without spending a life. The clock starts at 300 s per selected level and stops while a menu is open.

Any other fixed map:

```bash
python mario_rl_env/run_human.py Super_Mario_Brothers_Maps/generated_levels/Performance_opt=0.1.txt
```

Infinite mode backed by the API:

```bash
python mario_rl_env/run_human.py --infinite --api-url http://127.0.0.1:8000
```

While the first worlds are generated, survival mode opens a warm-up arena. Kills raise a combo that brings more enemies and rewards; coins (+1 s) and mushrooms (+5 s) become extra time for the match. Nothing kills Mario there: a hit that would, or a fall, resets the combo and takes 10 s off the 60 s counter. Once the world is ready, press `Enter` to move on or keep collecting until the counter ends. If the counter ends first, Big Mario waits in a joke map until the world is ready. The maps are in `Super_Mario_Brothers_Maps/Warmup/` and the rules in `mario_rl_env/warmup.py`.

Each difficulty is generated from its own 5 original levels (`--examples-per-world`, 0 uses all of them in every world). They follow the order of the original game, from the first worlds (1-1 to 3-1) at alpha 0 to the last ones (6-1 to 8-1) at alpha 1, shown as 10 on screen, and neighbouring difficulties share most of their examples.

Red and blue pipes lead to an easier or harder world. The worlds behind them are prepared while you play, Mario keeps his power and counters, and the match clock stops during the trip. If the next world is still being generated, wait inside the pipe or press jump to come back out.

Every survival run is saved in `history/human_time_trial_ranking.json`, which holds one ranking per level selection, one per map file and one for infinite mode. Level selections rank by levels cleared, then distance into the next level, then time; the others by survival time. `history/` also keeps the metrics and replay of the last human run, and nothing else writes there.

Controls:

- `Left` / `A`: move left
- `Right` / `D`: move right
- `Z` / `Space`: jump
- `X` / `Shift`: run
- `R`: restart
- `Q` / `Esc`: quit

## Diversity analysis

The repository includes tile-pattern KL divergence utilities for comparing generated level distributions against a reference corpus.

```bash
python -m world_generation.tile_pattern_kl \
  --set-a Super_Mario_Brothers_Maps/Original \
  --set-b Super_Mario_Brothers_Maps/generated_levels/Performance \
  --window 2 2 \
  --stride 1 1
```

The command reports metrics such as:

- `kld_set_a_to_set_b`
- `kld_set_b_to_set_a`
- `kld_symmetric`
- `CoD`

Use this when you want to quantify how far generated levels drift from the original level distribution.

## Repository layout

```text
.
├── main.py
├── requirements.txt
├── docker-compose.yml
├── mario_rl_env/
│   ├── env.py
│   ├── ml_agents.py
│   ├── run_agent.py
│   ├── run_human.py
│   └── README.md
├── world_generation/
│   ├── API.py
│   ├── Map_Grammars_Elite.py
│   ├── Performance_Evaluation.py
│   ├── Variety_Domains.py
│   ├── tile_pattern_kl.py
│   └── instances/
├── Super_Mario_Brothers_Maps/
├── checkpoints/
└── history/
```

## Outputs and artifacts

- `checkpoints/`: saved trainable-agent checkpoints and training histories
- `history/`: human play only (ranking, metrics and replay of the last run)
- `world_generation/instances/`: persisted generation-instance state
- `results.json`: generated experiment output used by local analysis

## Extending the project

To add a new trainable agent, implement an `RLAgent` subclass and register it in `mario_rl_env.ml_agents.AGENT_MANAGER`. Once registered, it becomes available to `main.py` and `mario_rl_env/run_agent.py` by name.

The environment is Gymnasium-compatible, so you can also integrate external RL libraries directly against `mario_rl_env.env`.
