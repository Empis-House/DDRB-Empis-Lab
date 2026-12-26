"""Train on fixed SMB domain levels and compare checkpoints on the local engine."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import uuid
import numpy as np
from itertools import combinations, count
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .artifact_registry import ArtifactRegistry, DEFAULT_REGISTRY_PATH, ExecutionConfig
from .benchmark_protocol import (
    ACTION_MEANINGS,
    PROTOCOL_METADATA,
    make_classic_env,
    protocol_metadata,
)
from .constants import BENCHMARK_AGENTS, LINEAR_FA_AGENTS, REQUIRED_OBS_MODE, TABULAR_AGENTS

# Used when --learning-rate is not given: Adam step size for the DQN agents, fraction of the
# error corrected per step for the linear and tabular ones.
DEFAULT_LEARNING_RATE = {"linear_sarsa_fa": 0.05, "tabular_q": 0.1}
DQN_LEARNING_RATE = 0.00025

DEFAULT_STAGES = ("1-1", "1-2", "2-1", "4-2")


def _pairs(values: Iterable[str], argument: str) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    for value in values:
        label, separator, content = value.partition("=")
        if not separator or not label or not content:
            raise ValueError(f"{argument} entries must use LABEL=VALUE, got {value!r}")
        if label in pairs:
            raise ValueError(f"Duplicate {argument} label: {label}")
        pairs[label] = content
    return pairs


def _load_dqn_checkpoint(path: str):
    """Greedy agent from any train-classic checkpoint (the name predates linear_sarsa_fa)."""
    if str(path).strip().lower() in {"random", "random-floor", "random_floor"}:
        class RandomFloorAgent:
            def act(self, _observation):
                return int(np.random.randint(len(ACTION_MEANINGS)))

            def reset(self):
                return None
        return RandomFloorAgent()
    from .ml_agents import TORCH_AVAILABLE, load_benchmark_checkpoint

    if not TORCH_AVAILABLE:
        raise RuntimeError("Checkpoint benchmarking requires torch, torchvision, tensordict, and torchrl")
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    agent = load_benchmark_checkpoint(path)
    if agent.action_size != len(ACTION_MEANINGS):
        raise ValueError(
            f"Checkpoint has {agent.action_size} actions; benchmark protocol requires "
            f"{len(ACTION_MEANINGS)}. Train a fresh checkpoint with this protocol."
        )
    if hasattr(agent, "q_table"):
        agent.epsilon = agent.min_epsilon = 0.0
    else:
        agent.exploration_rate = 0.0
    return agent


def _runtime_metadata() -> dict:
    from importlib.metadata import version

    return {
        "python": platform.python_version(),
        "gymnasium": version("gymnasium"),
        "numpy": version("numpy"),
        "torch": version("torch"),
    }


def _summarize(records: List[dict]) -> dict:
    if not records:
        raise ValueError("Cannot summarize an empty evaluation")
    summary = {
        "episodes": len(records),
        "mean_reward": statistics.fmean(row["total_reward"] for row in records),
        "std_reward": statistics.pstdev(row["total_reward"] for row in records),
        "mean_progress_tiles": statistics.fmean(row["max_progress_tiles"] for row in records),
        "std_progress_tiles": statistics.pstdev(row["max_progress_tiles"] for row in records),
        "win_rate": statistics.fmean(float(row["won"]) for row in records),
        "death_rate": statistics.fmean(float(row["died"]) for row in records),
        # "steps" = agent decisions; with a frame skip one decision spans several engine frames.
        "mean_steps": statistics.fmean(row["steps"] for row in records),
    }
    if all("engine_frames" in row for row in records):
        summary["mean_engine_frames"] = statistics.fmean(row["engine_frames"] for row in records)
    return summary


_STEP_SEMANTICS = {
    "steps": "agent decisions (act() calls)",
    "engine_frames": "engine frames; episode limits, stuck detection and progress are counted in these",
}


def _reset_agent(agent) -> None:
    """Start a new episode for agents that keep per-episode state (e.g. a frame stack)."""
    reset = getattr(agent, "reset", None)
    if reset is not None:
        reset()


def _evaluate_checkpoint(
    *,
    checkpoint_path: str,
    training_environment: str,
    stages: Tuple[str, ...],
    procedural_levels: Tuple[str, ...] = (),
    episodes: int,
    seed: int,
    render: bool,
    agent_name: str,
    experiment_store=None,
) -> dict:
    from .schema.integration import (
        make_experiment_run, make_player_snapshot, record_episode,
    )

    agent = _load_dqn_checkpoint(checkpoint_path)
    # Evaluate with the frame skip the checkpoint was trained with.
    frame_skip = int(getattr(agent, "frame_skip", 1))
    env_kwargs = {"frame_skip": frame_skip} if frame_skip != 1 else {}
    # ... and with the observations it was trained on (rgb unless the agent says otherwise).
    obs_mode = getattr(agent, "OBS_MODE", "rgb")
    if obs_mode != "rgb":
        env_kwargs["obs_mode"] = obs_mode
    run_id = f"evaluation-{agent_name}-{uuid.uuid4()}"
    evaluation_stage = (
        "stage_1_classic_baseline"
        if training_environment == "local_mario_engine"
        else "stage_2_cross_origin"
    )
    active_snapshot = None
    total_env_steps = 0
    if experiment_store is not None:
        experiment_store.upsert_run(make_experiment_run(
            run_id=run_id,
            case_id=None,
            evaluation_stage=evaluation_stage,
            training_env_backend=training_environment,
            agent_init_seed=seed,
            env_seed=seed,
        ))
        active_snapshot = make_player_snapshot(
            agent,
            agent_name=agent_name,
            agent_id=f"{agent_name}:{training_environment}",
            source_environment=training_environment,
            episodes_completed=0,
            total_env_steps=int(getattr(agent, "curr_step", 0)),
            seed=seed,
            trigger="initial",
            parent_snapshot_id=None,
        )
        experiment_store.upsert_snapshot(active_snapshot)
    per_stage = {}
    all_records = []

    for stage_index, stage in enumerate(stages):
        env = make_classic_env(
            stage,
            render_mode="human" if render else None,
            seed=seed + stage_index * episodes,
            **env_kwargs,
        )
        stage_records = []
        try:
            for episode in range(episodes):
                episode_started = time.perf_counter()
                env_seed = seed + stage_index * episodes + episode
                observation, _ = env.reset(seed=env_seed)
                _reset_agent(agent)
                terminated = truncated = False
                total_reward = 0.0
                info = {}
                steps = 0
                while not (terminated or truncated):
                    action = agent.act(observation)
                    observation, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    steps += 1
                episode_info = info["episode"]
                record = {
                    "stage": stage,
                    "episode": episode + 1,
                    "total_reward": float(total_reward),
                    "steps": steps,
                    "engine_frames": int(episode_info.get("steps", steps)),
                    "max_progress_tiles": float(episode_info["max_progress_tiles"]),
                    "won": bool(episode_info["won"]),
                    "died": bool(episode_info["died"]),
                    "termination_reason": episode_info["termination_reason"],
                    "coins": int(episode_info["coins"]),
                }
                stage_records.append(record)
                all_records.append(record)
                if experiment_store is not None and active_snapshot is not None:
                    record_episode(
                        experiment_store,
                        run_id=run_id,
                        agent_name=agent_name,
                        evaluation_stage=evaluation_stage,
                        mode="testing",
                        split_role="test",
                        snapshot=active_snapshot,
                        env=env,
                        info=info.get("episode", info),
                        episode_index=total_env_steps,
                        total_env_steps_start=total_env_steps,
                        total_env_steps_end=total_env_steps + record["engine_frames"],
                        episodes_completed_end=len(all_records),
                        episode_seconds=time.perf_counter() - episode_started,
                        total_reward=total_reward,
                        steps=steps,
                        terminated=terminated,
                        truncated=truncated,
                        seed=env_seed,
                        batch_index=stage_index,
                    )
                total_env_steps += record["engine_frames"]
        finally:
            env.close()
        per_stage[stage] = {
            "metrics": _summarize(stage_records),
            "episodes": stage_records,
        }

    for level_index, level_path in enumerate(procedural_levels):
        from .benchmark_protocol import make_custom_env

        level = str(level_path)
        env = make_custom_env(
            level,
            render_mode="human" if render else None,
            seed=seed + level_index * episodes,
            **env_kwargs,
        )
        level_records = []
        try:
            for episode in range(episodes):
                env_seed = seed + level_index * episodes + episode
                observation, _ = env.reset(seed=env_seed)
                _reset_agent(agent)
                terminated = truncated = False
                total_reward = 0.0
                info = {}
                steps = 0
                while not (terminated or truncated):
                    action = agent.act(observation)
                    observation, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    steps += 1
                episode_info = info["episode"]
                record = {
                    "stage": f"procedural:{Path(level).stem}",
                    "episode": episode + 1,
                    "total_reward": float(total_reward),
                    "steps": steps,
                    "engine_frames": int(episode_info.get("steps", steps)),
                    "max_progress_tiles": float(episode_info["max_progress_tiles"]),
                    "won": bool(episode_info["won"]),
                    "died": bool(episode_info["died"]),
                    "termination_reason": episode_info["termination_reason"],
                    "coins": int(episode_info["coins"]),
                }
                level_records.append(record)
                all_records.append(record)
        finally:
            env.close()
        per_stage[f"procedural:{Path(level).stem}"] = {
            "metrics": _summarize(level_records),
            "episodes": level_records,
        }

    return {
        "training_environment": training_environment,
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "frame_skip": frame_skip,
        "step_semantics": _STEP_SEMANTICS,
        "overall": _summarize(all_records),
        "stages": per_stage,
    }


def compare_checkpoints(
    *,
    models: Dict[str, str],
    training_environments: Dict[str, str],
    stages: Tuple[str, ...] = DEFAULT_STAGES,
    procedural_levels: Tuple[str, ...] = (),
    episodes: int = 5,
    seed: int = 0,
    render: bool = False,
    experiment_store=None,
) -> dict:
    if set(models) != set(training_environments):
        missing_training = sorted(set(models) - set(training_environments))
        missing_models = sorted(set(training_environments) - set(models))
        raise ValueError(
            f"Each model needs a training-environment label. Missing metadata for "
            f"{missing_training}; metadata without a model: {missing_models}"
        )
    if not models:
        raise ValueError("At least one model checkpoint is required")
    if not stages or episodes <= 0:
        raise ValueError("At least one stage and a positive episode count are required")

    results = {
        label: _evaluate_checkpoint(
            checkpoint_path=path,
            training_environment=training_environments[label],
            stages=stages,
            procedural_levels=procedural_levels,
            episodes=episodes,
            seed=seed,
            render=render,
            agent_name=label,
            experiment_store=experiment_store,
        )
        for label, path in models.items()
    }
    episodes_by_training_environment: Dict[str, List[dict]] = {}
    for model_result in results.values():
        environment = model_result["training_environment"]
        episodes_by_training_environment.setdefault(environment, []).extend(
            episode
            for stage_result in model_result["stages"].values()
            for episode in stage_result["episodes"]
        )
    environment_summaries = {
        environment: _summarize(episodes)
        for environment, episodes in episodes_by_training_environment.items()
    }
    pairwise_differences = []
    for left, right in combinations(sorted(environment_summaries), 2):
        pairwise_differences.append({
            "training_environment_a": left,
            "training_environment_b": right,
            "mean_reward_b_minus_a": (
                environment_summaries[right]["mean_reward"]
                - environment_summaries[left]["mean_reward"]
            ),
            "mean_progress_tiles_b_minus_a": (
                environment_summaries[right]["mean_progress_tiles"]
                - environment_summaries[left]["mean_progress_tiles"]
            ),
            "win_rate_b_minus_a": (
                environment_summaries[right]["win_rate"]
                - environment_summaries[left]["win_rate"]
            ),
        })
    report = {
        "schema_version": 1,
        "kind": "classic_level_cross_environment_comparison",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": PROTOCOL_METADATA,
        "runtime": _runtime_metadata(),
        "evaluation": {
            "levels": [*list(stages), *(f"procedural:{Path(path).stem}" for path in procedural_levels)],
            "episodes_per_level": episodes,
            "seed": seed,
            "paired_seeds_across_models": True,
            "rendered": render,
        },
        "models": results,
        "training_environment_summaries": environment_summaries,
        "pairwise_differences": pairwise_differences,
        "limitations": [
            "All benchmark stages use fixed maps from Super_Mario_Brothers_Maps/Domains in the local Mario engine.",
            "Each checkpoint is evaluated with the frame_skip it was trained with (recorded per model); "
            "episode limits, stuck detection and progress are counted in engine frames either way.",
            "'steps' counts agent decisions; 'engine_frames' counts engine frames.",
            "This comparison supports train-classic agents ("
            + ", ".join(BENCHMARK_AGENTS)
            + ") with the shared eight actions; each one receives its own observation mode.",
        ],
    }
    try:
        rliable_scores = {}
        for label, model_result in results.items():
            values = [
                float(row["total_reward"])
                for stage_result in model_result["stages"].values()
                for row in stage_result["episodes"]
            ]
            rliable_scores[label] = np.asarray([values], dtype=np.float64)
        if rliable_scores:
            from .schema import compute_rliable_metrics
            report["rliable"] = compute_rliable_metrics(
                rliable_scores,
                num_bootstrap=200,
            )
    except ImportError:
        report["rliable"] = {
            "status": "unavailable",
            "reason": "install rliable from requirements.txt",
        }
    if experiment_store is not None:
        from .schema import two_stage_evaluation_report

        report["two_stage_evaluation"] = two_stage_evaluation_report(
            experiment_store,
            metric="progress_ratio",
            split_role="test",
        )
    return report


def _write_json(path: str, payload: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, allow_nan=False)


def _stage_for_training_episode(
    stages: Tuple[str, ...],
    episode_index: int,
    episodes_per_level_batch: int,
) -> str:
    return stages[(episode_index // episodes_per_level_batch) % len(stages)]


RESUME_FORMAT_VERSION = 1


def _resume_path(checkpoint: str) -> Path:
    """Rolling resume file next to the final checkpoint (never the final ``.pt`` itself)."""
    return Path(f"{checkpoint}.resume")


def _write_resume_state(path: Path, state: dict) -> None:
    """Atomically replace the resume file: write a temp file, flush it, then ``os.replace``."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        with tmp_path.open("wb") as file:
            torch.save(state, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _read_resume_state(path: Path) -> dict:
    import torch

    # Our own file holding NumPy/Python RNG states, so the weights-only loader cannot read it.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format_version") != RESUME_FORMAT_VERSION:
        raise ValueError(
            f"Resume file {path} has format version {state.get('format_version')!r}; "
            f"this code reads version {RESUME_FORMAT_VERSION}"
        )
    return state


def _hyperparameters_key(agent_name: str) -> str:
    """Name of the hyperparameter block in reports, resume files and the registry."""
    if agent_name in LINEAR_FA_AGENTS:
        return "sarsa_hyperparameters"
    return "tabular_hyperparameters" if agent_name in TABULAR_AGENTS else "dqn_hyperparameters"


def _check_resume_config(saved: dict, current: dict, path: Path) -> None:
    """Refuse to resume into a run whose agent, stages, seed, level batch or hyperparameters changed."""
    differences = []
    # Resume files written before the agent was recorded are all torch_dqn.
    saved_agent = saved.get("agent", "torch_dqn")
    if saved_agent != current["agent"]:
        differences.append(f"agent: saved {saved_agent!r}, requested {current['agent']!r}")
    for key in ("stages", "seed", "episodes_per_level_batch"):
        if saved.get(key) != current.get(key):
            differences.append(f"{key}: saved {saved.get(key)!r}, requested {current.get(key)!r}")
    hp_key = _hyperparameters_key(current["agent"])
    saved_hp = saved.get(hp_key, {})
    current_hp = current[hp_key]
    for key in sorted(set(saved_hp) | set(current_hp)):
        if saved_hp.get(key) != current_hp.get(key):
            differences.append(
                f"{hp_key}.{key}: saved {saved_hp.get(key)!r}, "
                f"requested {current_hp.get(key)!r}"
            )
    if differences:
        raise ValueError(
            f"Cannot resume from {path}: the run configuration changed ("
            + "; ".join(differences)
            + "). Re-run with the original settings, or remove the resume file to start over."
        )


def _episode_row(record: dict, episode_offset: int) -> dict:
    """The per-episode data the final report needs, small enough to keep in resume files."""
    episode_info = record["info"]["episode"]
    return {
        "episode": int(record.get("global_episode", episode_offset + record["episode"])),
        "level_id": episode_info["level_id"],
        "total_reward": float(record["total_reward"]),
        # decisions (act() calls); engine_frames is what the benchmark rules are counted in
        "steps": int(record["steps"]),
        "engine_frames": int(record.get("engine_frames", record["steps"])),
        "won": bool(episode_info["won"]),
        "died": bool(episode_info["died"]),
        "max_progress_tiles": float(episode_info["max_progress_tiles"]),
    }


def _train_classic(args: argparse.Namespace) -> None:
    if args.agent not in BENCHMARK_AGENTS:
        raise ValueError(
            f"Classic benchmark training supports --agent {', '.join(BENCHMARK_AGENTS)} only"
        )
    if not args.stages or args.episodes <= 0 or args.episodes_per_level_batch <= 0:
        raise ValueError("Stages, episodes, and episodes per level batch must be positive")
    is_linear = args.agent in LINEAR_FA_AGENTS
    is_tabular = args.agent in TABULAR_AGENTS
    learning_rate = (
        DEFAULT_LEARNING_RATE.get(args.agent, DQN_LEARNING_RATE)
        if args.learning_rate is None else args.learning_rate
    )
    if (
        learning_rate <= 0
        or not 0 <= args.gamma <= 1
        or not 0 <= args.exploration_rate <= 1
        or not 0 < args.exploration_decay <= 1
        or not 0 <= args.exploration_min <= 1
        or args.frame_skip < 1
    ):
        raise ValueError(f"Invalid {args.agent} hyperparameters")
    if is_linear:
        if learning_rate > 1 or not 0 <= args.trace_decay <= 1:
            raise ValueError(
                "linear_sarsa_fa needs --learning-rate in (0, 1] and --trace-decay in [0, 1]"
            )
    elif is_tabular:
        if learning_rate > 1:
            raise ValueError("tabular_q needs --learning-rate in (0, 1]")
    elif (
        args.replay_batch_size <= 0
        or args.memory_size < args.replay_batch_size
        or args.burnin < 0
        or args.learn_every <= 0
        or args.sync_every <= 0
    ):
        raise ValueError("Invalid Torch DQN hyperparameters")
    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint-every must be a non-negative number of episodes")

    from .ml_agents import (
        AGENT_MANAGER, TORCH_AVAILABLE, capture_rng_state, restore_rng_state, run_training_loop,
    )

    if not TORCH_AVAILABLE:
        raise RuntimeError(
            f"Training {args.agent} requires torch, torchvision, tensordict, and torchrl"
        )

    hyperparameters = {
        "learning_rate": learning_rate,
        "gamma": args.gamma,
        "exploration_rate": args.exploration_rate,
        "exploration_decay": args.exploration_decay,
        "exploration_min": args.exploration_min,
        "frame_skip": args.frame_skip,
    }
    if is_linear:
        hyperparameters["trace_decay"] = args.trace_decay
        agent_kwargs = dict(hyperparameters)
    elif is_tabular:
        # The agent keeps the parameter names of run_agent's --alpha/--epsilon options.
        agent_kwargs = {
            "alpha": learning_rate,
            "gamma": args.gamma,
            "epsilon": args.exploration_rate,
            "epsilon_decay": args.exploration_decay,
            "min_epsilon": args.exploration_min,
            "epsilon_decay_unit": "decision",
            "frame_skip": args.frame_skip,
        }
    else:
        hyperparameters.update({
            "replay_batch_size": args.replay_batch_size,
            "memory_size": args.memory_size,
            "burnin": args.burnin,
            "learn_every": args.learn_every,
            "sync_every": args.sync_every,
        })
        agent_kwargs = dict(hyperparameters)
        agent_kwargs["batch_size"] = agent_kwargs.pop("replay_batch_size")
    hp_key = _hyperparameters_key(args.agent)
    # Only passed when it is not the environment's default.
    obs_mode = REQUIRED_OBS_MODE[args.agent]
    obs_kwargs = {} if obs_mode == "rgb" else {"obs_mode": obs_mode}
    protocol = protocol_metadata(args.frame_skip)
    run_config = {
        "agent": args.agent,
        "stages": list(args.stages),
        "seed": args.seed,
        "episodes_per_level_batch": args.episodes_per_level_batch,
        hp_key: hyperparameters,
    }

    # Resume: load and validate before anything else is created or written.
    resume_path = _resume_path(args.checkpoint)
    resume_state = None
    if args.resume:
        if resume_path.is_file():
            resume_state = _read_resume_state(resume_path)
            _check_resume_config(resume_state["config"], run_config, resume_path)
            if resume_state["completed_episodes"] > args.episodes:
                raise ValueError(
                    f"Cannot resume from {resume_path}: it holds {resume_state['completed_episodes']} "
                    f"completed episodes but --episodes (the total target) is {args.episodes}"
                )
        else:
            print(f"--resume given but {resume_path} does not exist; starting a fresh run")
    completed_episodes = resume_state["completed_episodes"] if resume_state else 0
    prior_rows = list(resume_state["rows"]) if resume_state else []
    resume_points = list(resume_state["resume_points"]) if resume_state else []
    if resume_state:
        resume_points.append(completed_episodes)
        print(
            f"Resuming {resume_state['run_id']} at episode {completed_episodes}/{args.episodes} "
            f"from {resume_path}"
        )

    # Level rotation and per-episode seeds are functions of the global episode index.
    episode_cycle = count(completed_episodes)

    def environment_factory():
        episode_index = next(episode_cycle)
        return make_classic_env(
            _stage_for_training_episode(
                tuple(args.stages),
                episode_index,
                args.episodes_per_level_batch,
            ),
            render_mode="human" if args.render else None,
            seed=args.seed + episode_index,
            frame_skip=args.frame_skip,
            **obs_kwargs,
        )

    # A resumed run keeps its run_id, so all of its episodes live under one id in the
    # store (see the orphan-row pruning below).
    run_id = (
        resume_state["run_id"] if resume_state
        else f"classic-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
    )
    execution_config = ExecutionConfig.resolve(
        mode="training",
        overrides={
            "agent_name": args.agent,
            "run_id": run_id,
            "seed": args.seed,
            "extra": {
                "training_environment": "local_mario_engine",
                "stages": list(args.stages),
                "episodes_per_level_batch": args.episodes_per_level_batch,
                hp_key: hyperparameters,
                "benchmark_protocol": protocol,
            },
        },
    )
    execution_config.apply_seed()
    agent = AGENT_MANAGER.create(
        args.agent,
        action_size=len(ACTION_MEANINGS),
        **agent_kwargs,
    )
    total_env_steps = 0
    if resume_state:
        agent.load_training_state(resume_state["agent"])
        agent._ddrb_episodes_completed = completed_episodes
        total_env_steps = int(resume_state["total_env_steps"])
        # Last, so the generators continue exactly where the interrupted run left them.
        restore_rng_state(resume_state["rng"])
    agent_metadata = agent.get_snapshot_metadata()
    if is_linear:
        print("Device: cpu (NumPy linear agent)")
    elif is_tabular:
        print("Device: cpu (Q-table)")
    else:
        print(
            f"PyTorch device: {agent_metadata['execution_device']} "
            f"(CUDA available: {agent_metadata['cuda_available']})"
        )
    if agent_metadata["cuda_device_name"]:
        print(f"GPU: {agent_metadata['cuda_device_name']}")
    registry = ArtifactRegistry(args.registry)
    registry.record_run_start(
        agent_name=args.agent,
        mode="training",
        run_id=run_id,
        config_hash=execution_config.config_hash(),
        metadata={
            "training_environment": "local_mario_engine",
            "stages": list(args.stages),
            "episodes": args.episodes,
            "episodes_per_level_batch": args.episodes_per_level_batch,
            hp_key: hyperparameters,
            "execution_device": agent_metadata["execution_device"],
            "cuda_available": agent_metadata["cuda_available"],
            "cuda_device_name": agent_metadata["cuda_device_name"],
            "seed_used": execution_config.seed_used,
            "benchmark_protocol": protocol,
            "resumed_from_episode": completed_episodes if resume_state else None,
        },
    )

    live_rows = list(prior_rows)

    def on_episode_end(record: dict) -> None:
        live_rows.append(_episode_row(record, completed_episodes))
        done = len(live_rows)
        if args.checkpoint_every and done % args.checkpoint_every == 0 and done < args.episodes:
            _write_resume_state(resume_path, {
                "format_version": RESUME_FORMAT_VERSION,
                "run_id": run_id,
                "config": run_config,
                "completed_episodes": done,
                "total_env_steps": int(record.get("total_env_steps", 0)),
                "agent": agent.training_state(),
                "rng": capture_rng_state(),
                "rows": list(live_rows),
                "resume_points": resume_points,
            })

    from .schema import SQLiteExperimentStore

    with SQLiteExperimentStore(args.schema_store) as experiment_store:
        if resume_state:
            # Episodes finished after the last resume file were stored by the dead process
            # and are about to be played again; drop them so (run_id, episode_index) stays unique.
            pruned = experiment_store.delete_performances_from(run_id, completed_episodes)
            if pruned:
                print(f"Pruned {pruned} stored episode(s) of {run_id} past episode {completed_episodes}")
        history = run_training_loop(
            environment_factory,
            agent,
            n_episodes=args.episodes - completed_episodes,
            batch_size=args.episodes_per_level_batch,
            render=args.render,
            verbose=True,
            history_path=args.history,
            checkpoint_path=args.checkpoint,
            trace_tag=run_id,
            registry=registry,
            execution_config=execution_config,
            experiment_store=experiment_store,
            evaluation_stage="stage_1_classic_baseline",
            on_episode_end=on_episode_end,
            initial_env_steps=total_env_steps if resume_state else None,
        )
    rows = prior_rows + [_episode_row(record, completed_episodes) for record in history]
    training_metrics = _summarize(rows)
    payload = {
        "schema_version": 1,
        "kind": "classic_level_training",
        "run_id": run_id,
        "agent": args.agent,
        "training_environment": "local_mario_engine",
        "stages": list(args.stages),
        "episodes": args.episodes,
        "episodes_per_level_batch": args.episodes_per_level_batch,
        hp_key: hyperparameters,
        "frame_skip": args.frame_skip,
        "step_semantics": {
            **_STEP_SEMANTICS,
            "curr_step": "agent decisions; snapshot total_env_steps in the store is engine frames",
            "frame_skip": args.frame_skip,
        },
        "total_decisions": int(agent.curr_step) if hasattr(agent, "curr_step") else None,
        "total_engine_frames": sum(row["engine_frames"] for row in rows),
        "resumed_at_episodes": resume_points,
        "truncation_handling": (
            "time-limit and stuck truncations are passed to the agent as done=True, "
            "so they are treated as terminal (no bootstrapping)"
        ),
        "agent_snapshot": agent.get_snapshot_metadata(),
        "seed": execution_config.seed_used,
        "benchmark_protocol": protocol,
        "runtime": _runtime_metadata(),
        "training_metrics": training_metrics,
        "episode_levels": [
            {"episode": row["episode"], "level_id": row["level_id"]} for row in rows
        ],
        "checkpoint": str(Path(args.checkpoint).resolve()),
    }
    _write_json(args.report, payload)
    registry.record_run_complete(
        agent_name=args.agent,
        mode="training",
        run_id=run_id,
        config_hash=execution_config.config_hash(),
        metrics=payload["training_metrics"],
    )
    # The final checkpoint and report exist, so the rolling resume file has served its purpose.
    resume_path.unlink(missing_ok=True)
    print(f"Saved classic-training report to {args.report}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train against fixed SMB domain levels and compare checkpoints on the local engine"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser(
        "train-classic",
        help="Train a fresh agent on rotating fixed-domain stages (legacy command name)",
    )
    train.add_argument("--agent", default="torch_dqn", choices=list(BENCHMARK_AGENTS))
    train.add_argument("--stages", nargs="+", default=list(DEFAULT_STAGES))
    train.add_argument("--episodes", type=int, default=500)
    train.add_argument(
        "--episodes-per-level-batch",
        "--batch-size",
        dest="episodes_per_level_batch",
        type=int,
        default=10,
        help="Number of consecutive episodes trained on each level",
    )
    train.add_argument("--learning-rate", type=float, default=None,
                       help="Default: 0.00025 for the DQN agents, 0.05 for linear_sarsa_fa, "
                            "0.1 for tabular_q")
    train.add_argument("--gamma", type=float, default=0.99)
    train.add_argument("--exploration-rate", type=float, default=1.0)
    train.add_argument("--exploration-decay", type=float, default=0.9999988)
    train.add_argument("--exploration-min", type=float, default=0.1)
    train.add_argument("--trace-decay", type=float, default=0.9,
                       help="Eligibility-trace lambda (linear_sarsa_fa only)")
    # Replay buffer and target network: DQN agents only, ignored by the others.
    train.add_argument("--replay-batch-size", type=int, default=32)
    train.add_argument("--memory-size", type=int, default=10000)
    train.add_argument("--burnin", type=int, default=1000)
    train.add_argument("--learn-every", type=int, default=3)
    train.add_argument("--sync-every", type=int, default=10000)
    train.add_argument(
        "--frame-skip",
        type=int,
        default=4,
        help="Engine frames each action is repeated for (rewards summed). Episode limits, stuck "
             "detection and progress stay counted in engine frames. Stored in the checkpoint and "
             "reused when the checkpoint is evaluated.",
    )
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--history", default="")
    train.add_argument("--report", default="benchmark/classic_training.json")
    train.add_argument("--schema-store", default="checkpoints/experiments.sqlite3")
    train.add_argument("--render", action="store_true")
    train.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the rolling resume file next to --checkpoint (<checkpoint>.resume) "
             "if it exists. --episodes is the total target, not the number still to run.",
    )
    train.add_argument(
        "--checkpoint-every",
        type=int,
        default=100,
        help="Write the rolling resume file every N completed episodes (0 disables)",
    )
    train.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))

    compare = commands.add_parser(
        "compare",
        help="Evaluate models from different training environments on fixed-domain stages",
    )
    compare.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="LABEL=CHECKPOINT",
        help="Checkpoint to compare; repeat for each model",
    )
    compare.add_argument(
        "--training-env",
        action="append",
        required=True,
        metavar="LABEL=DESCRIPTION",
        help="Training environment for each model label, e.g. procedural_custom_simulator",
    )
    compare.add_argument("--stages", nargs="+", default=list(DEFAULT_STAGES))
    compare.add_argument(
        "--procedural-level-set",
        "--procedural-levels",
        "--ood-level-set",
        nargs="+",
        default=[],
        metavar="LEVEL",
        help="Procedural/OOD .txt level files to evaluate after classic stages",
    )
    compare.add_argument("--episodes", type=int, default=5)
    compare.add_argument("--seed", type=int, default=0)
    compare.add_argument("--report", default="benchmark/classic_comparison.json")
    compare.add_argument("--schema-store", default="checkpoints/experiments.sqlite3")
    compare.add_argument("--render", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "train-classic":
        _train_classic(args)
        return

    models = _pairs(args.model, "--model")
    training_environments = _pairs(args.training_env, "--training-env")
    from .schema import SQLiteExperimentStore

    with SQLiteExperimentStore(args.schema_store) as experiment_store:
        report = compare_checkpoints(
            models=models,
            training_environments=training_environments,
            stages=tuple(args.stages),
            procedural_levels=tuple(args.procedural_level_set),
            episodes=args.episodes,
            seed=args.seed,
            render=args.render,
            experiment_store=experiment_store,
        )
    _write_json(args.report, report)
    print(f"Saved classic-level comparison to {args.report}")


if __name__ == "__main__":
    main()
