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
)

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
    if str(path).strip().lower() in {"random", "random-floor", "random_floor"}:
        class RandomFloorAgent:
            def act(self, _observation):
                return int(np.random.randint(len(ACTION_MEANINGS)))
        return RandomFloorAgent()
    from .ml_agents import TORCH_AVAILABLE, TorchDQNAgent

    if not TORCH_AVAILABLE:
        raise RuntimeError("Checkpoint benchmarking requires torch, torchvision, tensordict, and torchrl")
    if not Path(path).is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {path}")
    agent = TorchDQNAgent.load(path)
    if agent.action_size != len(ACTION_MEANINGS):
        raise ValueError(
            f"Checkpoint has {agent.action_size} actions; benchmark protocol requires "
            f"{len(ACTION_MEANINGS)}. Train a fresh checkpoint with this protocol."
        )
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
    return {
        "episodes": len(records),
        "mean_reward": statistics.fmean(row["total_reward"] for row in records),
        "std_reward": statistics.pstdev(row["total_reward"] for row in records),
        "mean_progress_tiles": statistics.fmean(row["max_progress_tiles"] for row in records),
        "std_progress_tiles": statistics.pstdev(row["max_progress_tiles"] for row in records),
        "win_rate": statistics.fmean(float(row["won"]) for row in records),
        "death_rate": statistics.fmean(float(row["died"]) for row in records),
        "mean_steps": statistics.fmean(row["steps"] for row in records),
    }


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
        )
        stage_records = []
        try:
            for episode in range(episodes):
                episode_started = time.perf_counter()
                env_seed = seed + stage_index * episodes + episode
                observation, _ = env.reset(seed=env_seed)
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
                        total_env_steps_end=total_env_steps + steps,
                        episodes_completed_end=len(all_records),
                        episode_seconds=time.perf_counter() - episode_started,
                        total_reward=total_reward,
                        steps=steps,
                        terminated=terminated,
                        truncated=truncated,
                        seed=env_seed,
                        batch_index=stage_index,
                    )
                total_env_steps += steps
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
            obs_mode="rgb",
        )
        level_records = []
        try:
            for episode in range(episodes):
                env_seed = seed + level_index * episodes + episode
                observation, _ = env.reset(seed=env_seed)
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
            "The protocol uses one simulation step per action and does not add frame stacking or frame skipping.",
            "This comparison supports pixel-based DQN checkpoints with the shared eight-action output layer.",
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


def _train_classic(args: argparse.Namespace) -> None:
    if args.agent != "torch_dqn":
        raise ValueError("Classic benchmark training currently supports --agent torch_dqn only")
    if not args.stages or args.episodes <= 0 or args.episodes_per_level_batch <= 0:
        raise ValueError("Stages, episodes, and episodes per level batch must be positive")
    if (
        args.learning_rate <= 0
        or not 0 <= args.gamma <= 1
        or not 0 <= args.exploration_rate <= 1
        or not 0 < args.exploration_decay <= 1
        or not 0 <= args.exploration_min <= 1
        or args.replay_batch_size <= 0
        or args.memory_size < args.replay_batch_size
        or args.burnin < 0
        or args.learn_every <= 0
        or args.sync_every <= 0
    ):
        raise ValueError("Invalid Torch DQN hyperparameters")

    from .ml_agents import AGENT_MANAGER, TORCH_AVAILABLE, run_training_loop

    if not TORCH_AVAILABLE:
        raise RuntimeError(
            "Training torch_dqn requires torch, torchvision, tensordict, and torchrl"
        )

    dqn_hyperparameters = {
        "learning_rate": args.learning_rate,
        "gamma": args.gamma,
        "exploration_rate": args.exploration_rate,
        "exploration_decay": args.exploration_decay,
        "exploration_min": args.exploration_min,
        "replay_batch_size": args.replay_batch_size,
        "memory_size": args.memory_size,
        "burnin": args.burnin,
        "learn_every": args.learn_every,
        "sync_every": args.sync_every,
    }
    dqn_agent_kwargs = {
        key: value
        for key, value in dqn_hyperparameters.items()
        if key != "replay_batch_size"
    }
    dqn_agent_kwargs["batch_size"] = dqn_hyperparameters["replay_batch_size"]
    episode_cycle = count()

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
        )

    run_id = f"classic-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}"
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
                "dqn_hyperparameters": dqn_hyperparameters,
                "benchmark_protocol": PROTOCOL_METADATA,
            },
        },
    )
    execution_config.apply_seed()
    agent = AGENT_MANAGER.create(
        args.agent,
        action_size=len(ACTION_MEANINGS),
        **dqn_agent_kwargs,
    )
    agent_metadata = agent.get_snapshot_metadata()
    print(
        f"PyTorch device: {agent_metadata['execution_device']} "
        f"(CUDA available: {agent_metadata['cuda_available']})"
    )
    if agent_metadata["cuda_device_name"]:
        print(f"GPU: {agent_metadata['cuda_device_name']}")
    registry = ArtifactRegistry(DEFAULT_REGISTRY_PATH)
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
            "dqn_hyperparameters": dqn_hyperparameters,
            "execution_device": agent_metadata["execution_device"],
            "cuda_available": agent_metadata["cuda_available"],
            "cuda_device_name": agent_metadata["cuda_device_name"],
            "seed_used": execution_config.seed_used,
            "benchmark_protocol": PROTOCOL_METADATA,
        },
    )
    from .schema import SQLiteExperimentStore

    with SQLiteExperimentStore(args.schema_store) as experiment_store:
        history = run_training_loop(
            environment_factory,
            agent,
            n_episodes=args.episodes,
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
        )
    payload = {
        "schema_version": 1,
        "kind": "classic_level_training",
        "run_id": run_id,
        "training_environment": "local_mario_engine",
        "stages": list(args.stages),
        "episodes": args.episodes,
        "episodes_per_level_batch": args.episodes_per_level_batch,
        "dqn_hyperparameters": dqn_hyperparameters,
        "agent_snapshot": agent.get_snapshot_metadata(),
        "seed": execution_config.seed_used,
        "benchmark_protocol": PROTOCOL_METADATA,
        "runtime": _runtime_metadata(),
        "training_metrics": _summarize([
            {
                "total_reward": row["total_reward"],
                "steps": row["steps"],
                "won": row["info"]["episode"]["won"],
                "died": row["info"]["episode"]["died"],
                "max_progress_tiles": row["info"]["episode"]["max_progress_tiles"],
            }
            for row in history
        ]),
        "episode_levels": [
            {
                "episode": row["episode"],
                "level_id": row["info"]["episode"]["level_id"],
            }
            for row in history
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
    print(f"Saved classic-training report to {args.report}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train against fixed SMB domain levels and compare checkpoints on the local engine"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser(
        "train-classic",
        help="Train a fresh DQN on rotating fixed-domain stages (legacy command name)",
    )
    train.add_argument("--agent", default="torch_dqn", choices=["torch_dqn"])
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
    train.add_argument("--learning-rate", type=float, default=0.00025)
    train.add_argument("--gamma", type=float, default=0.9)
    train.add_argument("--exploration-rate", type=float, default=1.0)
    train.add_argument("--exploration-decay", type=float, default=0.99999975)
    train.add_argument("--exploration-min", type=float, default=0.1)
    train.add_argument("--replay-batch-size", type=int, default=32)
    train.add_argument("--memory-size", type=int, default=10000)
    train.add_argument("--burnin", type=int, default=10000)
    train.add_argument("--learn-every", type=int, default=3)
    train.add_argument("--sync-every", type=int, default=10000)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--checkpoint", required=True)
    train.add_argument("--history", default="")
    train.add_argument("--report", default="benchmark/classic_training.json")
    train.add_argument("--schema-store", default="checkpoints/experiments.sqlite3")
    train.add_argument("--render", action="store_true")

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
