"""Shared configuration, email reports and launcher of the ``*_experiment_workflow.ipynb`` notebooks.

Edit the training and email settings here: they apply to every agent. A notebook only chooses its
agent, its range of combinations and whether to train::

    from mario_rl_env.experiments import ExperimentConfig, run_experiment

    config = ExperimentConfig("tabular_q", first_set=1, last_set=9, run_training=True)
    run_experiment(config)
"""

from __future__ import annotations

import json
import os
import smtplib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from email.message import EmailMessage
from itertools import product
from pathlib import Path

from .benchmark import _hyperparameters_key, _resume_path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS_DIR = ROOT / "Super_Mario_Brothers_Maps" / "Domains"
CHECKPOINTS_DIR = ROOT / "checkpoints"
SCHEMA_STORE = CHECKPOINTS_DIR / "experiments.sqlite3"

# --- Training -----------------------------------------------------------------------------------

EPISODES_PER_SET = 40000
EPISODES_PER_LEVEL_BATCH = 1
BASE_SEED = 11
# Write the rolling resume file every this many completed episodes.
CHECKPOINT_EVERY = 100
# Training processes run at the same time. Each one gets about cpu_count // MAX_PARALLEL_RUNS
# math-library threads so the workers do not oversubscribe the CPU.
MAX_PARALLEL_RUNS = 4

# Equal for every agent, so that set-NN is comparable between experiments.
SHARED_HYPERPARAMETERS = {
    "gamma": 0.99,
    "exploration_rate": 1.0,
    "exploration_decay": 0.9999988,
    "exploration_min": 0.1,
    "frame_skip": 4,
}
# The two CNN agents differ only in the network head.
DQN_HYPERPARAMETERS = {
    **SHARED_HYPERPARAMETERS,
    "learning_rate": 0.00025,
    "replay_batch_size": 32,
    "memory_size": 100000,
    "burnin": 10000,
    "learn_every": 3,
    "sync_every": 10000,
}
# learning_rate is not comparable between agents: an Adam step size for the CNNs, the fraction of
# the error corrected per step for the other two.
HYPERPARAMETERS = {
    "tabular_q": {**SHARED_HYPERPARAMETERS, "learning_rate": 0.1},
    "linear_sarsa_fa": {**SHARED_HYPERPARAMETERS, "learning_rate": 0.05, "trace_decay": 0.9},
    "torch_dqn": DQN_HYPERPARAMETERS,
    "cnn_ddqn_dueling": DQN_HYPERPARAMETERS,
}
# Folder under checkpoints/, when it is not the agent name.
CHECKPOINT_FOLDERS = {"torch_dqn": "torch_dqn_v2"}

# --- Email reports (credentials come from the environment) --------------------------------------

EMAIL_ENABLED = os.getenv("EMAIL_ENABLED", "true").lower() in {"1", "true", "yes", "on"}
SMTP_HOST = os.getenv("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER)
SMTP_TO = os.getenv("SMTP_TO", "juan.rueda@estudiante.uam.es")


def send_progress_email(subject: str, body: str) -> bool:
    """Send a report. A missing setting or a mail error is printed and never stops the training."""
    if not EMAIL_ENABLED:
        return False
    required = {"SMTP_USER": SMTP_USER, "SMTP_PASSWORD": SMTP_PASSWORD, "SMTP_TO": SMTP_TO}
    missing = [name for name, value in required.items() if not value]
    if missing:
        print(f"Email notification skipped: configure {', '.join(missing)} in the environment.")
        return False

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = SMTP_FROM
    message["To"] = SMTP_TO
    message.set_content(body)
    try:
        with smtplib.SMTP(SMTP_HOST, SMTP_PORT, timeout=30) as server:
            server.starttls()
            server.login(SMTP_USER, SMTP_PASSWORD)
            server.send_message(message)
    except (smtplib.SMTPException, OSError) as error:
        print(f"Progress email could not be sent: {error}")
        return False
    print(f"Progress email sent to {SMTP_TO}: {subject}")
    return True


# --- Training combinations ----------------------------------------------------------------------


def _domains_manifest() -> dict[str, list[str]]:
    return json.loads((DOMAINS_DIR / "domains_manifest.json").read_text(encoding="utf-8"))


def _stage_name(filename: str) -> str:
    return Path(filename).stem.removeprefix("mario-")


def training_sets() -> list[list[str]]:
    """The 27 ordered combinations; ``set-NN`` in the file names is the 1-based position here."""
    manifest = _domains_manifest()
    domains = []
    for domain in ("overworld", "athletic", "underground"):
        filenames = manifest.get(domain, [])[:3]
        if len(filenames) < 3:
            raise ValueError(f"Expected at least three registered maps in the {domain!r} domain")
        missing = [name for name in filenames if not (DOMAINS_DIR / domain / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing registered {domain!r} map files: {missing}")
        domains.append([_stage_name(name) for name in filenames])
    # Position i of a combination takes the i-th map of one of the three domains.
    return [list(stages) for stages in product(*zip(*domains))]


def _domain_labels() -> dict[str, str]:
    """Stage name -> the ``domains:<domain>/<filename>`` label stored with each episode."""
    labels: dict[str, str] = {}
    for domain, filenames in _domains_manifest().items():
        for filename in filenames:
            stage = _stage_name(filename)
            if stage in labels:
                raise ValueError(f"Stage {stage!r} appears more than once in domains_manifest.json")
            labels[stage] = f"domains:{domain}/{filename}"
    return labels


# --- Launcher -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ExperimentConfig:
    """What one notebook runs. Everything else comes from the settings at the top of this module."""

    agent: str
    # Range of the 27 combinations (1-based, inclusive).
    first_set: int = 1
    last_set: int = 27
    run_training: bool = False
    episodes_per_set: int = EPISODES_PER_SET

    def __post_init__(self) -> None:
        if self.agent not in HYPERPARAMETERS:
            raise ValueError(f"Unknown agent {self.agent!r}; choose one of {list(HYPERPARAMETERS)}")
        total = len(training_sets())
        if not 1 <= self.first_set <= self.last_set <= total:
            raise ValueError(f"first_set and last_set must satisfy 1 <= first_set <= last_set <= {total}")

    @property
    def hyperparameters(self) -> dict:
        return HYPERPARAMETERS[self.agent]

    @property
    def checkpoint_dir(self) -> Path:
        return CHECKPOINTS_DIR / CHECKPOINT_FOLDERS.get(self.agent, self.agent)

    @property
    def set_range(self) -> str:
        return f"set-{self.first_set:02d} to set-{self.last_set:02d}"

    def describe(self) -> None:
        print(f"Combinations in this notebook: {self.set_range}")
        print(f"Episodes per combination: {self.episodes_per_set}")
        print(f"Episodes per level batch: {EPISODES_PER_LEVEL_BATCH}")
        print(f"Parallel training processes: {MAX_PARALLEL_RUNS}")
        print(f"{self.agent} configuration: {self.hyperparameters}")
        print(f"Model checkpoints: {self.checkpoint_dir}")
        print(f"SQLite training registry: {SCHEMA_STORE}")


class _Combination:
    """One training run: its output files, its command and its reports."""

    def __init__(self, config: ExperimentConfig, index: int, stages: list[str], total: int):
        self.config = config
        self.index = index
        self.stages = stages
        self.name = f"combination {index:02d}/{total}"
        run_name = f"set-{index:02d}-" + "__".join(stages)
        self.checkpoint = config.checkpoint_dir / f"{run_name}.pt"
        self.report = config.checkpoint_dir / f"{run_name}.training.json"
        self.log = config.checkpoint_dir / f"{run_name}.log"

    def needs_training(self, labels: dict[str, str]) -> bool:
        if self.checkpoint.exists() and self.report.exists():
            if self._report_is_valid(labels):
                print(f"Skipping completed {self.name}: {self.stages}")
                return False
            print(f"Replacing stale or invalid outputs for {self.name}: {self.stages}")
        elif self.checkpoint.exists() or self.report.exists():
            raise FileExistsError(
                f"Partial outputs already exist for {self.name}: {self.checkpoint} and {self.report}"
            )
        return True

    def _report_is_valid(self, labels: dict[str, str]) -> bool:
        report = json.loads(self.report.read_text(encoding="utf-8"))
        metrics = report.get("training_metrics", {})
        episodes = self.config.episodes_per_set
        expected_labels = [
            labels[self.stages[(episode // EPISODES_PER_LEVEL_BATCH) % len(self.stages)]]
            for episode in range(episodes)
        ]
        return (
            # Reports without an agent name predate the other agents.
            report.get("agent", "torch_dqn") == self.config.agent
            and report.get("stages") == self.stages
            and report.get("episodes") == episodes
            and report.get("episodes_per_level_batch") == EPISODES_PER_LEVEL_BATCH
            and report.get(_hyperparameters_key(self.config.agent)) == self.config.hyperparameters
            and metrics.get("episodes") == episodes
            and metrics.get("mean_steps", 0) > 1
            and [row.get("level_id") for row in report.get("episode_levels", [])] == expected_labels
        )

    def _command(self, resuming: bool) -> list[str]:
        command = [
            sys.executable, "-m", "mario_rl_env.benchmark", "train-classic",
            "--agent", self.config.agent,
            "--stages", *self.stages,
            "--episodes", str(self.config.episodes_per_set),
            "--episodes-per-level-batch", str(EPISODES_PER_LEVEL_BATCH),
            "--seed", str(BASE_SEED + self.index - 1),
            "--checkpoint", str(self.checkpoint),
            "--report", str(self.report),
            "--schema-store", str(SCHEMA_STORE),
            "--checkpoint-every", str(CHECKPOINT_EVERY),
        ]
        if resuming:
            command.append("--resume")
        for name, value in self.config.hyperparameters.items():
            command.extend([f"--{name.replace('_', '-')}", str(value)])
        return command

    def _email(self, status: str, details: str) -> None:
        send_progress_email(f"{self.config.agent} - {self.name} {status}", f"Stages: {self.stages}\n{details}")

    def train(self) -> str | None:
        """Train in a separate process; return the error, or None if it finished."""
        resuming = _resume_path(str(self.checkpoint)).is_file()
        print(f"{'Resuming' if resuming else 'Training'} {self.name}: {self.stages} (log: {self.log.name})")
        self._email("resumed" if resuming else "started", f"Episodes: {self.config.episodes_per_set}")
        threads = str(max(1, (os.cpu_count() or 1) // MAX_PARALLEL_RUNS))
        env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "PYTHONUNBUFFERED": "1"}
        # Each worker has its own log; a resumed run appends to it instead of truncating it.
        with self.log.open("a" if resuming else "w", encoding="utf-8") as log:
            if resuming:
                log.write(f"\n===== resumed {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
                log.flush()
            returncode = subprocess.run(
                self._command(resuming), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        if returncode != 0:
            self._email("failed", f"Exit code: {returncode}\nLog: {self.log}")
            return f"exit code {returncode}, log: {self.log}"
        self._email("completed", f"Checkpoint: {self.checkpoint}\nReport: {self.report}")
        return None


def run_experiment(config: ExperimentConfig) -> None:
    """Train the selected combinations that are not complete yet, and email the progress."""
    title = f"{config.agent} experiment"
    if not config.run_training:
        print(f"Training is disabled. Set run_training=True to collect data for {config.set_range}.")
        send_progress_email(
            f"{title} - training disabled", "run_training is False, so no combinations were collected."
        )
        return
    try:
        _train_combinations(config, title)
    except Exception as error:
        send_progress_email(
            f"{title} - failed", f"Collection stopped.\nError: {type(error).__name__}: {error}"
        )
        raise


def _train_combinations(config: ExperimentConfig, title: str) -> None:
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sets = training_sets()
    labels = _domain_labels()
    selected = [
        _Combination(config, index, sets[index - 1], len(sets))
        for index in range(config.first_set, config.last_set + 1)
    ]
    pending = [combination for combination in selected if combination.needs_training(labels)]
    send_progress_email(
        f"{title} - started",
        f"Starting {config.set_range}: {len(pending)} to train "
        f"({len(selected) - len(pending)} already complete), {MAX_PARALLEL_RUNS} at a time. Root: {ROOT}",
    )

    # A failing combination does not stop the others; the failures are raised together at the end.
    failures = {}
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_RUNS) as pool:
        futures = {pool.submit(combination.train): combination for combination in pending}
        for finished, future in enumerate(as_completed(futures), start=1):
            combination, error = futures[future], future.result()
            if error is None:
                print(f"Finished {combination.name} ({finished}/{len(pending)} this session)")
            else:
                failures[combination.index] = f"{combination.index:02d} {combination.stages}: {error}"
                print(f"FAILED {combination.name}: {combination.stages} ({error})")
    if failures:
        summary = "; ".join(failures[index] for index in sorted(failures))
        raise RuntimeError(f"{len(failures)} combination(s) failed: {summary}")

    print(f"Training-data collection completed for {config.set_range}.")
    send_progress_email(
        f"{title} - completed",
        f"Combinations {config.set_range} are complete or already completed. Root: {ROOT}",
    )
