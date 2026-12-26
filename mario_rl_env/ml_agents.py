from __future__ import annotations

import abc
import csv
import hashlib
import json
import os
import pickle
import random
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import gymnasium as gym
import numpy as np

from mario_rl_env import linear_features, tabular_features
from mario_rl_env.artifact_registry import ArtifactRegistry, CheckpointManager, DEFAULT_REGISTRY_PATH, ExecutionConfig
from mario_rl_env.benchmark_protocol import ACTION_MEANINGS

StateKey = Tuple[int, ...]
_JUMP_ACTIONS = frozenset(
    index for index, meaning in enumerate(ACTION_MEANINGS) if "JUMP" in meaning
)


class RLAgent(abc.ABC):
    """Base interface for Mario RL agents."""

    def __init__(self, action_size: int) -> None:
        self.action_size = action_size
        self.env: Optional[gym.Env] = None

    @abc.abstractmethod
    def act(self, obs: np.ndarray) -> int:
        """Choose an action for the given observation."""

    def attach_env(self, env: gym.Env) -> None:
        """Attach a live environment to the agent for use during training."""
        self.env = env

    def detach_env(self) -> None:
        """Detach the current environment from the agent."""
        self.env = None

    def observe(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Receive transition feedback after taking an action."""
        return None

    def reset(self) -> None:
        """Reset any episode-specific state."""
        return None

    def get_snapshot_metadata(self) -> Dict[str, Any]:
        """Return lightweight, serializable identity and training-state metadata."""
        hyperparameter_names = (
            "alpha", "gamma", "epsilon", "epsilon_decay", "min_epsilon", "learning_rate",
            "exploration_rate", "exploration_decay", "exploration_min",
            "batch_size", "memory_size", "burnin", "learn_every", "sync_every", "save_every",
            "frame_skip", "trace_decay", "epsilon_decay_unit",
        )
        device = getattr(self, "device", None)
        is_torch_dqn = isinstance(self, TorchDQNAgent)
        cuda_available = (
            torch.cuda.is_available()
            if TORCH_AVAILABLE and is_torch_dqn
            else False
        )
        return {
            "is_trainable": isinstance(self, (TabularQAgent, TorchDQNAgent)),
            "agent_family": (
                "value_based_drl" if is_torch_dqn
                else "tabular_rl" if hasattr(self, "q_table")
                else "heuristic"
            ),
            "framework_backend": "pytorch" if is_torch_dqn else "pure_python",
            "current_epsilon": getattr(self, "epsilon", getattr(self, "exploration_rate", None)),
            "hyperparameters": {
                name: getattr(self, name) for name in hyperparameter_names
                if hasattr(self, name)
            },
            "replay_buffer_size": len(self.memory) if hasattr(self, "memory") else None,
            "observation_contract": {
                "obs_mode": "rgb" if is_torch_dqn else "features",
                "shape": list(getattr(self, "state_dim", ())) or None,
            },
            "action_size": self.action_size,
            "network_architecture": (
                {"name": type(self.net).__name__, "state_dim": list(self.state_dim)}
                if is_torch_dqn else None
            ),
            "execution_device": str(device) if device is not None else None,
            "cuda_available": cuda_available,
            "cuda_device_name": (
                torch.cuda.get_device_name(device)
                if cuda_available and device is not None and device.type == "cuda"
                else None
            ),
        }

    def save(self, path: str) -> None:
        """Serialize the agent to disk."""
        if not path:
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # Temporarily detach environment (pygame.Surface not serializable)
        saved_env = self.env if hasattr(self, "env") else None
        if saved_env is not None:
            self.env = None
        # Use atomic write: write to temp file then replace to avoid leaving
        # truncated empty files if serialization fails midway.
        tmp_path = f"{path}.tmp"
        try:
            with open(tmp_path, "wb") as f:
                pickle.dump(self, f)
            # os.replace() atomically overwrites an existing target on POSIX/Windows;
            # no manual remove needed (and removing first would leave target missing
            # if replace then failed, breaking crash-safety).
            os.replace(tmp_path, path)
            print(f"[Agent] Saved checkpoint to {path}")
        except Exception as e:
            # clean up temp file on error
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            print(f"[Agent] ERROR saving checkpoint to {path}: {e}")
            raise
        finally:
            # Restore environment so training can continue
            if saved_env is not None:
                self.env = saved_env

    @classmethod
    def load(cls, path: str) -> "RLAgent":
        """Load an agent previously saved with save()."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, RLAgent):
            raise TypeError(f"Loaded object is not an RLAgent: {type(obj)}")
        return obj


class TrainingHistory:
    """One-line history recorder for batch training."""

    def __init__(self, records: Optional[List[Dict[str, Any]]] = None) -> None:
        self.records = records or []

    def append(self, record: Dict[str, Any]) -> None:
        self.records.append(record)

    def save(self, path: str) -> None:
        if not path:
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        try:
            if path.lower().endswith(".csv"):
                self._save_csv(path)
            else:
                self._save_json(path)
            print(f"[History] Saved {len(self.records)} records to {path}")
        except Exception as e:
            print(f"[History] ERROR saving to {path}: {e}")
            raise

    def _save_json(self, path: str) -> None:
        def _default(obj):
            # numpy types
            try:
                import numpy as _np
                if isinstance(obj, _np.generic):
                    return obj.item()
            except Exception:
                pass
            # enums
            try:
                from enum import Enum as _Enum
                if isinstance(obj, _Enum):
                    return obj.name
            except Exception:
                pass
            # fallback to string
            return str(obj)

        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(self.records, f, indent=2, default=_default)
        os.replace(tmp_path, path)

    def _save_csv(self, path: str) -> None:
        if not self.records:
            # create empty file atomically
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write("")
            os.replace(tmp_path, path)
            return
        keys = list(self.records[0].keys())
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self.records)
        os.replace(tmp_path, path)


class RandomAgent(RLAgent):
    """Baseline agent that selects actions uniformly at random."""

    def act(self, obs: np.ndarray) -> int:
        return int(np.random.randint(self.action_size))


def default_state_encoder(obs: np.ndarray, jump_held: bool = False) -> StateKey:
    """Whole observation as the key: only for toy problems with small observations."""
    arr = np.asarray(obs).flatten()
    if arr.size == 0:
        return tuple()

    if np.issubdtype(arr.dtype, np.integer):
        return tuple(int(x) for x in arr.tolist())

    clipped = np.tanh(arr.astype(np.float32))
    bins = np.floor(clipped * 5.0).astype(int)
    return tuple(int(x) for x in bins.tolist())


class TabularQAgent(RLAgent):
    """Off-policy tabular control: one-step Q-learning over a compact discrete state.

    The state is ``tabular_features.encode_state`` of a ``features_layers`` observation. Another
    ``state_encoder(obs, jump_held)`` can be passed for other environments, but its checkpoints
    cannot be loaded back.

    ``epsilon_decay`` is applied once per episode (``run_agent``'s convention) or once per
    decision (the schedule ``train-classic`` shares between agents), see ``epsilon_decay_unit``.
    """

    AGENT_NAME = "tabular_q"
    OBS_MODE = "features_layers"

    def __init__(
        self,
        action_size: int,
        state_encoder: Callable[[np.ndarray, bool], StateKey] = tabular_features.encode_state,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 0.2,
        epsilon_decay: float = 0.995,
        min_epsilon: float = 0.01,
        epsilon_decay_unit: str = "episode",
        frame_skip: int = 1,
    ) -> None:
        super().__init__(action_size=int(action_size))
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if epsilon_decay_unit not in ("episode", "decision"):
            raise ValueError("epsilon_decay_unit must be 'episode' or 'decision'")
        if int(frame_skip) < 1:
            raise ValueError("frame_skip must be a positive integer")
        self.state_encoder = state_encoder
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_decay = float(epsilon_decay)
        self.min_epsilon = float(min_epsilon)
        self.epsilon_decay_unit = epsilon_decay_unit
        # As in TorchDQNAgent: applied by the environment wrapper, stored for evaluation.
        self.frame_skip = int(frame_skip)
        # curr_step counts decisions (act() calls), not engine frames.
        self.curr_step = 0
        self.q_table: Dict[StateKey, np.ndarray] = {}
        # Updates per state and action: how much evidence is behind each Q-value.
        self.visits: Dict[StateKey, np.ndarray] = {}
        self._start_episode()

    @property
    def state_set(self) -> str:
        """Name of the state encoding, stored in checkpoints."""
        if self.state_encoder is tabular_features.encode_state:
            return tabular_features.STATE_SET
        return f"custom:{getattr(self.state_encoder, '__name__', type(self.state_encoder).__name__)}"

    def _start_episode(self) -> None:
        self._jump_held = False
        self._state: Optional[StateKey] = None  # state of the last act()
        # (next_obs, its state) from observe(), so the next act() does not encode it again
        self._next: Optional[Tuple[np.ndarray, StateKey]] = None

    def _ensure_state(self, state: StateKey) -> np.ndarray:
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_size, dtype=np.float64)
            self.visits[state] = np.zeros(self.action_size, dtype=np.int64)
        return self.q_table[state]

    def resize_action_space(self, new_action_size: int) -> None:
        """Resize internal Q-table vectors to match a new action space size.

        Existing Q-values are preserved for the overlapping actions. If the
        action space grows, new entries are zero-initialized.
        """
        new_size = int(new_action_size)
        if new_size == self.action_size:
            return
        copy_len = min(self.action_size, new_size)
        for table in (self.q_table, self.visits):
            for state, values in table.items():
                resized = np.zeros(new_size, dtype=values.dtype)
                resized[:copy_len] = values[:copy_len]
                table[state] = resized
        self.action_size = new_size

    def attach_env(self, env: gym.Env) -> None:
        """Attach an environment and derive env-dependent parameters.

        - Stores `observation_space` on the agent for encoder use.
        - If `env.action_space.n` is present and different from the current
          `action_size`, resize internal Q vectors to match.
        """
        super().attach_env(env)
        # store observation space for possible encoder use
        self.observation_space = getattr(env, "observation_space", None)
        # if discrete action space with `n`, adapt action size
        action_n = None
        try:
            action_n = getattr(env.action_space, "n", None)
        except Exception:
            action_n = None
        if action_n is not None and action_n != self.action_size:
            print(f"[Agent] Adapting TabularQAgent action_size {self.action_size} -> {action_n}")
            self.resize_action_space(int(action_n))

    def act(self, obs: np.ndarray) -> int:
        """Epsilon-greedy. Ties, and so states never seen in training, are broken at random:
        always taking the first action would mean NOOP, which never leaves an unknown state."""
        if self._next is not None and self._next[0] is obs:
            self._state = self._next[1]
        else:
            self._state = self.state_encoder(obs, self._jump_held)
        self._next = None
        q_values = self.q_table.get(self._state)
        if q_values is None or np.random.rand() < self.epsilon:
            action = int(np.random.randint(self.action_size))
        else:
            best = np.flatnonzero(q_values == q_values.max())
            action = int(best[0] if best.size == 1 else np.random.choice(best))
        if self.epsilon_decay_unit == "decision":
            self._decay_epsilon()
        # The engine ignores a jump still held on landing, so it is part of the next state.
        self._jump_held = action in _JUMP_ACTIONS
        self.curr_step += 1
        return action

    def observe(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        if self._state is None:
            raise RuntimeError("TabularQAgent.observe() must follow act() on the same state")
        state, self._state = self._state, None
        action = int(action)
        self._jump_held = action in _JUMP_ACTIONS
        target = float(reward)
        if not done:
            next_state = self.state_encoder(next_obs, self._jump_held)
            self._next = (next_obs, next_state)
            q_next = self.q_table.get(next_state)
            if q_next is not None:
                target += self.gamma * float(q_next.max())
        q_values = self._ensure_state(state)
        q_values[action] += self.alpha * (target - q_values[action])
        self.visits[state][action] += 1

    def _decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.min_epsilon)

    def reset(self) -> None:
        self._start_episode()
        if self.epsilon_decay_unit == "episode":
            self._decay_epsilon()

    def top_states(self, n: int = 10) -> List[Dict[str, Any]]:
        """The ``n`` most updated states with their greedy action, for inspection."""
        order = sorted(self.visits, key=lambda state: -int(self.visits[state].sum()))[:n]
        readable = self.state_encoder is tabular_features.encode_state
        return [
            {
                "state": tabular_features.describe_state(state) if readable else state,
                "updates": int(self.visits[state].sum()),
                "greedy_action": (
                    ACTION_MEANINGS[int(self.q_table[state].argmax())]
                    if self.action_size == len(ACTION_MEANINGS)
                    else int(self.q_table[state].argmax())
                ),
                "q_values": self.q_table[state].tolist(),
            }
            for state in order
        ]

    def get_snapshot_metadata(self) -> Dict[str, Any]:
        metadata = super().get_snapshot_metadata()
        metadata.update({
            "framework_backend": "numpy",
            "action_space": {"num_actions": self.action_size, "frame_skip": self.frame_skip},
            "execution_device": "cpu",
        })
        if self.state_encoder is tabular_features.encode_state:
            metadata["observation_contract"] = {
                "obs_mode": self.OBS_MODE,
                "shape": [linear_features.OBS_SIZE],
                "preprocessing": self.state_set,
            }
        return metadata

    def training_state(self) -> Dict[str, Any]:
        """Everything needed to continue training from an episode boundary."""
        states = list(self.q_table)
        return {
            "state_set": self.state_set,
            "states": torch.tensor(states, dtype=torch.int64),
            "q_values": torch.from_numpy(
                np.array([self.q_table[s] for s in states], dtype=np.float64)
                .reshape(len(states), self.action_size)
            ),
            "visits": torch.from_numpy(
                np.array([self.visits[s] for s in states], dtype=np.int64)
                .reshape(len(states), self.action_size)
            ),
            "epsilon": self.epsilon,
            "curr_step": self.curr_step,
        }

    def load_training_state(self, state: Dict[str, Any]) -> None:
        if state["state_set"] != self.state_set:
            raise ValueError(
                f"Q-table was trained on state set {state['state_set']!r}; "
                f"this agent computes {self.state_set!r}"
            )
        q_values, visits = state["q_values"].numpy(), state["visits"].numpy()
        if q_values.shape[1] != self.action_size:
            raise ValueError(f"Expected {self.action_size} actions, got {q_values.shape[1]}")
        keys = [tuple(key) for key in state["states"].tolist()]
        self.q_table = {key: row.copy() for key, row in zip(keys, q_values)}
        self.visits = {key: row.copy() for key, row in zip(keys, visits)}
        self.epsilon = float(state["epsilon"])
        self.curr_step = int(state["curr_step"])
        self._start_episode()

    def save(self, path: str) -> None:
        """Save the Q-table, exploration state and constructor parameters."""
        if not path:
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        checkpoint = {
            "agent_name": self.AGENT_NAME,
            **self.training_state(),
            "ddrb_episodes_completed": getattr(self, "_ddrb_episodes_completed", 0),
            "init_params": {
                "action_size": self.action_size,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon_decay": self.epsilon_decay,
                "min_epsilon": self.min_epsilon,
                "epsilon_decay_unit": self.epsilon_decay_unit,
                "frame_skip": self.frame_skip,
            },
        }
        tmp_path = f"{path}.tmp"
        try:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise
        print(f"[Agent] Saved Q-table checkpoint to {path} ({len(self.q_table)} states)")

    @classmethod
    def load(cls, path: str) -> "TabularQAgent":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        try:
            checkpoint = torch.load(path, map_location="cpu")
        except pickle.UnpicklingError as error:
            raise ValueError(
                f"{path} is not a current tabular_q checkpoint. Older ones were pickles keyed by "
                "the raw observation and cannot be converted: use a new path to train again"
            ) from error
        saved_name = checkpoint.get("agent_name", "torch_dqn")
        if saved_name != cls.AGENT_NAME:
            raise ValueError(
                f"Checkpoint {path} belongs to agent {saved_name!r}, not {cls.AGENT_NAME!r}"
            )
        agent = cls(**checkpoint["init_params"])
        agent.load_training_state(checkpoint)
        agent._ddrb_episodes_completed = int(checkpoint.get("ddrb_episodes_completed", 0))
        print(f"[Agent] Loaded Q-table checkpoint from {path} ({len(agent.q_table)} states)")
        return agent


# ── PyTorch DDQN Agent (from mario_rl_tutorial.ipynb) ─────────────────────

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torchvision import transforms as T
    from tensordict import TensorDict
    from torchrl.data import TensorDictReplayBuffer, LazyMemmapStorage
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class MarioNet(nn.Module):
    """Mini CNN structure for Mario RL (from notebook).
    
    Architecture: input -> (conv2d + relu) x 3 -> flatten -> (dense + relu) x 2 -> output
    """

    def __init__(self, input_dim: Tuple[int, int, int], output_dim: int):
        super().__init__()
        c, h, w = input_dim

        if h != 84:
            raise ValueError(f"Expecting input height: 84, got: {h}")
        if w != 84:
            raise ValueError(f"Expecting input width: 84, got: {w}")

        self.online = self._build_cnn(c, output_dim)
        self.target = self._build_cnn(c, output_dim)
        self.target.load_state_dict(self.online.state_dict())

        # Q_target parameters are frozen
        for p in self.target.parameters():
            p.requires_grad = False

    def forward(self, input: torch.Tensor, model: str = "online") -> torch.Tensor:
        if model == "online":
            return self.online(input)
        elif model == "target":
            return self.target(input)
        else:
            raise ValueError(f"Unknown model: {model}")

    def _build_cnn(self, c: int, output_dim: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_channels=c, out_channels=32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(3136, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim),
        )


class DuelingHead(nn.Module):
    """Split shared features into V(s) and A(s, a), recombined as Q = V + A - mean(A).

    Subtracting the mean advantage makes the split identifiable (Wang et al., 2016, eq. 9).
    """

    def __init__(self, in_features: int, output_dim: int, hidden: int = 512):
        super().__init__()
        self.value = nn.Sequential(
            nn.Linear(in_features, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.advantage = nn.Sequential(
            nn.Linear(in_features, hidden), nn.ReLU(), nn.Linear(hidden, output_dim)
        )

    def streams(self, features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return V(s) with shape (batch, 1) and the mean-centred A(s, a)."""
        advantage = self.advantage(features)
        return self.value(features), advantage - advantage.mean(dim=1, keepdim=True)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        value, advantage = self.streams(features)
        return value + advantage


class DuelingMarioNet(MarioNet):
    """MarioNet with the same convolutional trunk and a dueling head."""

    def _build_cnn(self, c: int, output_dim: int) -> nn.Sequential:
        # Everything up to and including Flatten; the head replaces the dense layers.
        trunk = list(super()._build_cnn(c, output_dim))[:-3]
        return nn.Sequential(*trunk, DuelingHead(3136, output_dim))

    def value_and_advantage(self, input: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """V(s) and mean-centred A(s, a) of the online network, for interpretability."""
        return self.online[-1].streams(self.online[:-1](input))


def _bilinear_source_indices(size: int, target: int = 84) -> np.ndarray:
    """Source indices that bilinear resizing (align_corners=False) can read."""
    centre = (np.arange(target) + 0.5) * (size / target) - 0.5
    # Nudge both ways so rounding inside torch can never pick an index we omitted.
    low = np.concatenate([np.floor(centre - 1e-3), np.floor(centre + 1e-3)])
    return np.unique(np.clip(np.concatenate([low, low + 1]), 0, size - 1)).astype(np.intp)


class TorchDQNAgent(RLAgent):
    """Double Deep Q-Network (DDQN) agent following mario_rl_tutorial.ipynb."""

    # Registry name, stored in checkpoints so they are reloaded with the right class.
    AGENT_NAME = "torch_dqn"
    NETWORK_CLASS = MarioNet

    def __init__(
        self,
        action_size: int,
        state_dim: Tuple[int, int, int] = (4, 84, 84),
        learning_rate: float = 0.00025,
        gamma: float = 0.99,
        exploration_rate: float = 1.0,
        exploration_decay: float = 0.9999988,
        exploration_min: float = 0.1,
        batch_size: int = 32,
        memory_size: int = 10000,
        burnin: int = 1000,
        learn_every: int = 3,
        sync_every: int = 10000,
        save_every: int = 100000,
        frame_skip: int = 1,
    ) -> None:
        super().__init__(action_size=action_size)
        
        if not TORCH_AVAILABLE:
            raise ImportError(
                "torch, torchvision, tensordict, and torchrl are required for TorchDQNAgent. "
                "Install them with: pip install torch torchvision tensordict torchrl"
            )

        self.state_dim = state_dim
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.exploration_rate = float(exploration_rate)
        self.exploration_decay = float(exploration_decay)
        self.exploration_min = float(exploration_min)
        self.batch_size = int(batch_size)
        self.burnin = int(burnin)
        self.learn_every = int(learn_every)
        self.sync_every = int(sync_every)
        self.save_every = int(save_every)
        self.memory_size = int(memory_size)
        if int(frame_skip) < 1:
            raise ValueError("frame_skip must be a positive integer")
        # Engine frames per decision. The agent does not skip frames itself: the
        # environment wrapper does. It is stored so a checkpoint is always evaluated
        # with the frame skip it was trained with.
        self.frame_skip = int(frame_skip)
        # curr_step counts decisions (act() calls), not engine frames.
        self.curr_step = 0
        # "stacked": last 4 distinct frames. "repeated": the legacy layout (one frame
        # copied 4 times) that checkpoints saved before frame stacking were trained on.
        self.frame_stack_mode = "stacked"
        self._stack: Optional[np.ndarray] = None
        self._act_obs: Optional[np.ndarray] = None

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._batch_indices = torch.arange(self.batch_size, device=self.device)
        self._last_preprocessed_obs: Optional[np.ndarray] = None
        # (next_obs, preprocessed) from the latest observe(), reused by the next act()
        self._next_preprocessed: Optional[Tuple[np.ndarray, np.ndarray]] = None
        # (height, width) → (rows, cols, scratch grayscale frame)
        self._resize_plans: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

        # Network
        self.net = self.NETWORK_CLASS(state_dim, action_size).float()
        self.net = self.net.to(device=self.device)

        # Optimizer and loss
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.learning_rate)
        self.loss_fn = torch.nn.SmoothL1Loss()

        # Replay buffer
        self.memory = TensorDictReplayBuffer(
            storage=LazyMemmapStorage(memory_size, device=torch.device("cpu"))
        )

    def _sampled_grayscale(self, arr: np.ndarray) -> Optional[np.ndarray]:
        """
        Grayscale frame of a large HxWxC image, filled only where the 84x84
        resize samples it (the other pixels are never read).

        Returns None when the shortcut does not apply: small frames, or frames
        that may use a 0-1 range, which needs every pixel to decide.
        """
        height, width = arr.shape[:2]
        if height < 336 or width < 336:
            return None
        plan = self._resize_plans.get((height, width))
        if plan is None:
            plan = (
                _bilinear_source_indices(height)[:, None],
                _bilinear_source_indices(width),
                np.zeros((height, width), dtype=np.float32),
            )
            self._resize_plans[(height, width)] = plan
        rows, cols, gray = plan
        rgb = arr[rows[:, 0]][:, cols, :3].astype(np.float32)
        sampled = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        if not sampled.max() > 1.0:
            return None
        gray[rows, cols] = sampled
        return gray

    def _preprocess_frame(self, obs: np.ndarray) -> np.ndarray:
        """Convert one observation to a single uint8 84x84 grayscale frame."""
        arr = np.asarray(obs)
        sampled_gray = None

        if arr.ndim == 1:
            raise ValueError(
                "TorchDQNAgent received a 1D feature vector observation. "
                "This CNN agent requires pixel observations (use obs_mode='rgb')."
            )

        if arr.ndim == 2:
            gray = arr.astype(np.float32)
        elif arr.ndim == 3:
            if arr.shape[-1] in (3, 4):
                sampled_gray = self._sampled_grayscale(arr)
                if sampled_gray is not None:
                    gray = sampled_gray
                else:
                    rgb = arr[..., :3].astype(np.float32)
                    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
            elif arr.shape[-1] == 1:
                gray = arr[..., 0].astype(np.float32)
            elif arr.shape[0] in (3, 4):
                chw = arr.astype(np.float32)
                gray = 0.299 * chw[0] + 0.587 * chw[1] + 0.114 * chw[2]
            elif arr.shape[0] == 1:
                gray = arr[0].astype(np.float32)
            else:
                raise ValueError(
                    f"Unsupported 3D observation shape for TorchDQNAgent: {arr.shape}. "
                    "Expected HxWxC or CxHxW image tensors."
                )
        else:
            raise ValueError(
                f"Unsupported observation rank for TorchDQNAgent: ndim={arr.ndim}, shape={arr.shape}"
            )

        frame = torch.from_numpy(np.ascontiguousarray(gray, dtype=np.float32))
        if sampled_gray is None and frame.max().item() <= 1.0:
            frame = frame * 255.0

        # Resize to the Atari-style 84x84 expected by MarioNet.
        frame = F.interpolate(
            frame.unsqueeze(0).unsqueeze(0),
            size=(84, 84),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0).squeeze(0)

        return frame.clamp(0, 255).to(torch.uint8).detach().cpu().numpy()

    def _preprocess_obs(self, obs: np.ndarray) -> np.ndarray:
        """Stack for the first observation of an episode: its frame filled 4 times."""
        frame = self._preprocess_frame(obs)
        return np.repeat(frame[None], self.state_dim[0], axis=0)

    def _push_frame(self, stack: Optional[np.ndarray], obs: np.ndarray) -> np.ndarray:
        """Stack after ``obs``: ``stack`` shifted one frame (oldest dropped) plus the new frame."""
        if stack is None or self.frame_stack_mode == "repeated":
            return self._preprocess_obs(obs)
        return np.concatenate([stack[1:], self._preprocess_frame(obs)[None]], axis=0)

    @staticmethod
    def _same_observation(a: np.ndarray, b: np.ndarray) -> bool:
        return a is b or (a.shape == b.shape and np.array_equal(a, b))

    def act(self, obs: np.ndarray) -> int:
        """Choose action using epsilon-greedy policy."""
        cached = self._next_preprocessed
        self._next_preprocessed = None
        if cached is not None and self._same_observation(cached[0], obs):
            # The training loop passes observe()'s next_obs straight back to act();
            # observe() already advanced the stack for it.
            obs_arr = cached[1]
        elif self._stack is not None and self._act_obs is obs:
            # act() called again for the observation it last saw: do not advance.
            obs_arr = self._stack
        else:
            # Training without observe() (evaluation) lands here too: the stack
            # advances once per new observation and reset() starts a new episode.
            obs_arr = self._push_frame(self._stack, obs)
        self._stack = obs_arr
        self._act_obs = obs
        self._last_preprocessed_obs = obs_arr

        # EXPLORE
        if np.random.rand() < self.exploration_rate:
            action_idx = np.random.randint(self.action_size)
        # EXPLOIT
        else:
            obs_tensor = torch.from_numpy(obs_arr).to(
                self.device, dtype=torch.float32, non_blocking=True
            ).unsqueeze(0) / 255.0
            with torch.no_grad():
                action_values = self.net(obs_tensor, model="online")
                action_idx = torch.argmax(action_values, axis=1).item()

        # Decay exploration rate
        self.exploration_rate *= self.exploration_decay
        self.exploration_rate = max(self.exploration_min, self.exploration_rate)

        # Increment step
        self.curr_step += 1
        return int(action_idx)

    def cache(self, state: np.ndarray, next_state: np.ndarray, action: int, reward: float, done: bool) -> None:
        """Store experience in replay buffer."""
        state = torch.from_numpy(state)
        next_state = torch.from_numpy(next_state)
        action = torch.tensor([action], dtype=torch.long)
        reward = torch.tensor([reward], dtype=torch.float32)
        done = torch.tensor([done], dtype=torch.bool)

        self.memory.add(
            TensorDict(
                {
                    "state": state,
                    "next_state": next_state,
                    "action": action,
                    "reward": reward,
                    "done": done,
                },
                batch_size=[],
            )
        )

    def recall(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample batch from replay buffer."""
        batch = self.memory.sample(self.batch_size).to(self.device)
        state, next_state, action, reward, done = (
            batch.get(key) for key in ("state", "next_state", "action", "reward", "done")
        )
        state = state.float() / 255.0
        next_state = next_state.float() / 255.0
        return state, next_state, action.squeeze(), reward.squeeze(), done.squeeze()

    def td_estimate(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Compute TD estimate: Q_online(s, a)."""
        current_Q = self.net(state, model="online")[self._batch_indices, action]
        return current_Q

    @torch.no_grad()
    def td_target(self, reward: torch.Tensor, next_state: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Compute TD target: r + γ * Q_target(s', argmax_a Q_online(s', a))."""
        next_state_Q = self.net(next_state, model="online")
        best_action = torch.argmax(next_state_Q, axis=1)
        next_Q = self.net(next_state, model="target")[self._batch_indices, best_action]
        return (reward + (1 - done.float()) * self.gamma * next_Q).float()

    def update_Q_online(self, td_estimate: torch.Tensor, td_target: torch.Tensor) -> float:
        """Update online network with loss: MSE(TD_estimate, TD_target)."""
        loss = self.loss_fn(td_estimate, td_target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return float(loss.item())

    def sync_Q_target(self) -> None:
        """Sync target network parameters with online network."""
        self.net.target.load_state_dict(self.net.online.state_dict())

    def learn(self) -> Tuple[Optional[float], Optional[float]]:
        """Perform one learning step."""
        # Sync networks
        if self.curr_step % self.sync_every == 0:
            self.sync_Q_target()

        # Burnin period: collect experiences before learning. The buffer length
        # (not curr_step) is what matters: a resumed run restores curr_step but
        # starts with an empty buffer.
        if len(self.memory) < max(1, min(self.burnin, self.memory_size)):
            return None, None

        # Only learn every N steps
        if self.curr_step % self.learn_every != 0:
            return None, None

        # Sample batch
        state, next_state, action, reward, done = self.recall()

        # Compute TD estimate and target
        td_est = self.td_estimate(state, action)
        td_tgt = self.td_target(reward, next_state, done)

        # Update online network
        loss = self.update_Q_online(td_est, td_tgt)

        return (float(td_est.mean().item()), loss)

    def observe(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Store experience and learn from it."""
        state = self._last_preprocessed_obs
        self._last_preprocessed_obs = None
        try:
            if state is None:
                state = self._push_frame(self._stack, obs)
            # next_state is state shifted by one frame plus the new frame.
            next_state = self._push_frame(state, next_obs)
        except ValueError as exc:
            warnings.warn(str(exc), RuntimeWarning)
            raise

        self._stack = next_state
        self._act_obs = None
        self._next_preprocessed = (next_obs, next_state)
        self.cache(state, next_state, action, reward, done)
        _, _ = self.learn()

    def reset(self) -> None:
        """Start a new episode: drop the frame stack so no frame leaks across episodes."""
        self._last_preprocessed_obs = None
        self._next_preprocessed = None
        self._stack = None
        self._act_obs = None

    def save(self, path: str) -> None:
        """Save agent checkpoint including network state, exploration rate, and init params."""
        if not path:
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        
        checkpoint = {
            "agent_name": self.AGENT_NAME,
            "model": self.net.state_dict(),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
            "ddrb_episodes_completed": getattr(self, "_ddrb_episodes_completed", 0),
            "frame_skip": self.frame_skip,
            "frame_stack_mode": self.frame_stack_mode,
            # Store init parameters for proper reconstruction
            "init_params": {
                "action_size": self.action_size,
                "state_dim": self.state_dim,
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "gamma": self.gamma,
                "exploration_decay": self.exploration_decay,
                "exploration_min": self.exploration_min,
                "batch_size": self.batch_size,
                "burnin": self.burnin,
                "learn_every": self.learn_every,
                "sync_every": self.sync_every,
                "save_every": self.save_every,
                "frame_skip": self.frame_skip,
            }
        }
        
        tmp_path = f"{path}.tmp"
        try:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, path)
            print(f"[Agent] Saved DDQN checkpoint to {path} at step {self.curr_step}")
        except Exception as e:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except Exception:
                pass
            print(f"[Agent] ERROR saving checkpoint to {path}: {e}")
            raise

    @classmethod
    def load(cls, path: str) -> "TorchDQNAgent":
        """Load agent from checkpoint with all parameters restored."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        
        checkpoint = torch.load(path, map_location="cpu")
        # Checkpoints saved before agent_name existed are all torch_dqn.
        saved_name = checkpoint.get("agent_name", "torch_dqn")
        if saved_name != cls.AGENT_NAME:
            raise ValueError(
                f"Checkpoint {path} belongs to agent {saved_name!r}, not {cls.AGENT_NAME!r}"
            )
        init_params = checkpoint.get("init_params", {})
        
        # Reconstruct agent with saved parameters
        agent = cls(**init_params)
        
        # Restore network weights
        if "model" in checkpoint:
            agent.net.load_state_dict(checkpoint["model"])
        
        # Restore training state
        if "exploration_rate" in checkpoint:
            agent.exploration_rate = float(checkpoint["exploration_rate"])
        if "curr_step" in checkpoint:
            agent.curr_step = int(checkpoint["curr_step"])
        agent._ddrb_episodes_completed = int(checkpoint.get("ddrb_episodes_completed", 0))
        # Checkpoints saved before frame stacking were trained on one frame repeated 4
        # times; keep feeding them that layout. They also predate frame_skip (1).
        agent.frame_stack_mode = str(checkpoint.get("frame_stack_mode", "repeated"))
        
        print(f"[Agent] Loaded DDQN checkpoint from {path} (step {agent.curr_step})")
        return agent

    def training_state(self) -> Dict[str, Any]:
        """Everything but the replay buffer needed to continue training this agent."""
        return {
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
            "frame_stack_mode": self.frame_stack_mode,
        }

    def load_training_state(self, state: Dict[str, Any]) -> None:
        """Restore :meth:`training_state`. The replay buffer stays empty (it is not saved)."""
        self.net.load_state_dict(state["net"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.exploration_rate = float(state["exploration_rate"])
        self.curr_step = int(state["curr_step"])
        self.frame_stack_mode = str(state.get("frame_stack_mode", "stacked"))
        self.reset()


class CNNDuelingDDQNAgent(TorchDQNAgent):
    """Dueling Double DQN on stacked pixels.

    Only the network differs from :class:`TorchDQNAgent`, which already uses the Double
    DQN target, so comparing the two isolates the effect of the dueling head.
    """

    AGENT_NAME = "cnn_ddqn_dueling"
    NETWORK_CLASS = DuelingMarioNet


class LinearSarsaAgent(RLAgent):
    """On-policy linear control: true online SARSA(lambda) over named binary features.

    ``Q(s, a)`` is the sum of the weights ``w[a, i]`` of the features ``i`` active in ``s`` (see
    ``linear_features``), so every weight can be read directly. Unlike the DQN agents there is
    no replay buffer, target network or max operator: each transition is learned once, in order,
    towards the value of the action the epsilon-greedy policy actually takes next.

    The update is true online SARSA(lambda) with dutch traces (van Seijen & Sutton, 2014).
    ``learning_rate`` is divided by the number of active features, so it is the fraction of the
    error corrected for the current state whatever the number of tiles in view.
    """

    AGENT_NAME = "linear_sarsa_fa"
    OBS_MODE = "features_layers"

    def __init__(
        self,
        action_size: int,
        learning_rate: float = 0.05,
        gamma: float = 0.99,
        trace_decay: float = 0.9,
        exploration_rate: float = 1.0,
        exploration_decay: float = 0.9999988,
        exploration_min: float = 0.1,
        frame_skip: int = 1,
    ) -> None:
        super().__init__(action_size=int(action_size))
        if self.action_size != len(ACTION_MEANINGS):
            raise ValueError(
                f"linear_sarsa_fa supports the {len(ACTION_MEANINGS)} protocol actions, "
                f"got action_size={action_size}"
            )
        if not 0 < learning_rate <= 1:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0 <= trace_decay <= 1:
            raise ValueError("trace_decay must be in [0, 1]")
        if int(frame_skip) < 1:
            raise ValueError("frame_skip must be a positive integer")
        self.learning_rate = float(learning_rate)
        self.gamma = float(gamma)
        self.trace_decay = float(trace_decay)
        self.exploration_rate = float(exploration_rate)
        self.exploration_decay = float(exploration_decay)
        self.exploration_min = float(exploration_min)
        # As in TorchDQNAgent: applied by the environment wrapper, stored for evaluation.
        self.frame_skip = int(frame_skip)
        # curr_step counts decisions (act() calls), not engine frames.
        self.curr_step = 0
        self.weights = np.zeros((self.action_size, linear_features.N_FEATURES), dtype=np.float64)
        self._traces = np.zeros_like(self.weights)
        self.reset()

    def reset(self) -> None:
        """Start a new episode: no trace, pending action or held jump crosses episodes."""
        self._traces.fill(0.0)
        self._q_old = 0.0
        self._jump_held = False
        self._active: Optional[np.ndarray] = None
        # (next_obs, its active features, next action) chosen by observe() for the next act()
        self._pending: Optional[Tuple[np.ndarray, np.ndarray, int]] = None

    def q_values(self, active: np.ndarray) -> np.ndarray:
        """Q(s, .) for a state given by its active feature indices."""
        return self.weights[:, active].sum(axis=1)

    def _select_action(self, active: np.ndarray) -> int:
        """Epsilon-greedy with random tie-breaking (all Q-values start equal)."""
        if np.random.rand() < self.exploration_rate:
            action = int(np.random.randint(self.action_size))
        else:
            q = self.q_values(active)
            best = np.flatnonzero(q == q.max())
            action = int(best[0] if best.size == 1 else np.random.choice(best))
        self.exploration_rate = max(
            self.exploration_min, self.exploration_rate * self.exploration_decay
        )
        return action

    def act(self, obs: np.ndarray) -> int:
        pending, self._pending = self._pending, None
        if pending is not None and (pending[0] is obs or np.array_equal(pending[0], obs)):
            # SARSA already committed to this action when it used it in the last update.
            _, self._active, action = pending
        else:
            if pending is not None:  # the sequence was broken: do not credit earlier states
                self._traces.fill(0.0)
                self._q_old = 0.0
            self._active = linear_features.active_features(obs, self._jump_held)
            action = self._select_action(self._active)
        self._jump_held = action in _JUMP_ACTIONS
        self.curr_step += 1
        return action

    def observe(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Choose the next action and update the weights from (s, a, r, s', a')."""
        if self._active is None:
            raise RuntimeError("LinearSarsaAgent.observe() must follow act() on the same state")
        active, self._active = self._active, None
        action = int(action)
        self._jump_held = action in _JUMP_ACTIONS

        q = float(self.weights[action, active].sum())
        q_next = 0.0
        if not done:
            next_active = linear_features.active_features(next_obs, self._jump_held)
            next_action = self._select_action(next_active)
            q_next = float(self.weights[next_action, next_active].sum())
            self._pending = (next_obs, next_active, next_action)

        alpha = self.learning_rate / active.size
        delta = float(reward) + self.gamma * q_next - q
        if not np.isfinite(delta):
            raise FloatingPointError("linear_sarsa_fa diverged: lower learning_rate")
        traces = self._traces
        decay = self.gamma * self.trace_decay
        trace_dot_x = float(traces[action, active].sum())
        traces *= decay
        traces[action, active] += alpha * (1.0 - decay * trace_dot_x)
        self.weights += (delta + q - self._q_old) * traces
        self.weights[action, active] -= alpha * (q - self._q_old)
        self._q_old = q_next
        if done:
            traces.fill(0.0)

    def top_weights(self, action: int, n: int = 10) -> List[Tuple[str, float]]:
        """The ``n`` largest-magnitude weights of an action as (feature name, weight)."""
        row = self.weights[action]
        order = np.argsort(-np.abs(row), kind="stable")[:n]
        return [(linear_features.feature_name(i), float(row[i])) for i in order]

    def get_snapshot_metadata(self) -> Dict[str, Any]:
        metadata = super().get_snapshot_metadata()
        metadata.update({
            "is_trainable": True,
            "agent_family": "linear_rl",
            "framework_backend": "numpy",
            "observation_contract": {
                "obs_mode": self.OBS_MODE,
                "shape": [linear_features.OBS_SIZE],
                "preprocessing": linear_features.FEATURE_SET,
            },
            "action_space": {"num_actions": self.action_size, "frame_skip": self.frame_skip},
            "function_approximation": {
                "algorithm": "true_online_sarsa_lambda",
                "feature_set": linear_features.FEATURE_SET,
                "feature_groups": dict(linear_features.FEATURE_GROUPS),
                "contexts": list(linear_features.CONTEXTS),
                "num_features": linear_features.N_FEATURES,
                "num_weights": int(self.weights.size),
                "nonzero_weights": int(np.count_nonzero(self.weights)),
                "weight_l2_norm": float(np.linalg.norm(self.weights)),
            },
            "execution_device": "cpu",
        })
        return metadata

    def save(self, path: str) -> None:
        """Save weights, exploration state and constructor parameters."""
        if not path:
            return
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        checkpoint = {
            "agent_name": self.AGENT_NAME,
            "feature_set": linear_features.FEATURE_SET,
            "weights": torch.from_numpy(self.weights.copy()),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
            "ddrb_episodes_completed": getattr(self, "_ddrb_episodes_completed", 0),
            "init_params": {
                "action_size": self.action_size,
                "learning_rate": self.learning_rate,
                "gamma": self.gamma,
                "trace_decay": self.trace_decay,
                "exploration_decay": self.exploration_decay,
                "exploration_min": self.exploration_min,
                "frame_skip": self.frame_skip,
            },
        }
        tmp_path = f"{path}.tmp"
        try:
            torch.save(checkpoint, tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise
        print(f"[Agent] Saved linear SARSA checkpoint to {path} at step {self.curr_step}")

    @classmethod
    def load(cls, path: str) -> "LinearSarsaAgent":
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        checkpoint = torch.load(path, map_location="cpu")
        saved_name = checkpoint.get("agent_name", "torch_dqn")
        if saved_name != cls.AGENT_NAME:
            raise ValueError(
                f"Checkpoint {path} belongs to agent {saved_name!r}, not {cls.AGENT_NAME!r}"
            )
        agent = cls(**checkpoint["init_params"])
        agent.load_training_state(checkpoint)
        agent._ddrb_episodes_completed = int(checkpoint.get("ddrb_episodes_completed", 0))
        print(f"[Agent] Loaded linear SARSA checkpoint from {path} (step {agent.curr_step})")
        return agent

    def training_state(self) -> Dict[str, Any]:
        """Everything needed to continue training from an episode boundary."""
        return {
            "feature_set": linear_features.FEATURE_SET,
            "weights": torch.from_numpy(self.weights.copy()),
            "exploration_rate": self.exploration_rate,
            "curr_step": self.curr_step,
        }

    def load_training_state(self, state: Dict[str, Any]) -> None:
        if state["feature_set"] != linear_features.FEATURE_SET:
            raise ValueError(
                f"Weights were trained on feature set {state['feature_set']!r}; "
                f"this code computes {linear_features.FEATURE_SET!r}"
            )
        weights = state["weights"].numpy()
        if weights.shape != self.weights.shape:
            raise ValueError(f"Expected weights {self.weights.shape}, got {weights.shape}")
        self.weights = weights.astype(np.float64, copy=True)
        self.exploration_rate = float(state["exploration_rate"])
        self.curr_step = int(state["curr_step"])
        self.reset()


def load_benchmark_checkpoint(path: str) -> Union[TorchDQNAgent, LinearSarsaAgent, TabularQAgent]:
    """Load a train-classic checkpoint with the agent class that wrote it."""
    name = torch.load(path, map_location="cpu").get("agent_name", "torch_dqn")
    for agent_class in (TorchDQNAgent, CNNDuelingDDQNAgent, LinearSarsaAgent, TabularQAgent):
        if agent_class.AGENT_NAME == name:
            return agent_class.load(path)
    raise ValueError(f"Checkpoint {path} belongs to unknown agent {name!r}")


def capture_rng_state() -> Dict[str, Any]:
    """Python, NumPy, Torch (and CUDA, if present) random generator states."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
    }
    if TORCH_AVAILABLE:
        state["torch"] = torch.get_rng_state()
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    if TORCH_AVAILABLE and "torch" in state:
        torch.set_rng_state(state["torch"])
        if "cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda"])


class MLAgentManager:
    """Registry and factory for Mario RL agents."""

    def __init__(self) -> None:
        self._registry: Dict[str, Callable[..., RLAgent]] = {}

    def register(self, name: str, builder: Callable[..., RLAgent]) -> None:
        self._registry[name] = builder

    def create(self, name: str, *args: Any, **kwargs: Any) -> RLAgent:
        if name not in self._registry:
            raise KeyError(f"Unknown agent '{name}'. Available: {list(self._registry)}")
        return self._registry[name](*args, **kwargs)

    def list_agents(self) -> List[str]:
        return list(self._registry.keys())


AGENT_MANAGER = MLAgentManager()
AGENT_MANAGER.register("random", lambda action_size, **kwargs: RandomAgent(action_size))
AGENT_MANAGER.register(
    "tabular_q",
    lambda action_size, **kwargs: TabularQAgent(action_size, **kwargs),
)

# Register DDQN agents if PyTorch is available
if TORCH_AVAILABLE:
    AGENT_MANAGER.register(
        "torch_dqn",
        lambda action_size, **kwargs: TorchDQNAgent(action_size, **kwargs),
    )
    AGENT_MANAGER.register(
        "cnn_ddqn_dueling",
        lambda action_size, **kwargs: CNNDuelingDDQNAgent(action_size, **kwargs),
    )
    # NumPy only, but its checkpoints use the torch format of the shared pipeline.
    AGENT_MANAGER.register(
        "linear_sarsa_fa",
        lambda action_size, **kwargs: LinearSarsaAgent(action_size, **kwargs),
    )


def run_training_loop(
    env: Union[gym.Env, Callable[[], gym.Env]],
    agent: RLAgent,
    n_episodes: int = 100,
    max_steps: Optional[int] = None,
    render: bool = False,
    render_last: bool = False,
    verbose: bool = False,
    batch_size: int = 1,
    history_path: str = "",
    checkpoint_path: str = "",
    debug: bool = False,
    trace_tag: str = "",
    registry: Optional[ArtifactRegistry] = None,
    execution_config: Optional[ExecutionConfig] = None,
    checkpoint_manager: Optional[CheckpointManager] = None,
    experiment_store: Optional[Any] = None,
    evaluation_stage: str = "exploratory",
    split_role: Optional[str] = None,
    on_episode_end: Optional[Callable[[Dict[str, Any]], None]] = None,
    initial_env_steps: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run ``n_episodes`` episodes.

    ``steps`` in each record counts agent decisions (act() calls); ``engine_frames``
    counts the engine frames those decisions spanned (they differ when the env
    repeats actions, see ``FrameSkipWrapper``). ``total_env_steps`` in the experiment
    store is in engine frames. ``initial_env_steps`` overrides its starting value
    (default: ``agent.curr_step``, which equals engine frames without a frame skip).
    ``on_episode_end`` receives each finished record (with ``global_episode`` and
    ``total_env_steps``) after it has been stored, e.g. to write resume files.
    """
    results: List[Dict[str, Any]] = []
    history = TrainingHistory()
    resolved_config = execution_config or ExecutionConfig.resolve(mode="training")
    if execution_config is None:
        resolved_config.apply_seed()
    if registry is None:
        registry = ArtifactRegistry(DEFAULT_REGISTRY_PATH)
    if batch_size <= 0:
        batch_size = 1

    if history_path:
        print(f"[Training] Will save history to {history_path}")
    if checkpoint_path:
        print(f"[Training] Will save checkpoints to {checkpoint_path}")

    is_factory = callable(env)
    current_env = env() if is_factory else env
    episode_env = current_env
    episode_offset = int(getattr(agent, "_ddrb_episodes_completed", 0))
    total_env_steps = int(
        getattr(agent, "curr_step", 0) if initial_env_steps is None else initial_env_steps
    )
    active_snapshot = None
    experiment_run_id = resolved_config.run_id or str(uuid.uuid4())
    store_split_role = split_role or {
        "training": "train", "validation": "val",
        "testing": "test", "inference": "test",
    }.get(resolved_config.mode, "train")
    if experiment_store is not None:
        from .schema.integration import backend_name, make_experiment_run, make_player_snapshot

        source_environment = backend_name(episode_env)
        store_agent_id = f"{resolved_config.agent_name or type(agent).__name__}:{resolved_config.case_id or 'default'}"
        experiment_store.upsert_run(make_experiment_run(
            run_id=experiment_run_id,
            case_id=resolved_config.case_id,
            evaluation_stage=evaluation_stage,
            training_env_backend=source_environment,
            agent_init_seed=resolved_config.seed_used,
            env_seed=resolved_config.seed_used,
        ))
        previous = experiment_store.latest_snapshot(store_agent_id)
        active_snapshot = make_player_snapshot(
            agent,
            agent_name=resolved_config.agent_name or type(agent).__name__,
            agent_id=store_agent_id,
            source_environment=source_environment,
            episodes_completed=episode_offset,
            total_env_steps=total_env_steps,
            seed=resolved_config.seed_used,
            trigger="initial",
            parent_snapshot_id=previous.player_snapshot_id if previous else None,
        )
        experiment_store.upsert_snapshot(active_snapshot)

    for episode in range(1, n_episodes + 1):
        episode_started = time.perf_counter()
        episode_steps_start = total_env_steps
        if debug and episode % 50 == 0:
            # periodically print some stats about Q-table size
            try:
                q_count = len(getattr(agent, "q_table", {}))
                print(f"[Debug] Episode {episode}: Q-table states={q_count}")
            except Exception:
                pass
        if episode > 1 and is_factory:
            if hasattr(episode_env, "close"):
                try:
                    episode_env.close()
                except Exception:
                    pass
            episode_env = env()

        if hasattr(episode_env, "set_auto_render"):
            if render_last:
                episode_env.set_auto_render(episode % batch_size == 0)
            else:
                episode_env.set_auto_render(render)

        agent.attach_env(episode_env)
        obs, _ = episode_env.reset()
        agent.reset()
        total_reward = 0.0
        steps = 0
        engine_frames = 0
        done = False
        truncated = False

        # debug tracking state for first few steps
        debug_tracked = None

        while not (done or truncated):
            action = agent.act(np.asarray(obs))

            # capture pre-update Q-values for debug
            if debug and debug_tracked is None:
                try:
                    state_enc = None
                    if hasattr(agent, "q_table"):
                        state_enc = agent._state
                    q_before = None
                    if state_enc is not None and hasattr(agent, "q_table"):
                        q_before = np.copy(agent.q_table.get(state_enc, np.zeros(agent.action_size, dtype=np.float32)))
                    debug_tracked = (state_enc, q_before)
                    print(f"[Debug] Episode {episode} step {steps}: obs_shape={np.asarray(obs).shape} encoded={state_enc}")
                except Exception as e:
                    print(f"[Debug] Pre-update debug failed: {e}")

            next_obs, reward, done, truncated, info = episode_env.step(action)
            agent.observe(np.asarray(obs), action, float(reward), np.asarray(next_obs), done or truncated)

            # capture post-update Q-values and print delta
            if debug and debug_tracked is not None:
                try:
                    state_enc, q_before = debug_tracked
                    if state_enc is not None and hasattr(agent, "q_table"):
                        q_after = agent.q_table.get(state_enc, None)
                        if q_after is not None and q_before is not None:
                            delta = q_after - q_before
                            print(f"[Debug] Q-delta for state {state_enc} action {action}: {delta}")
                            # only track first state's first delta
                            debug_tracked = None
                except Exception as e:
                    print(f"[Debug] Post-update debug failed: {e}")

            total_reward += float(reward)
            steps += 1
            frames = int(info.get("frames_executed", 1)) if isinstance(info, dict) else 1
            engine_frames += frames
            total_env_steps += frames
            obs = next_obs

            if max_steps is not None and steps >= max_steps:
                break

        episode_record = {
            "episode": episode,
            "total_reward": total_reward,
            "steps": steps,
            "engine_frames": engine_frames,
            "done": done,
            "truncated": truncated,
            "info": info,
        }
        if trace_tag:
            episode_record["trace_tag"] = trace_tag
        completed_episodes = episode_offset + episode
        episode_record["global_episode"] = completed_episodes
        episode_record["total_env_steps"] = total_env_steps
        results.append(episode_record)
        history.append(episode_record)
        agent._ddrb_episodes_completed = completed_episodes
        if experiment_store is not None and active_snapshot is not None:
            from .schema.integration import make_player_snapshot, record_episode

            info_dict = info if isinstance(info, dict) else {}
            episode_info = info_dict.get("episode", info_dict)
            record_episode(
                experiment_store,
                run_id=experiment_run_id,
                agent_name=resolved_config.agent_name or type(agent).__name__,
                evaluation_stage=evaluation_stage,
                mode=resolved_config.mode,
                split_role=store_split_role,
                snapshot=active_snapshot,
                env=episode_env,
                info=episode_info if isinstance(episode_info, dict) else {},
                episode_index=completed_episodes - 1,
                total_env_steps_start=episode_steps_start,
                total_env_steps_end=total_env_steps,
                episodes_completed_end=completed_episodes,
                episode_seconds=time.perf_counter() - episode_started,
                total_reward=total_reward,
                steps=steps,
                terminated=done,
                truncated=truncated,
                seed=(resolved_config.seed_used + completed_episodes - 1)
                if resolved_config.seed_used is not None else None,
                batch_index=(completed_episodes - 1) // max(1, batch_size),
            )

        if experiment_store is not None and completed_episodes % 1000 == 0:
            checkpoint_uri = ""
            if checkpoint_path or checkpoint_manager is not None:
                base_path = checkpoint_path or str(checkpoint_manager.checkpoint_path(
                    resolved_config.agent_name or "unknown", resolved_config.case_id
                ))
                checkpoint_uri = f"{base_path}.episode_{completed_episodes}"
                agent.save(checkpoint_uri)
            checkpoint_hash = (
                hashlib.sha256(Path(checkpoint_uri).read_bytes()).hexdigest()
                if checkpoint_uri else None
            )
            active_snapshot = make_player_snapshot(
                agent,
                agent_name=resolved_config.agent_name or type(agent).__name__,
                agent_id=store_agent_id,
                source_environment=source_environment,
                episodes_completed=completed_episodes,
                total_env_steps=total_env_steps,
                seed=resolved_config.seed_used,
                trigger="checkpoint_1000_ep",
                parent_snapshot_id=active_snapshot.player_snapshot_id,
                checkpoint_uri=checkpoint_uri or None,
                checkpoint_hash=checkpoint_hash,
            )
            experiment_store.upsert_snapshot(active_snapshot)
        elif (
            experiment_store is not None
            and completed_episodes % 500 == 0
            and episode < n_episodes
        ):
            active_snapshot = make_player_snapshot(
                agent,
                agent_name=resolved_config.agent_name or type(agent).__name__,
                agent_id=store_agent_id,
                source_environment=source_environment,
                episodes_completed=completed_episodes,
                total_env_steps=total_env_steps,
                seed=resolved_config.seed_used,
                trigger="periodic_500_ep",
                parent_snapshot_id=active_snapshot.player_snapshot_id,
            )
            experiment_store.upsert_snapshot(active_snapshot)

        if history_path:
            history.save(history_path)

        if on_episode_end is not None:
            on_episode_end(episode_record)

        if verbose:
            print(
                f"Episode {completed_episodes}/{episode_offset + n_episodes}: "
                f"reward={total_reward:.2f}, decisions={steps}, "
                f"engine_frames={engine_frames}, done={done}, truncated={truncated}"
            )

    # Checkpoint updates happen exactly once, here, on run completion (not
    # mid-run) so a crash mid-training never leaves a half-updated lineage.
    if checkpoint_manager is not None:
        checkpoint_manager.save(
            agent,
            agent_name=resolved_config.agent_name or "unknown",
            case_id=resolved_config.case_id,
            run_id=resolved_config.run_id,
            mode=resolved_config.mode,
            config_hash=resolved_config.config_hash(),
            metrics={"episodes": n_episodes},
        )
    elif checkpoint_path:
        agent.save(checkpoint_path)
        registry.register(
            artifact_kind="checkpoint",
            artifact_path=checkpoint_path,
            case_id=resolved_config.case_id,
            run_id=resolved_config.run_id,
            agent_name=resolved_config.agent_name or "unknown",
            mode=resolved_config.mode,
            metrics={"episodes": n_episodes},
            config_hash=resolved_config.config_hash(),
        )

    if experiment_store is not None and active_snapshot is not None:
        last_completed = episode_offset + n_episodes
        snapshot_is_current = active_snapshot.training_state.episodes_completed == last_completed
        if not snapshot_is_current:
            checkpoint_uri = checkpoint_path
            if checkpoint_manager is not None:
                checkpoint_uri = str(checkpoint_manager.checkpoint_path(
                    resolved_config.agent_name or "unknown", resolved_config.case_id
                ))
            checkpoint_hash = (
                hashlib.sha256(Path(checkpoint_uri).read_bytes()).hexdigest()
                if checkpoint_uri and Path(checkpoint_uri).is_file() else None
            )
            active_snapshot = make_player_snapshot(
                agent,
                agent_name=resolved_config.agent_name or type(agent).__name__,
                agent_id=store_agent_id,
                source_environment=source_environment,
                episodes_completed=last_completed,
                total_env_steps=total_env_steps,
                seed=resolved_config.seed_used,
                trigger="light_cycle_end" if last_completed % 1000 else "final",
                parent_snapshot_id=active_snapshot.player_snapshot_id,
                checkpoint_uri=checkpoint_uri or None,
                checkpoint_hash=checkpoint_hash,
                light=bool(last_completed % 1000),
            )
            experiment_store.upsert_snapshot(active_snapshot)

    agent.detach_env()
    return results


def evaluate_agent(env: gym.Env, agent: RLAgent, n_episodes: int = 10) -> Dict[str, float]:
    history = run_training_loop(env, agent, n_episodes=n_episodes, render=False, verbose=False)
    rewards = [entry["total_reward"] for entry in history]
    return {
        "episodes": len(rewards),
        "mean_reward": float(np.mean(rewards)) if rewards else 0.0,
        "min_reward": float(np.min(rewards)) if rewards else 0.0,
        "max_reward": float(np.max(rewards)) if rewards else 0.0,
    }
