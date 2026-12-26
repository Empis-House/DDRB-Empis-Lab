"""Load the SQLite experiment database into tidy pandas tables.

The database stores a few relational columns plus a JSON ``payload`` per row.
Fields are pulled out *inside SQLite* with ``json_extract`` (fast, no Python
loop), driven by the declarative maps below. To expose a new payload field,
add it to ``extra_episode_fields`` in the config -- no code change needed.
"""
from __future__ import annotations

import re
import sqlite3
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# column name -> JSON path inside performances.payload
EPISODE_FIELDS: dict[str, str] = {
    "batch_index": "$.batch_index",
    "distribution_split": "$.execution_context.distribution_split",
    "level_selection_policy": "$.execution_context.level_selection_policy",
    "env_reset_seed": "$.execution_context.env_reset_seed",
    "env_steps_start": "$.inline_player_state.total_env_steps_start",
    "env_steps_end": "$.inline_player_state.total_env_steps_end",
    "epsilon_at_episode": "$.inline_player_state.epsilon_at_episode",
    "steps_taken": "$.env_performance.steps_taken",
    "wall_clock_seconds": "$.env_performance.wall_clock_seconds",
    "ms_per_step": "$.env_performance.ms_per_step",
    "progress_tiles": "$.env_performance.progress_tiles",
    "progress_max_tiles": "$.env_performance.progress_max_tiles",
    "progress_ratio_payload": "$.env_performance.progress_ratio",
    "rc_progress": "$.env_performance.protocol_reward_components.progress",
    "rc_coins": "$.env_performance.protocol_reward_components.coins",
    "rc_step_penalty": "$.env_performance.protocol_reward_components.step_penalty",
    "rc_win_bonus": "$.env_performance.protocol_reward_components.win_bonus",
    "rc_death_penalty": "$.env_performance.protocol_reward_components.death_penalty",
    "coins_collected": "$.env_performance.coins_collected",
    "termination_reason": "$.posteriori_outcome.termination_reason",
    "terminated": "$.posteriori_outcome.terminated",
    "truncated": "$.posteriori_outcome.truncated",
    "clear": "$.posteriori_outcome.clear",
    "death": "$.posteriori_outcome.death",
    "reward_efficiency": "$.posteriori_ddrb_delta.reward_efficiency",
    # protocol metadata: needed to verify that episodes are comparable at all
    "env_backend": "$.environment_spec.env_backend",
    "max_steps_cap": "$.environment_spec.max_steps_cap",
    "pixels_per_tile": "$.environment_spec.pixels_per_tile",
    "reward_protocol_version": "$.environment_spec.reward_protocol_version",
}
# payload keys that merely duplicate relational columns (not reported as schema drift)
DUPLICATED_PAYLOAD_KEYS = {
    "performance_id", "run_id", "episode_index", "player_snapshot_id", "level_id",
    "execution_context.mode", "execution_context.split_role",
    "env_performance.protocol_reward_total", "inline_player_state.episodes_completed_end",
}
SNAPSHOT_FIELDS = {
    "agent_family": "$.agent_family",
    "agent_init_seed": "$.agent_init_seed",
    "total_env_steps": "$.training_state.total_env_steps",
    "current_epsilon": "$.training_state.current_epsilon",
    "checkpoint_uri": "$.snapshot_cadence_info.checkpoint_uri",
    "is_frozen": "$.training_provenance.is_frozen",
}
RUN_FIELDS = {
    "agent_init_seed": "$.agent_init_seed",
    "env_seed": "$.env_seed",
    "created_at_utc": "$.created_at_utc",
}
LEVEL_FIELDS = {
    "source_type": "$.origin.source_type",
    "generator_name": "$.origin.generator_name",
    "max_theoretical_progress_tiles": "$.ddrb_economy_challenge.max_theoretical_progress_tiles",
}
BOOL_COLS = ["terminated", "truncated", "clear", "death"]

_NAME = re.compile(r"^[A-Za-z_]\w*$")
_PATH = re.compile(r"^\$(\.[A-Za-z_]\w*|\[\d+\])+$")


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open read-only. Falls back to ``immutable=1`` for read-only file systems."""
    p = Path(db_path).resolve()
    if not p.exists():
        raise FileNotFoundError(p)
    last = None
    for query in ("mode=ro", "mode=ro&immutable=1"):
        try:
            con = sqlite3.connect(f"file:{p}?{query}", uri=True)
            con.execute("SELECT count(*) FROM sqlite_master").fetchone()
            con.execute("SELECT json_extract('{\"a\":1}', '$.a')").fetchone()  # JSON1 present?
            return con
        except sqlite3.OperationalError as exc:
            last = exc
    raise RuntimeError(f"Cannot open {p} (needs SQLite with JSON1): {last}")


def _select(alias: str, fields: dict[str, str]) -> str:
    parts = []
    for name, path in fields.items():
        if not _NAME.match(name) or not _PATH.match(path):
            raise ValueError(f"Unsafe field spec: {name!r} -> {path!r}")
        parts.append(f"json_extract({alias}.payload, '{path}') AS {name}")
    return ",\n  ".join(parts)


def load_tables(con: sqlite3.Connection, cfg: dict) -> dict[str, pd.DataFrame]:
    fields = {**EPISODE_FIELDS, **cfg.get("extra_episode_fields", {})}
    episodes = pd.read_sql_query(
        f"""SELECT p.performance_id, p.run_id, p.agent_name, p.evaluation_stage,
                   p.episode_index, p.evaluation_mode, p.split_role, p.level_id,
                   p.player_snapshot_id, p.seed, p.progress_ratio AS progress_ratio_col,
                   p.protocol_reward_total,
                   {_select('p', fields)}
            FROM performances p""", con)
    snapshots = pd.read_sql_query(
        f"""SELECT s.player_snapshot_id, s.agent_id, s.agent_name, s.episodes_completed,
                   s.parent_snapshot_id, {_select('s', SNAPSHOT_FIELDS)}
            FROM player_snapshots s""", con)
    runs = pd.read_sql_query(
        f"""SELECT r.run_id, r.case_id, r.evaluation_stage, r.training_env_backend,
                   {_select('r', RUN_FIELDS)} FROM experiment_runs r""", con)
    levels = pd.read_sql_query(
        f"""SELECT l.level_id, {_select('l', LEVEL_FIELDS)}, l.payload AS payload
            FROM levels l""", con)

    for c in BOOL_COLS:
        episodes[c] = episodes[c].fillna(0).astype(bool)
    for c in [c for c in episodes.columns if c not in
              {"performance_id", "run_id", "agent_name", "evaluation_stage", "evaluation_mode",
               "split_role", "level_id", "player_snapshot_id", "distribution_split",
               "level_selection_policy", "termination_reason", "env_backend",
               "reward_protocol_version", *BOOL_COLS}]:
        episodes[c] = pd.to_numeric(episodes[c], errors="coerce")

    # attach agent family / checkpoint (via the evaluated snapshot) and run metadata
    episodes = episodes.merge(
        snapshots[["player_snapshot_id", "agent_family", "checkpoint_uri"]],
        on="player_snapshot_id", how="left")
    episodes["agent_family"] = episodes["agent_family"].fillna("unknown")
    episodes = episodes.merge(runs[["run_id", "agent_init_seed"]], on="run_id", how="left")
    return {"episodes": episodes, "snapshots": snapshots, "runs": runs, "levels": levels}


def schema_census(con: sqlite3.Connection, cfg: dict) -> pd.DataFrame:
    """Sample payloads and report JSON keys that are not loaded / always null.

    Used to detect schema drift as the experiment grows (e.g. when
    ``player_behavior_metrics`` starts being populated).
    """
    import json
    n = int(cfg.get("schema_census_rows", 2000))
    seen: dict[str, list] = {}

    def flat(o, pre=""):
        if isinstance(o, dict):
            if not o and pre:
                yield pre[:-1], "<empty dict>"
            for k, v in o.items():
                yield from flat(v, f"{pre}{k}.")
        else:
            yield pre[:-1], o

    rows = con.execute("SELECT payload FROM performances ORDER BY random() LIMIT ?", (n,)).fetchall()
    for (payload,) in rows:
        for k, v in flat(json.loads(payload)):
            s = seen.setdefault(k, [0, 0, set()])
            s[0] += 1
            s[1] += v is None or v == "<empty dict>"
            if len(s[2]) < 20:
                s[2].add(json.dumps(v, sort_keys=True))
    loaded = {p[2:] for p in {**EPISODE_FIELDS, **cfg.get("extra_episode_fields", {})}.values()}
    loaded |= DUPLICATED_PAYLOAD_KEYS
    out = pd.DataFrame([{"json_key": k, "n_seen": a, "share_null": b / a, "n_distinct": len(u),
                         "loaded": k in loaded} for k, (a, b, u) in sorted(seen.items())])
    return out
