"""Episode -> run-level aggregation.

The *run* (one agent trained from one seed on one training set) is the unit of
replication. Episodes inside a run are autocorrelated, so statistics are never
computed by pooling episodes across runs as if they were independent.

Two-stage averaging (episodes -> level means -> run mean) gives every level
equal weight, so a run that happened to sample one level more often is not
rewarded or punished for it.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

CELL_KEYS = ["run_id", "agent_name", "agent_family", "training_set"]
RATE_COLS = ["clear_rate", "death_rate", "timeout_rate", "progress_mean", "progress_sd",
             "log_steps", "coin_rate", "norm_reward", "reward_mean", "reward_efficiency",
             "clear_adj", "death_adj", "timeout_adj", "log_steps_adj", "progress_adj", "coins_adj"]


def cell_keys(cfg: dict, ep: pd.DataFrame) -> list[str]:
    return CELL_KEYS + [c for c in cfg["slice_by"] if c in ep.columns and c not in CELL_KEYS]


def level_cells(ep: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per (run, slice, level)."""
    agg = dict(
        n_episodes=("performance_id", "size"), clear_rate=("clear", "mean"),
        death_rate=("death", "mean"), timeout_rate=("is_timeout", "mean"),
        progress_mean=("progress_score", "mean"), progress_sd=("progress_score", "std"),
        log_steps=("log_steps", "mean"), coins=("coins_collected", "sum"),
        steps=("steps_taken", "sum"), norm_reward=("norm_reward", "mean"),
        reward_mean=("protocol_reward_total", "mean"), reward_efficiency=("reward_efficiency", "mean"),
        clear_adj=("clear_adj", "mean"), death_adj=("death_adj", "mean"), timeout_adj=("timeout_adj", "mean"),
        log_steps_adj=("log_steps_adj", "mean"), progress_adj=("progress_adj", "mean"),
        coins_adj=("coins_adj", "mean"),
    )
    for name in cfg.get("extra_episode_fields", {}):
        agg[name] = (name, "mean")
    lv = ep.groupby(cell_keys(cfg, ep) + ["level_id", "level"], observed=True, dropna=False).agg(**agg).reset_index()
    lv["coin_rate"] = lv["coins"] / lv["steps"] * 1000.0
    return lv


def learning_stats(ep: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Improvement during training, per run: last-quarter minus first-quarter mean, and Spearman rho."""
    keys = cell_keys(cfg, ep)
    sub = ep[ep["evaluation_mode"].isin(cfg["learning_modes"])]
    rows = []
    for key, d in sub.groupby(keys, observed=True, dropna=False):
        d = d.sort_values("episode_index")
        n = len(d)
        if n < cfg["learning_min_episodes"]:
            continue
        k = max(1, n // 4)
        row = dict(zip(keys, key))
        for col, tag in (("norm_reward", "reward"), ("progress_score", "progress")):
            y = d[col].to_numpy(float)
            ok = ~np.isnan(y)
            if ok.sum() < cfg["learning_min_episodes"]:
                continue
            row[f"learn_delta_{tag}"] = np.nanmean(y[-k:]) - np.nanmean(y[:k])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                row[f"learn_rho_{tag}"] = spearmanr(np.arange(n)[ok], y[ok]).statistic
        rows.append(row)
    return pd.DataFrame(rows, columns=keys + ["learn_delta_reward", "learn_rho_reward",
                                              "learn_delta_progress", "learn_rho_progress"]) if rows \
        else pd.DataFrame(columns=keys)


def run_cells(lv: pd.DataFrame, learning: pd.DataFrame, cfg: dict, ep: pd.DataFrame) -> pd.DataFrame:
    """One row per (run, slice): level-balanced metrics + behavioural fingerprint."""
    keys = cell_keys(cfg, ep)
    metric_cols = RATE_COLS + list(cfg.get("extra_episode_fields", {}))
    g = lv.groupby(keys, observed=True, dropna=False)
    cells = g[metric_cols].mean()
    cells["n_episodes"] = g["n_episodes"].sum()
    cells["n_levels"] = g.size()
    # spread of relative performance across levels: low = generalist, high = specialist
    cells["specialisation"] = g["progress_adj"].std()
    cells = cells.reset_index()
    if len(learning):
        cells = cells.merge(learning, on=keys, how="left")
    for c in ["learn_delta_reward", "learn_rho_reward", "learn_delta_progress", "learn_rho_progress"]:
        if c not in cells:
            cells[c] = np.nan
    return cells


def learning_curves(ep: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Smoothed norm_reward vs training time, resampled on a common grid per slice."""
    keys = cell_keys(cfg, ep)
    slice_cols = [c for c in cfg["slice_by"] if c in ep.columns]
    xcol, w, G = cfg["curve"]["x"], cfg["curve"]["window"], cfg["curve"]["grid_points"]
    sub = ep[ep["evaluation_mode"].isin(cfg["learning_modes"])]
    out = []
    for _, sl in (sub.groupby(slice_cols, observed=True) if slice_cols else [((), sub)]):
        per_run = []
        for key, d in sl.groupby(keys, observed=True, dropna=False):
            d = d.sort_values("episode_index")
            y = d["norm_reward"].rolling(w, min_periods=max(2, w // 2)).mean().to_numpy()
            x = d[xcol].to_numpy(float)
            ok = ~np.isnan(y)
            if ok.sum() >= 3:
                per_run.append((dict(zip(keys, key)), x[ok], y[ok]))
        if not per_run:
            continue
        grid = np.linspace(min(r[1].min() for r in per_run), max(r[1].max() for r in per_run), G)
        for meta, x, y in per_run:
            out.append(pd.DataFrame({**meta, "x": grid,
                                     "y": np.interp(grid, x, y, left=np.nan, right=np.nan)}))
    if not out:
        return pd.DataFrame()
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
