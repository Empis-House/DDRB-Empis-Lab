"""Derived per-episode features.

Key design decisions
--------------------
* ``progress_score`` has a single, explicit source for the whole dataset. In the first
  sample the engine logged ``progress_tiles = 0`` while ``protocol_reward_total`` still
  contained an unexplained positive part (the progress reward). So by default (``auto``):
    - if progress_ratio (or tiles / max_tiles) is logged for EVERY episode, use it;
    - otherwise derive it for ALL episodes from the reward (total minus coins, step, win and
      death components), min-max scaled within level. Using one definition for everyone keeps
      agents commensurable; the logged values, where they exist, are used only to validate it.
* ``norm_reward`` is a within-level z-score. Level difficulty (death rate from 0%
  to 100% across levels) otherwise dominates any agent effect.
* ``training_set`` identifies *what the agent was trained on*, independent of
  which agent it is, so families can be compared on the same set.
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath

import numpy as np
import pandas as pd

ADJUSTED = {"clear_adj": "clear", "death_adj": "death", "timeout_adj": "is_timeout",
            "log_steps_adj": "log_steps", "progress_adj": "progress_score", "coins_adj": "coins_collected"}
RC_COLS = ["rc_progress", "rc_coins", "rc_step_penalty", "rc_win_bonus", "rc_death_penalty"]


def short_level_name(level_id: str, strip_prefixes: list[str]) -> str:
    name = PurePosixPath(str(level_id)).name
    name = re.sub(r"\.txt$", "", name)
    for p in strip_prefixes:
        if name.startswith(p):
            name = name[len(p):]
    return name


def _parse_checkpoint(uri, ts_cfg) -> str | float:
    if not isinstance(uri, str):
        return np.nan
    m = re.search(ts_cfg["checkpoint_regex"], PurePosixPath(uri).name)
    if not m:
        return np.nan
    toks = [t.strip() for t in m.group("levels").split(ts_cfg["level_separator"])]
    for p in ts_cfg["strip_prefixes"]:
        toks = [t[len(p):] if t.startswith(p) else t for t in toks]
    return "+".join(sorted(toks))


def derive_training_set(ep: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ts = cfg["training_set"]
    is_train = ep["evaluation_mode"].isin(ts["training_modes"])
    levels_by_run = (ep[is_train].groupby("run_id")["level_id"]
                     .agg(lambda s: "+".join(sorted({short_level_name(x, ts["strip_prefixes"]) for x in s}))))
    observed = ep["run_id"].map(levels_by_run)
    ckpt = ep["checkpoint_uri"].map(lambda u: _parse_checkpoint(u, ts))
    label = observed.where(is_train, ckpt)
    ep["training_set"] = label.fillna("unknown")
    ep["training_set_source"] = np.where(label.isna(), "unknown",
                                         np.where(is_train, "observed_levels", "checkpoint_name"))
    return ep


def add_features(ep: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    ep = ep.copy()
    ep = derive_training_set(ep, cfg)
    ep["level"] = ep["level_id"].map(lambda x: short_level_name(x, cfg["training_set"]["strip_prefixes"]))

    # --- outcome class -------------------------------------------------------
    ep["outcome"] = np.select([ep["clear"], ep["death"], ep["truncated"]],
                              ["clear", "death", "timeout"], default="other")
    ep["is_timeout"] = (ep["outcome"] == "timeout").astype(float)
    ep["log_steps"] = np.log1p(ep["steps_taken"])

    # --- reward integrity ----------------------------------------------------
    ep["reward_components_sum"] = ep[RC_COLS].sum(axis=1, min_count=1)
    ep["reward_residual"] = ep["protocol_reward_total"] - ep["reward_components_sum"]

    # --- progress ------------------------------------------------------------
    # progress_reward = the part of the total reward NOT explained by coins/step/win/death. It is
    # defined identically for every agent, so it stays comparable even when only some agents log
    # progress_tiles / progress_ratio (as in the first sample, where progress was never logged).
    logged = ep["progress_ratio_col"].combine_first(ep["progress_ratio_payload"]).combine_first(
        ep["progress_tiles"] / ep["progress_max_tiles"].where(ep["progress_max_tiles"] > 0))
    ep["progress_logged"] = logged
    other = ep[["rc_coins", "rc_step_penalty", "rc_win_bonus", "rc_death_penalty"]].sum(axis=1, min_count=1)
    ep["progress_reward"] = (ep["protocol_reward_total"] - other).clip(lower=0)

    mode = cfg["normalise"]["progress_source"]
    if mode == "logged" or (mode == "auto" and logged.notna().all()):
        ep["progress_score"], ep["progress_source"] = logged, "logged_ratio"
    else:
        # min-max within level over ALL episodes. A level whose range is tiny relative to its
        # magnitude carries no usable signal (scaling would only amplify rounding noise) -> score 0.
        pr = ep["progress_reward"]
        lo, hi = pr.groupby(ep["level_id"]).transform("min"), pr.groupby(ep["level_id"]).transform("max")
        min_range = cfg["normalise"]["progress_proxy_min_range"] * hi.abs().clip(lower=1e-9)
        ep["progress_score"] = ((pr - lo) / (hi - lo)).where((hi - lo) > min_range, 0.0).where(pr.notna())
        ep["progress_source"] = "derived_reward"

    # --- level-normalised reward --------------------------------------------
    ref_agents = cfg["normalise"]["reference_agents"]
    ref = ep if not ref_agents else ep[ep["agent_name"].isin(ref_agents)]
    stats = ref.groupby("level_id")["protocol_reward_total"].agg(["mean", "std"])
    mu, sd = ep["level_id"].map(stats["mean"]), ep["level_id"].map(stats["std"])
    ep["norm_reward"] = ((ep["protocol_reward_total"] - mu) / sd).where(sd > 1e-9, 0.0).where(mu.notna())

    # --- level-adjusted outcomes ---------------------------------------------
    # Raw rates depend on WHICH levels a run trained/played on (a random agent dies on 100% of some
    # levels and 0% of others). Centering each episode on the level's reference mean removes
    # training-set composition from the comparison: "adj" = difference vs the average agent on the
    # same level (e.g. death_adj = +0.10 -> 10 percentage points more deaths than average).
    for new, col in ADJUSTED.items():
        ref_mean = ref[col].astype(float).groupby(ref["level_id"]).mean()
        ep[new] = ep[col].astype(float) - ep["level_id"].map(ref_mean)
    return ep
