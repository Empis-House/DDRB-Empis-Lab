"""Data-quality and design checks. Each returns zero or more ``Finding`` rows.

Severity:  error  -> results are unreliable until fixed
           warn   -> results are usable but must be read with the caveat
           info   -> context worth knowing
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .io import schema_census


@dataclass
class Finding:
    severity: str
    code: str
    message: str
    n_affected: int = 0


def _check_reward_reconciliation(ep, cfg):
    tol = cfg["reward_reconciliation_tol"]
    bad = ep["reward_residual"].abs() > tol
    if not bad.any():
        return []
    r = ep.loc[bad, "reward_residual"]
    sign = "always positive" if (r > 0).all() else "of mixed sign"
    return [Finding(
        "warn", "REWARD_RECONCILIATION",
        f"protocol_reward_total differs from the sum of its logged components in {bad.mean():.0%} "
        f"of episodes (residual {r.min():.2f} to {r.max():.2f}, {sign}). Most likely an unlogged "
        f"progress reward. The residual is exposed as 'reward_residual'; progress_reward (total minus "
        f"coins/step/win/death) is used as the progress measure. Confirm with the engine owner.", int(bad.sum()))]


def _check_progress(ep, cfg):
    from scipy.stats import spearmanr
    out = []
    cov = ep["progress_logged"].notna().mean()
    if cov < 1.0:
        missing = sorted(ep.loc[ep["progress_logged"].isna(), "agent_name"].unique())
        out.append(Finding(
            "warn", "PROGRESS_NOT_LOGGED",
            f"progress_ratio / progress_tiles (with progress_max_tiles > 0) are logged for {cov:.0%} of "
            f"episodes; missing for: {', '.join(missing)}. progress_score is therefore derived for ALL "
            f"episodes from the reward (total minus coins, step, win and death components), min-max "
            f"scaled within level (source: {ep['progress_source'].iloc[0]}). It is relative to the "
            f"furthest progress observed so far, not a fraction of level length.",
            int(ep["progress_logged"].isna().sum())))
    both = ep[ep["progress_logged"].notna() & ep["progress_reward"].notna()]
    if len(both) and cov < 1.0:
        rhos = []
        for _, d in both.groupby("level_id"):
            if len(d) >= 10 and d["progress_logged"].nunique() > 1 and d["progress_reward"].nunique() > 1:
                rhos.append(spearmanr(d["progress_logged"], d["progress_reward"]).statistic)
        if rhos:
            lo = min(rhos)
            out.append(Finding(
                "warn" if lo < 0.9 else "info", "PROGRESS_PROXY_CHECK",
                f"Where progress IS logged, the reward-derived progress agrees with it (within-level "
                f"Spearman rho: min {lo:.2f}, median {np.median(rhos):.2f}, {len(rhos)} levels)."
                + ("" if lo >= 0.9 else " Agreement is weak: treat progress-based results with caution."),
                int(len(both))))
    elif cov == 0:
        out.append(Finding("info", "PROGRESS_PROXY_UNVALIDATED",
                           "No episode logs progress, so the reward-derived progress proxy cannot be "
                           "cross-checked against a direct measurement.", len(ep)))
    return out


def _check_integrity(ep, cfg):
    out = []
    n = int((ep["env_steps_end"] - ep["env_steps_start"] != ep["steps_taken"]).sum())
    if n:
        out.append(Finding("error", "STEP_CONTINUITY",
                           "env_steps_end - env_steps_start != steps_taken", n))
    n = int((ep["terminated"] == ep["truncated"]).sum())
    if n:
        out.append(Finding("error", "TERMINATION_CONSISTENCY",
                           "episodes where terminated and truncated are both true/false", n))
    n = int((ep["clear"] & ep["death"]).sum())
    if n:
        out.append(Finding("error", "CLEAR_AND_DEATH", "episodes flagged both clear and death", n))
    n = int(ep["norm_reward"].isna().sum())
    if n:
        out.append(Finding("warn", "NORM_REFERENCE_GAPS",
                           "episodes on levels not covered by the normalisation reference agents", n))
    return out


def _check_protocol(ep, cfg):
    """Episodes are only comparable under the same reward protocol / step cap / geometry."""
    out = []
    for col in ["reward_protocol_version", "max_steps_cap", "pixels_per_tile", "env_backend"]:
        vals = ep[col].dropna().unique()
        if len(vals) > 1:
            out.append(Finding(
                "warn", "PROTOCOL_HETEROGENEITY",
                f"{col} takes {len(vals)} values ({', '.join(map(str, sorted(vals)))}). Raw rewards and "
                f"step counts are not comparable across them; add '{col}' to slice_by.", len(ep)))
    return out


def _check_epsilon(ep, snaps, cfg):
    out = []
    trained = snaps[(snaps["total_env_steps"] > 0) & snaps["current_epsilon"].notna()]
    if trained.empty:
        return out
    final_eps = trained["current_epsilon"]
    perf_min = ep["epsilon_at_episode"].min()
    if perf_min - final_eps.min() > 1e-3:
        out.append(Finding(
            "warn", "EPSILON_LOGGING",
            f"epsilon_at_episode in performances has minimum {perf_min:.3f}, but trained snapshots "
            f"report current_epsilon down to {final_eps.min():.3f}. The per-episode exploration rate "
            f"is not being logged faithfully; do not use it as a covariate.", len(ep)))
    near_random = int((final_eps > 0.9).sum())
    if near_random:
        out.append(Finding(
            "warn", "NEAR_RANDOM_POLICY",
            f"{near_random}/{len(final_eps)} trained snapshots still have epsilon > 0.9 "
            f"(range {final_eps.min():.3f}-{final_eps.max():.3f}); behaviour is dominated by random "
            f"exploration, so little learning can be expected. Treat this sample as a "
            f"random-policy baseline.", near_random))
    return out


def _check_lineage(snaps):
    init = snaps[(snaps["total_env_steps"] == 0) & snaps["parent_snapshot_id"].notna()]
    if init.empty:
        return []
    return [Finding(
        "info", "LINEAGE_CROSS_RUN",
        "Initial snapshots (0 env steps, empty buffer) have a parent_snapshot_id pointing at the "
        "previous run's final snapshot, although training restarts from scratch. The parent chain "
        "reflects save order, not training inheritance, and is not used for training-time "
        "reconstruction (run_id and env_steps are used instead).", len(init))]


def _check_levels(ep, levels):
    out = []
    blocks = ["diversity_qd_metrics", "ddrb_economy_challenge", "playability_oracle"]
    nulls = total = 0
    for p in levels["payload"]:
        d = json.loads(p)
        for b in blocks:
            for v in (d.get(b) or {}).values():
                total += 1
                nulls += v is None
    if total and nulls / total > 0.8:
        out.append(Finding(
            "info", "LEVEL_METADATA_EMPTY",
            f"{nulls / total:.0%} of level difficulty/diversity/oracle fields are null. Difficulty is "
            f"therefore estimated from the data (within-level normalisation) rather than from level "
            f"covariates.", int(nulls)))
    prog = ep.groupby("level_id")["progress_score"].agg(["std", "size"])
    flat = prog[(prog["size"] >= 20) & (prog["std"].fillna(0) < 1e-3)]
    for lid, r in flat.iterrows():
        out.append(Finding(
            "info", "DEGENERATE_LEVEL",
            f"{lid}: progress has no variability over {int(r['size'])} episodes (agents never leave "
            f"the same point). It may be unplayable for these agents or be a measurement artefact.",
            int(r["size"])))
    return out


def _design_audit(ep, cfg):
    """Runs per (agent group x training set) in each slice, and the findings it implies."""
    slice_cols = [c for c in cfg["slice_by"] if c in ep]
    gcol, min_runs = cfg["group_col"], cfg["min_runs_per_group"]
    audit = (ep.groupby(list(dict.fromkeys(slice_cols + [gcol, "agent_name", "training_set"])), observed=True)["run_id"]
             .nunique().rename("n_runs").reset_index())
    out = []
    for key, d in audit.groupby(slice_cols, observed=True):
        label = " | ".join(map(str, key if isinstance(key, tuple) else (key,)))
        per_agent = d.groupby("agent_name")["n_runs"]
        for agent, sub in d.groupby("agent_name"):
            if len(sub) > 1 and (sub["n_runs"] == 1).all():
                out.append(Finding(
                    "warn", "SEED_CONFOUNDED_WITH_TRAINING_SET",
                    f"[{label}] {agent}: {len(sub)} training sets, exactly 1 run each. Seed-to-seed "
                    f"variance cannot be separated from the effect of the training set; add replicate "
                    f"seeds per set.", int(len(sub))))
        ngroups = d[gcol].nunique()
        thin = d.groupby([gcol, "training_set"])["n_runs"].sum()
        n_thin = int((thin < min_runs).sum())
        out.append(Finding(
            "warn" if n_thin else "info", "DESIGN_BALANCE",
            f"[{label}] {ngroups} group(s) x {d['training_set'].nunique()} training set(s); "
            f"{n_thin}/{len(thin)} group-by-set cells have fewer than {min_runs} runs (no per-set "
            f"inference possible there)."
            + ("" if ngroups > 1 else " Only one group present: between-group comparison is not possible."),
            n_thin))
    return audit, out


def run_checks(ep, tables, cfg, con=None):
    findings = []
    findings += _check_reward_reconciliation(ep, cfg)
    findings += _check_progress(ep, cfg)
    findings += _check_integrity(ep, cfg)
    findings += _check_protocol(ep, cfg)
    findings += _check_epsilon(ep, tables["snapshots"], cfg)
    findings += _check_lineage(tables["snapshots"])
    findings += _check_levels(ep, tables["levels"])
    audit, design = _design_audit(ep, cfg)
    findings += design
    census = None
    if con is not None:
        census = schema_census(con, cfg)
        # only keys that actually vary (constants carry no information to analyse)
        new = census[~census["loaded"] & (census["share_null"] < 1.0) & (census["n_distinct"] > 1)]
        if len(new):
            findings.append(Finding(
                "warn", "SCHEMA_DRIFT",
                "Payload keys that are populated but not loaded: " + ", ".join(new["json_key"].head(10))
                + ". Add them via extra_episode_fields.", len(new)))
    order = {"error": 0, "warn": 1, "info": 2}
    df = pd.DataFrame([asdict(f) for f in findings])
    if len(df):
        df = df.sort_values("severity", key=lambda s: s.map(order), kind="stable").reset_index(drop=True)
    return df, audit, census
