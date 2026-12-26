"""Between-group comparisons at the run level.

Method (deliberately conservative -- the number of runs per group is small):
  * unit of replication = run (never the episode);
  * omnibus Kruskal-Wallis for >= 3 groups, pairwise Mann-Whitney U otherwise;
  * Holm correction within each (slice, stratum, metric); Benjamini-Hochberg
    across the whole table as a secondary guard against multi-metric fishing;
  * effect sizes: Cliff's delta (ordinal) and mean difference with a
    cluster-bootstrap CI (resampling runs);
  * groups with fewer than ``min_runs_per_group`` runs get descriptives only.
An optional episode-level mixed model (random intercept per run) uses all data
while respecting the nesting.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    return float(((a > b).sum() - (a < b).sum()) / (a.size * b.size))


def holm(p) -> np.ndarray:
    """Holm step-down adjustment. NaN p-values are ignored and stay NaN (never become 'significant')."""
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = np.where(~np.isnan(p))[0]
    n, run = len(ok), 0.0
    for rank, j in enumerate(np.argsort(p[ok])):
        run = max(run, (n - rank) * p[ok][j])
        out[ok[j]] = min(1.0, run)
    return out


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    if q.size:
        order = np.argsort(q)[::-1]
        ranks = np.arange(q.size, 0, -1)
        adj = np.minimum.accumulate(q[order] * q.size / ranks)
        res = np.empty(q.size)
        res[order] = np.minimum(1.0, adj)
        out[ok] = res
    return out


def _boot_mean_ci(x, n_boot, rng):
    x = np.asarray(x, float)
    means = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def _boot_diff_ci(a, b, n_boot, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1) - b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
    return np.percentile(d, [2.5, 97.5])


def _iter(df, keys):
    if not keys:
        yield {}, df
        return
    for key, sub in df.groupby(keys, observed=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        yield dict(zip(keys, key)), sub


def describe_groups(cells, metrics, group_col, slice_cols, n_boot=2000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for base, sl in _iter(cells, slice_cols):
        for g, d in sl.groupby(group_col, observed=True):
            for m in metrics:
                if m not in d:
                    continue
                x = d[m].dropna().to_numpy(float)
                if not len(x):
                    continue
                lo, hi = _boot_mean_ci(x, n_boot, rng) if len(x) >= 3 else (np.nan, np.nan)
                rows.append({**base, group_col: g, "metric": m, "n_runs": len(x), "mean": x.mean(),
                             "sd": x.std(ddof=1) if len(x) > 1 else np.nan, "median": np.median(x),
                             "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def compare_groups(cells, metrics, group_col, slice_cols, strata_cols=(), min_runs=3,
                   n_boot=2000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    keys = list(slice_cols) + list(strata_cols)
    rows = []
    for base, sub in _iter(cells, keys):
        for m in metrics:
            if m not in sub:
                continue
            vals = {g: d[m].dropna().to_numpy(float) for g, d in sub.groupby(group_col, observed=True)}
            vals = {g: v for g, v in vals.items() if len(v)}
            groups = sorted(vals)
            rec = {**base, "metric": m}
            if len(groups) < 2:
                rows.append({**rec, "group_a": groups[0] if groups else None,
                             "n_a": len(vals[groups[0]]) if groups else 0,
                             "status": "skipped: fewer than 2 groups"})
                continue
            adequate = [g for g in groups if len(vals[g]) >= min_runs]
            if len(adequate) >= 3:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # all-identical values -> NaN, handled below
                    H, p = stats.kruskal(*[vals[g] for g in adequate])
                n = sum(len(vals[g]) for g in adequate)
                if not np.isfinite(p) and np.ptp(np.concatenate([vals[g] for g in adequate])) == 0:
                    H, p = 0.0, 1.0
                rows.append({**rec, "group_a": "*", "group_b": "*", "test": "kruskal",
                             "n_a": n, "stat": H, "effect": (H - len(adequate) + 1) / (n - len(adequate)),
                             "p_raw": p, "status": "omnibus (effect = epsilon^2)"})
            pair_idx = []
            for a, b in itertools.combinations(groups, 2):
                va, vb = vals[a], vals[b]
                r = {**rec, "group_a": a, "group_b": b, "n_a": len(va), "n_b": len(vb),
                     "mean_a": va.mean(), "mean_b": vb.mean(), "diff": va.mean() - vb.mean(),
                     "cliffs_delta": cliffs_delta(va, vb), "test": "mannwhitney"}
                if len(va) >= min_runs and len(vb) >= min_runs:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        res = stats.mannwhitneyu(va, vb, alternative="two-sided")
                    p = res.pvalue
                    if not np.isfinite(p) and np.ptp(np.concatenate([va, vb])) == 0:
                        p = 1.0  # every value identical (e.g. nobody ever clears): no evidence, not "undefined"
                    r["stat"], r["p_raw"] = res.statistic, p
                    r["ci_lo"], r["ci_hi"] = _boot_diff_ci(va, vb, n_boot, rng)
                    r["status"] = "tested" if np.isfinite(p) else "undefined: test returned NaN"
                    if np.isfinite(p):
                        pair_idx.append(len(rows))
                else:
                    r["status"] = f"underpowered: n={len(va)},{len(vb)} < min_runs={min_runs} (descriptive only)"
                rows.append(r)
            if pair_idx:
                adj = holm([rows[i]["p_raw"] for i in pair_idx])
                for i, a in zip(pair_idx, adj):
                    rows[i]["p_holm"] = a
    out = pd.DataFrame(rows)
    if len(out) and "p_raw" in out:
        pw = out["test"].eq("mannwhitney") & out["p_raw"].notna()
        out["p_bh_all"] = np.nan
        out.loc[pw, "p_bh_all"] = benjamini_hochberg(out.loc[pw, "p_raw"].to_numpy())
    return out


def _best_mixed_fit(smf, formula, data):
    """Fit with several optimisers and keep the best *sound* one.

    statsmodels' default L-BFGS can silently collapse the random-effect variance to 0 and return absurd
    standard errors while still reporting converged=True. A fit is rejected when any SE is non-finite or
    implausibly large relative to the outcome's SD; among the survivors the highest REML likelihood wins.
    """
    sd_y = float(data["norm_reward"].std())
    best = None
    for method in ("lbfgs", "powell"):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fit = smf.mixedlm(formula, data, groups=data["run_id"]).fit(reml=True, method=[method])
        except Exception:
            continue
        se = np.asarray(fit.bse_fe, float)
        if not np.all(np.isfinite(se)) or np.any(se > 5 * sd_y) or not np.isfinite(fit.llf):
            continue
        if best is None or fit.llf > best[0].llf:
            best = (fit, method)
    return best


def mixed_model(ep, group_col, slice_cols, formula, max_rows_per_run=300, seed=0) -> pd.DataFrame:
    """Episode-level model with a random intercept per run. Requires statsmodels."""
    try:
        import statsmodels.formula.api as smf
    except ImportError:
        return pd.DataFrame([{"status": "skipped: statsmodels not installed"}])
    rng = np.random.default_rng(seed)
    rows = []
    for base, sl in _iter(ep, slice_cols):
        if sl[group_col].nunique() < 2 or sl["run_id"].nunique() < 4:
            rows.append({**base, "status": "skipped: needs >=2 groups and >=4 runs"})
            continue
        # cap rows per run (random subsample) so the fit stays fast on very large databases
        sl = sl.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
        sl = sl[sl.groupby("run_id").cumcount() < max_rows_per_run]
        sl = sl.dropna(subset=["norm_reward"]).copy()
        try:
            best = _best_mixed_fit(smf, formula.format(group=group_col), sl)
            if best is None:
                rows.append({**base, "status": "failed: no optimiser gave a stable fit (too few runs?)"})
                continue
            fit, method = best
            ci = fit.conf_int()
            for term in fit.fe_params.index:
                rows.append({**base, "term": term, "coef": fit.fe_params[term], "se": fit.bse_fe[term],
                             "p": fit.pvalues[term], "ci_lo": ci.loc[term, 0], "ci_hi": ci.loc[term, 1],
                             "run_var": float(fit.cov_re.iloc[0, 0]), "n_runs": sl["run_id"].nunique(),
                             "optimiser": method, "converged": bool(fit.converged), "status": "ok"})
        except Exception as exc:
            rows.append({**base, "status": f"failed: {type(exc).__name__}: {exc}"[:200]})
    return pd.DataFrame(rows)
