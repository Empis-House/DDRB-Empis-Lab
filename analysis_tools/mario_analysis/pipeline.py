"""Orchestration: load -> features -> validate -> aggregate -> compare -> patterns -> report."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from . import aggregate as agg
from . import compare, patterns, plots, report
from .features import add_features
from .io import connect, load_tables
from .validate import run_checks

log = logging.getLogger("mario_analysis")


def _save_table(df: pd.DataFrame, path_stem: Path, big=False):
    if big:
        try:
            df.to_parquet(path_stem.with_suffix(".parquet"), index=False)
            return
        except Exception:
            df.to_csv(path_stem.with_suffix(".csv.gz"), index=False)
            return
    df.to_csv(path_stem.with_suffix(".csv"), index=False)


def _label(key, cols):
    key = key if isinstance(key, tuple) else (key,)
    return " | ".join(map(str, key)) if cols else "all"


def run(cfg: dict, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    gcol, seed = cfg["group_col"], cfg["random_seed"]

    log.info("loading %s", cfg["db_path"])
    con = connect(cfg["db_path"])
    tables = load_tables(con, cfg)
    ep = add_features(tables["episodes"], cfg)
    slice_cols = [c for c in cfg["slice_by"] if c in ep.columns]

    log.info("validating")
    findings, audit, census = run_checks(ep, tables, cfg, con)

    log.info("aggregating %d episodes", len(ep))
    lv = agg.level_cells(ep, cfg)
    learning = agg.learning_stats(ep, cfg)
    cells = agg.run_cells(lv, learning, cfg, ep)
    curves = agg.learning_curves(ep, cfg)

    metrics = list(dict.fromkeys(cfg["descriptive_metrics"] + cfg["primary_metrics"] + cfg["fingerprint_features"]))
    log.info("comparing groups")
    desc = compare.describe_groups(cells, metrics, gcol, slice_cols, cfg["n_bootstrap"], seed)
    comps = pd.concat([
        compare.compare_groups(cells, metrics, gcol, slice_cols, st, cfg["min_runs_per_group"],
                               cfg["n_bootstrap"], seed).assign(strata="+".join(st) or "pooled")
        for st in cfg["strata"]], ignore_index=True)
    mixed = (compare.mixed_model(ep, gcol, slice_cols, cfg["mixed_model"]["formula"],
                                 cfg["mixed_model"]["max_rows_per_run"], seed)
             if cfg["mixed_model"]["enabled"] else pd.DataFrame())
    log.info("pattern analysis")
    pat, pca, loadings = patterns.analyse_patterns(
        cells, cfg["fingerprint_features"], gcol, slice_cols, cfg["min_runs_per_group"],
        cfg["n_permutations"], cfg["decode_permutations"], seed)

    log.info("plotting")
    pal = plots.palette(ep[gcol].unique())
    figs: dict[str, dict[str, str]] = {k: {} for k in ("design", "metrics", "pca", "outcomes", "levels", "curves")}
    xlabel = {"env_steps_end": "cumulative environment steps", "episode_index": "episode"}.get(cfg["curve"]["x"], cfg["curve"]["x"])
    for key, e_s in (ep.groupby(slice_cols, observed=True) if slice_cols else [((), ep)]):
        tag = _label(key, slice_cols)
        s = plots.slug(tag)
        mask = lambda df: (df[slice_cols].astype(str).eq(pd.Series(dict(zip(
            slice_cols, map(str, key if isinstance(key, tuple) else (key,)))))).all(axis=1)
            if slice_cols and len(df) else pd.Series(True, index=df.index))
        c_s, a_s, p_s = cells[mask(cells)], audit[mask(audit)], pca[mask(pca)] if len(pca) else pca
        cv_s = curves[mask(curves)] if len(curves) else curves
        for name, fn, args in (
            ("design", plots.plot_design, (a_s, gcol)),
            ("metrics", plots.plot_metrics, (c_s, cfg["primary_metrics"], gcol, pal)),
            ("pca", plots.plot_pca, (p_s, gcol, pal)),
            ("outcomes", plots.plot_outcomes, (e_s, gcol)),
            ("levels", plots.plot_level_heatmap, (e_s, gcol, "progress_score")),
            ("curves", plots.plot_curves, (cv_s, gcol, pal, xlabel)),
        ):
            fname = Path("figures") / f"{name}__{s}.png"
            try:
                if fn(*args, out / fname):
                    figs[name][tag] = str(fname)
            except Exception as exc:  # a failed figure must never kill the analysis
                log.warning("figure %s failed for %s: %s", name, tag, exc)

    R = dict(episodes=ep, cells=cells, level_cells=lv, curves=curves, findings=findings, audit=audit,
             descriptives=desc, comparisons=comps, mixed=mixed, patterns=pat, pca=pca,
             loadings=loadings, census=census, figs=figs)
    log.info("writing outputs to %s", out)
    _save_table(ep.drop(columns=["checkpoint_uri"], errors="ignore"), out / "tables" / "episodes", big=True)
    for name in ("cells", "level_cells", "curves", "findings", "audit", "descriptives",
                 "comparisons", "mixed", "patterns", "pca", "loadings", "census"):
        if R[name] is not None and len(R[name]):
            _save_table(R[name], out / "tables" / name)
    (out / "report.md").write_text(report.build_report(R, cfg))
    return R
