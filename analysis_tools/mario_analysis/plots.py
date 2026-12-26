"""Figures. Every function takes one slice of data and returns the saved path (or None)."""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
OUTCOME_COLORS = {"clear": "#2e7d32", "timeout": "#f9a825", "death": "#c62828", "other": "#9e9e9e"}


def slug(label: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", label).strip("-").lower()


def palette(groups) -> dict:
    cols = sns.color_palette("tab10", max(len(groups), 3))
    return {g: cols[i] for i, g in enumerate(sorted(groups))}


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_design(audit: pd.DataFrame, group_col: str, path: Path):
    if audit.empty:
        return None
    piv = audit.pivot_table(index=group_col, columns="training_set", values="n_runs", aggfunc="sum", fill_value=0)
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * piv.shape[1] + 2), max(2.2, 0.6 * piv.shape[0] + 1.5)))
    sns.heatmap(piv, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, linewidths=.5)
    ax.set_title("Independent runs per group x training set"); ax.set_xlabel("training set"); ax.set_ylabel("")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    return _save(fig, path)


def plot_outcomes(ep: pd.DataFrame, group_col: str, path: Path):
    groups = sorted(ep[group_col].unique())
    ncol = min(len(groups), 3)
    nrow = int(np.ceil(len(groups) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.8 * nrow), squeeze=False, sharey=True,
                             layout="constrained")
    for ax, g in zip(axes.ravel(), groups):
        t = (pd.crosstab(ep.loc[ep[group_col] == g, "level"], ep.loc[ep[group_col] == g, "outcome"],
                         normalize="index").reindex(columns=list(OUTCOME_COLORS), fill_value=0))
        t.plot.bar(stacked=True, ax=ax, color=[OUTCOME_COLORS[c] for c in t.columns], width=.85, legend=False)
        ax.set_title(g); ax.set_xlabel("level"); ax.set_ylabel("share of episodes")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    for ax in axes.ravel()[len(groups):]:
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in OUTCOME_COLORS.values()]
    fig.legend(handles, list(OUTCOME_COLORS), loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("How episodes end, by level")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_level_heatmap(ep: pd.DataFrame, group_col: str, metric: str, path: Path):
    piv = ep.pivot_table(index=group_col, columns="level", values=metric, aggfunc="mean")
    if piv.empty:
        return None
    fig, ax = plt.subplots(figsize=(max(5, 0.9 * piv.shape[1] + 2), max(2.2, 0.6 * piv.shape[0] + 1.5)))
    sns.heatmap(piv, annot=True, fmt=".2f", cmap="viridis", ax=ax, linewidths=.5, cbar_kws={"label": metric})
    ax.set_title(f"Mean {metric}: group x level (specialist vs generalist profile)"); ax.set_ylabel("")
    return _save(fig, path)


def plot_metrics(cells: pd.DataFrame, metrics: list[str], group_col: str, pal: dict, path: Path):
    metrics = [m for m in metrics if m in cells and cells[m].notna().any()]
    if not metrics:
        return None
    ncol = min(len(metrics), 3)
    nrow = int(np.ceil(len(metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.4 * ncol, 3.6 * nrow), squeeze=False)
    order = sorted(cells[group_col].unique())
    for ax, m in zip(axes.ravel(), metrics):
        sns.boxplot(data=cells, x=group_col, y=m, order=order, palette=pal, hue=group_col, legend=False,
                    ax=ax, width=.55, fliersize=0, boxprops={"alpha": .45})
        sns.stripplot(data=cells, x=group_col, y=m, order=order, color="k", size=4, ax=ax, alpha=.75)
        ax.set_xlabel(""); ax.set_title(m + "  (1 point = 1 run)")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    for ax in axes.ravel()[len(metrics):]:
        ax.axis("off")
    return _save(fig, path)


def plot_curves(curves: pd.DataFrame, group_col: str, pal: dict, xlabel: str, path: Path):
    if curves.empty:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for g, d in curves.groupby(group_col):
        for _, r in d.groupby("run_id"):
            ax.plot(r["x"], r["y"], color=pal[g], alpha=.18, lw=.8)
        piv = d.pivot_table(index="x", columns="run_id", values="y")
        # only show the group mean where at least half of its runs (min 2) still contribute
        piv = piv[piv.notna().sum(axis=1) >= max(2, int(np.ceil(0.5 * piv.shape[1])))]
        mean, n = piv.mean(axis=1), piv.notna().sum(axis=1)
        se = piv.std(axis=1, ddof=1) / np.sqrt(n.clip(lower=1))
        ax.plot(mean.index, mean, color=pal[g], lw=2.2, label=f"{g} (n={piv.shape[1]})")
        ax.fill_between(mean.index, mean - 1.96 * se, mean + 1.96 * se, color=pal[g], alpha=.18)
    ax.axhline(0, color="grey", lw=.8, ls="--")
    ax.set_xlabel(xlabel); ax.set_ylabel("level-normalised reward (z), smoothed")
    ax.set_title("Learning curves (thin = runs; thick = group mean +/- 95% CI where >=50% of runs remain)",
                 fontsize=9)
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_pca(pca: pd.DataFrame, group_col: str, pal: dict, path: Path):
    if pca.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    multi = pca["training_set"].nunique() > 1 and pca["training_set"].nunique() <= 8
    sns.scatterplot(data=pca, x="PC1", y="PC2", hue=group_col, palette=pal,
                    style="training_set" if multi else None, s=90, ax=ax)
    ax.set_title("Behavioural fingerprints of runs (PCA)")
    ax.legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    return _save(fig, path)
