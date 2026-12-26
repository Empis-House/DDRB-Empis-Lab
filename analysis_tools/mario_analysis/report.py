"""Markdown report assembly."""
from __future__ import annotations

import numpy as np
import pandas as pd


def md_table(df: pd.DataFrame, max_rows: int = 40, floatfmt: str = ".3g") -> str:
    if df is None or df.empty:
        return "_none_\n"
    d = df.head(max_rows).copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else format(v, floatfmt))
    d = d.fillna("").astype(str)
    head = "| " + " | ".join(d.columns) + " |\n|" + "|".join("---" for _ in d.columns) + "|\n"
    body = "".join("| " + " | ".join(r) + " |\n" for r in d.itertuples(index=False))
    more = f"\n_... {len(df) - max_rows} more rows in the CSV._\n" if len(df) > max_rows else ""
    return head + body + more


def build_report(R: dict, cfg: dict) -> str:
    ep, cells, g = R["episodes"], R["cells"], cfg["group_col"]
    L = []
    a = L.append
    a("# Mario RL behavioural analysis\n")
    a(f"- Database: `{cfg['db_path']}`")
    a(f"- Episodes: **{len(ep):,}** | runs: **{ep['run_id'].nunique()}** | agents: "
      f"**{ep['agent_name'].nunique()}** ({', '.join(sorted(ep['agent_name'].unique()))}) | "
      f"{g}: **{ep[g].nunique()}** ({', '.join(sorted(ep[g].unique()))}) | levels: **{ep['level_id'].nunique()}** | "
      f"training sets: **{ep['training_set'].nunique()}**")
    a(f"- Comparison unit: **run** (one agent x seed x training set); episodes are never treated as independent.\n")

    one = ep[g].nunique() < 2
    if one:
        a("> **Scope of this report.** Only one group is present, so no between-group inference is "
          "possible. The sections below describe that group and exercise the machinery; comparisons "
          "activate automatically when more groups appear.\n")

    a("## 1. Data quality and design findings\n")
    a(md_table(R["findings"][["severity", "code", "message", "n_affected"]], 60) if len(R["findings"]) else "_no findings_\n")

    a("## 2. Design audit (independent runs per group x training set)\n")
    for tag, fig in R["figs"].get("design", {}).items():
        a(f"**{tag}**\n\n![]({fig})\n")

    a("## 3. Performance by group (run-level, bootstrap 95% CI over runs)\n")
    d = R["descriptives"]
    if len(d):
        sl = [c for c in cfg["slice_by"] if c in d]
        wide = d[d["metric"].isin(cfg["descriptive_metrics"])]
        wide = wide.assign(summary=wide.apply(lambda r: f"{r['mean']:.3g} [{r['ci_lo']:.3g}, {r['ci_hi']:.3g}]"
                                              if pd.notna(r["ci_lo"]) else f"{r['mean']:.3g} (n={r['n_runs']})", axis=1))
        a(md_table(wide.pivot_table(index=sl + [g, "n_runs"], columns="metric", values="summary",
                                    aggfunc="first").reset_index(), 40))
    for tag, fig in R["figs"].get("metrics", {}).items():
        a(f"**{tag}**\n\n![]({fig})\n")

    a("## 4. Group comparisons\n")
    c = R["comparisons"]
    if len(c):
        status = c["status"].fillna("").str.split(":").str[0].value_counts()
        a("Rows by status: " + ", ".join(f"{k}: {v}" for k, v in status.items()) + "\n")
        tested = c[c["status"] == "tested"]
        sig = tested[tested["p_holm"] < 0.05] if len(tested) else tested
        if len(sig):
            cols = [x for x in cfg["slice_by"] + ["training_set"] if x in sig] + [
                "metric", "group_a", "group_b", "n_a", "n_b", "mean_a", "mean_b", "diff", "ci_lo", "ci_hi",
                "cliffs_delta", "p_holm", "p_bh_all"]
            a("Pairs significant after Holm correction (p_holm < 0.05):\n")
            a(md_table(sig[[x for x in cols if x in sig]], 40))
        elif len(tested):
            a("No pair is significant after Holm correction.\n")
        else:
            a("No pair had enough runs per group to be tested (see section 1, DESIGN_BALANCE).\n")
    else:
        a("_no comparisons produced_\n")
    mm = R["mixed"]
    if len(mm):
        a("### Episode-level mixed model (random intercept per run)\n")
        a(md_table(mm, 30))

    a("## 5. Behavioural patterns (fingerprint of each run)\n")
    p = R["patterns"]
    a(md_table(p[[x for x in p.columns if x not in ("features_used", "features_dropped")]], 20))
    for tag, fig in R["figs"].get("pca", {}).items():
        a(f"**{tag}**\n\n![]({fig})\n")

    a("## 6. Level profile and learning dynamics\n")
    for key, title in (("outcomes", "How episodes end"), ("levels", "Progress by level"), ("curves", "Learning curves")):
        for tag, fig in R["figs"].get(key, {}).items():
            a(f"**{title} - {tag}**\n\n![]({fig})\n")

    a("## How to read this\n")
    a("- `norm_reward` is a within-level z-score. Metrics ending in `_adj` are differences from the "
      "level's reference average (e.g. `death_adj = +0.10` means 10 points more deaths than the average "
      "agent on the same levels), so they are not distorted by which levels a run trained on. "
      "`progress_*` is min-max scaled within level (see PROGRESS_* findings for its source).\n"
      "- A *behavioural pattern by family* is supported only if (i) pairwise tests survive Holm correction "
      "**and** (ii) PERMANOVA/decodability are significant with permutations stratified by training set.\n"
      "- With few runs per group, p-values are fragile: prefer the effect sizes and confidence intervals.\n")
    return "\n".join(L)
