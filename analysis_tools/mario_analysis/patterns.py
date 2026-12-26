"""Do groups differ in the *shape* of their behaviour, not just their score?

Each run is summarised as a fingerprint vector (clear/death/timeout rates,
progress mean & variability, survival time, coin rate, learning gain, ...).
Two questions are asked of the run-by-feature matrix:

1. PERMANOVA (Euclidean): is the between-group spread larger than expected if
   labels were exchangeable? Permutations are done *within training set* so a
   difference in level composition cannot masquerade as a family effect.
2. Decodability: can a cross-validated classifier recover the group from the
   fingerprint better than permuted labels? (balanced accuracy)
A PCA of the same matrix is returned for visual inspection.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_matrix(df: pd.DataFrame, features: list[str]):
    cols = [c for c in features if c in df and df[c].notna().any()]
    X = df[cols].astype(float)
    X = X.fillna(X.median())
    keep = X.columns[X.std(ddof=0) > 1e-12]
    dropped = sorted(set(features) - set(keep))
    X = X[keep]
    Z = (X - X.mean()) / X.std(ddof=0)
    return Z, dropped


def _codes(labels):
    uniq, codes = np.unique(np.asarray(labels, dtype=str), return_inverse=True)
    return uniq, codes


def _ss_within(X, codes, k):
    s = 0.0
    for c in range(k):
        Xc = X[codes == c]
        if len(Xc):
            s += ((Xc - Xc.mean(0)) ** 2).sum()
    return s


def _pseudo_f(X, codes, k, ss_total):
    n = len(X)
    ssw = _ss_within(X, codes, k)
    ssb = ss_total - ssw
    return (ssb / (k - 1)) / (ssw / (n - k)) if ssw > 0 else np.inf, ssb / ss_total


def _strata_idx(strata, n):
    if strata is None:
        return [np.arange(n)]
    s = np.asarray(strata, dtype=str)
    return [np.where(s == v)[0] for v in np.unique(s)]


def _permute(codes, strata_idx, rng):
    out = codes.copy()
    for idx in strata_idx:
        out[idx] = rng.permutation(codes[idx])
    return out


def permanova(X, labels, strata=None, n_perm=4999, seed=0) -> dict:
    X = np.asarray(X, float)
    _, codes = _codes(labels)
    k = codes.max() + 1
    ss_total = ((X - X.mean(0)) ** 2).sum()
    F, r2 = _pseudo_f(X, codes, k, ss_total)
    rng, idx = np.random.default_rng(seed), _strata_idx(strata, len(X))
    perm = np.array([_pseudo_f(X, _permute(codes, idx, rng), k, ss_total)[0] for _ in range(n_perm)])
    return {"pseudo_F": F, "R2": r2, "p": (1 + (perm >= F).sum()) / (1 + n_perm)}


def decodability(X, labels, strata=None, n_perm=200, seed=0) -> dict:
    X = np.asarray(X, float)
    uniq, codes = _codes(labels)
    k, n = len(uniq), len(X)
    cv = LeaveOneOut() if n <= 40 else StratifiedKFold(5, shuffle=True, random_state=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))

    def score(y):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return balanced_accuracy_score(y, cross_val_predict(clf, X, y, cv=cv))

    obs = score(codes)
    rng, idx = np.random.default_rng(seed), _strata_idx(strata, n)
    perm = np.array([score(_permute(codes, idx, rng)) for _ in range(n_perm)])
    return {"balanced_accuracy": obs, "chance": 1.0 / k, "p": (1 + (perm >= obs).sum()) / (1 + n_perm)}


def analyse_patterns(cells, features, group_col, slice_cols, min_runs=3, n_perm=4999,
                     decode_perm=200, seed=0):
    """Returns (summary_df, pca_df, loadings_df)."""
    summary, pcs, loads = [], [], []
    keys = slice_cols or []
    groups = cells.groupby(keys, observed=True, dropna=False) if keys else [((), cells)]
    for key, sl in groups:
        key = key if isinstance(key, tuple) else (key,)
        base = dict(zip(keys, key))
        sl = sl.reset_index(drop=True)
        Z, dropped = build_matrix(sl, features)
        row = {**base, "n_runs": len(sl), "n_groups": sl[group_col].nunique(),
               "features_used": ",".join(Z.columns), "features_dropped": ",".join(dropped)}
        if len(sl) >= 3 and Z.shape[1] >= 2:
            p = PCA(n_components=2).fit(Z)
            pc = p.transform(Z)
            pcs.append(sl[["run_id", group_col, "training_set"]].assign(**base, PC1=pc[:, 0], PC2=pc[:, 1]))
            loads.append(pd.DataFrame(p.components_.T, index=Z.columns, columns=["PC1", "PC2"])
                         .reset_index(names="feature").assign(**base))
            row["pc_var_explained"] = float(p.explained_variance_ratio_.sum())
        counts = sl[group_col].value_counts()
        ok = counts[counts >= min_runs]
        if len(ok) < 2:
            row["status"] = (f"skipped: need >=2 groups with >={min_runs} runs "
                             f"(have { {k: int(v) for k, v in counts.items()} })")
            summary.append(row)
            continue
        m = sl[group_col].isin(ok.index).to_numpy()
        Xm, lab = Z.to_numpy()[m], sl.loc[m, group_col].to_numpy()
        strata = sl.loc[m, "training_set"].to_numpy() if sl.loc[m, "training_set"].nunique() > 1 else None
        pm = permanova(Xm, lab, strata, n_perm, seed)
        dc = decodability(Xm, lab, strata, decode_perm, seed)
        row.update(permanova_F=pm["pseudo_F"], permanova_R2=pm["R2"], permanova_p=pm["p"],
                   decode_bal_acc=dc["balanced_accuracy"], decode_chance=dc["chance"], decode_p=dc["p"],
                   permutation_strata="training_set" if strata is not None else "none", status="tested")
        summary.append(row)
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()
    return pd.DataFrame(summary), cat(pcs), cat(loads)
