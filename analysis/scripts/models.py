"""Balanced contrasts and scaled-F empirical Bayes moderation (Smyth 2004)."""
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy import optimize, special, stats


def bh(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = np.empty_like(p)
    q[order] = np.minimum(1, np.minimum.accumulate(
        (p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    return q


def moderate(effect, unscaled_se, variance, df):
    # Log moments of s²/s₀² ~ F(df, df₀), allowing feature-specific df.
    df = np.broadcast_to(np.asarray(df), len(effect))
    stabilized = np.maximum(variance, 1e-5 * np.median(variance))
    adjusted = np.log(stabilized) - special.digamma(df / 2) + np.log(df / 2)
    excess = adjusted.var(ddof=1) - special.polygamma(1, df / 2).mean()
    if excess > 1e-8:
        half_prior_df = optimize.brentq(
            lambda x: special.polygamma(1, x) - excess, 1e-7, 1e9)
        prior_df = 2 * half_prior_df
        prior_var = np.exp(adjusted.mean() + special.digamma(half_prior_df) - np.log(half_prior_df))
        posterior_var = (df * variance + prior_df * prior_var) / (df + prior_df)
    else:
        prior_df = np.inf
        prior_var = stabilized.mean()
        posterior_var = np.full_like(variance, prior_var)
    total_df = np.minimum(df + prior_df, df.sum())
    se = unscaled_se * np.sqrt(posterior_var)
    statistic = effect / se
    p = 2 * stats.t.sf(abs(statistic), total_df)
    margin = stats.t.ppf(.975, total_df) * se
    return dict(log2FC=effect, CI95_low=effect-margin, CI95_high=effect+margin,
                t=statistic, p=p, q=bh(p), residual_df=df, prior_df=prior_df,
                prior_variance=prior_var)


def native_limma(matrix, mode, treated=""):
    script = Path(__file__).with_name("limma_fit.R")
    with tempfile.TemporaryDirectory(prefix=".limma-", dir=script.parent.parent) as temp:
        data, result = Path(temp) / "matrix.tsv", Path(temp) / "fit.tsv"
        np.savetxt(data, matrix, delimiter="\t", fmt="%.16g")
        subprocess.run(["Rscript", str(script), mode, str(data), str(result), treated],
                       check=True)
        fit = pd.read_csv(result, sep="\t")
    output = {name: fit[name].to_numpy() for name in fit}
    for name in ("prior_df", "prior_variance"):
        output[name] = output[name][0]
    return output


def paired(change):
    if os.environ.get("ADT_MODEL_BACKEND") == "limma":
        return native_limma(change, "paired")
    # Differencing eliminates fixed subject intercepts. An unmatched observation
    # contributes no information to the time coefficient or residual variance.
    n = np.isfinite(change).sum(axis=1)
    assert np.min(n) >= 3
    return moderate(np.nanmean(change, axis=1), 1 / np.sqrt(n),
                    np.nanvar(change, axis=1, ddof=1), n - 1)


def independent(expression, treated):
    if os.environ.get("ADT_MODEL_BACKEND") == "limma":
        return native_limma(expression, "independent", "".join(str(int(x)) for x in treated))
    x, y = expression[:, treated], expression[:, ~treated]
    n, m = x.shape[1], y.shape[1]
    effect = x.mean(axis=1) - y.mean(axis=1)
    variance = ((n - 1) * x.var(axis=1, ddof=1) +
                (m - 1) * y.var(axis=1, ddof=1)) / (n + m - 2)
    return moderate(effect, np.sqrt(1 / n + 1 / m), variance, n + m - 2)
