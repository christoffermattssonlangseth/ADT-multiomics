"""Paired proteomics, diagnostics, and outlier/missing-data sensitivity."""
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from io_data import canonical, save, single_symbol
from models import paired


def pca(samples):
    u, singular, _ = np.linalg.svd(samples - samples.mean(axis=0), full_matrices=False)
    return u * singular, singular ** 2 / np.sum(singular ** 2)


def center_columns(log):
    return log - log.median(axis=0) + log.median(axis=0).median()


def pair_frames(matrix, meta):
    visits = []
    for month in (0, 6):
        group = meta[meta.month == month].sort_values("subject")
        visits.append(matrix[group.index].set_axis(group.subject.to_list(), axis=1))
    return visits


def robust_z(x):
    mad = stats.median_abs_deviation(x, scale="normal")
    return (x - np.median(x)) / mad if mad else np.zeros(len(x))


def audit(log, meta):
    normalized = center_columns(log)
    core = normalized.dropna()
    meta = meta.copy()
    meta["missing_n"] = log.isna().sum(axis=0)
    meta["missing_fraction"] = log.isna().mean(axis=0)
    for quantile in (.05, .25, .50, .75, .95):
        meta[f"log2_p{int(100*quantile):02}"] = log.quantile(quantile)
    correlations = log.corr(method="pearson", min_periods=100)
    meta["median_sample_r"] = correlations.where(~np.eye(len(meta), dtype=bool)).median()
    coords, fraction = pca(core.T.to_numpy())
    for i in range(3):
        meta[f"PC{i+1}"] = coords[:, i]
    # Distance to other samples from the same visit, over complete proteins.
    distances = []
    for run in meta.index:
        peers = meta.index[(meta.month == meta.loc[run, "month"]) & (meta.index != run)]
        difference = core[run] - core[peers].median(axis=1)
        distances.append(np.sqrt(np.mean(difference ** 2)))
    meta["visit_profile_rms"] = distances
    baseline, followup = pair_frames(log, meta)
    core0, core6 = pair_frames(core, meta)
    paired_meta = defaultdict(dict)
    complete_change = core6 - core0
    for subject in baseline.columns:
        start, end = baseline[subject], followup[subject]
        paired_meta[subject]["complete_groups"] = (start.notna() & end.notna()).sum()
        paired_meta[subject]["baseline_only_groups"] = (start.notna() & end.isna()).sum()
        paired_meta[subject]["month6_only_groups"] = (start.isna() & end.notna()).sum()
        paired_meta[subject]["paired_r"] = start.corr(end)
        others = [sid for sid in baseline if sid != subject]
        all_r = [start.corr(followup[sid]) for sid in followup]
        paired_meta[subject]["baseline_nearest_month6_subject"] = followup.columns[np.argmax(all_r)]
        paired_meta[subject]["max_unpaired_r"] = max(start.corr(followup[sid]) for sid in others)
        paired_meta[subject]["paired_r_rank"] = 1 + sum(r > start.corr(end) for r in all_r)
        paired_meta[subject]["reverse_paired_r_rank"] = 1 + sum(
            baseline[sid].corr(end) > start.corr(end) for sid in others)
        change_residual = complete_change[subject] - complete_change[others].median(axis=1)
        paired_meta[subject]["change_profile_rms"] = np.sqrt(np.mean(change_residual ** 2))
    subjects = pd.DataFrame.from_dict(paired_meta, orient="index").rename_axis("subject")
    subjects["worst_visit_profile_rms"] = meta.groupby("subject").visit_profile_rms.max()
    subjects["worst_missing_fraction"] = meta.groupby("subject").missing_fraction.max()
    subjects["worst_median_sample_r"] = meta.groupby("subject").median_sample_r.min()
    metrics = ["change_profile_rms", "worst_visit_profile_rms",
               "worst_missing_fraction", "paired_r"]
    for field in metrics:
        subjects[f"{field}_robust_z"] = robust_z(subjects[field].to_numpy())
    subjects["outlier_score"] = subjects[[f"{name}_robust_z" for name in metrics[:3]]].clip(lower=0).sum(axis=1)
    subjects["outlier_score"] -= subjects["paired_r_robust_z"].clip(upper=0)
    # Removal is only a sensitivity analysis. This heuristic does not identify the paper's exclusions.
    candidates = subjects.nlargest(2, "outlier_score").index.to_list()
    subjects["excluded_in_sensitivity"] = subjects.index.isin(candidates)
    save(meta, "pxd_sample_qc", index=True)
    save(subjects.sort_values("outlier_score", ascending=False), "pxd_pair_qc", index=True)
    save(correlations, "pxd_sample_correlations", index=True)
    return meta, subjects, correlations, candidates, fraction


def compute(log, meta, attr, candidates):
    normalized = center_columns(log)
    baseline, followup = pair_frames(normalized, meta)
    base_raw, end_raw = pair_frames(log, meta)
    chance = (followup.notna() & baseline.notna()).sum(axis=1)
    features = attr.copy()
    features["gene"] = attr.Genes.map(single_symbol).map(canonical)
    features["mean_log2"] = log.mean(axis=1)
    features["observed_baseline"] = baseline.notna().sum(axis=1)
    features["observed_month6"] = followup.notna().sum(axis=1)
    features["observed_pairs"] = chance
    save(features, "pxd_protein_coverage", index=True)
    variants, summaries = {}, []
    methods = ["observed", "strict_observed", "low_tail", "paper_like", "unshifted_observed"]
    scenarios = [("all19", [], methods), ("drop2", candidates, methods),
                 ("drop79", [79], ["observed"]), ("drop79_51", [79, 51], ["observed"])]
    for label, exclusion, variants_to_fit in scenarios:
        for method in variants_to_fit:
            x, y = baseline.copy(), followup.copy()
            if method in {"unshifted_observed", "paper_like"}:
                x, y = base_raw.copy(), end_raw.copy()
            if exclusion:
                x, y = x.drop(columns=exclusion), y.drop(columns=exclusion)
            n = x.shape[1]
            observed = (y.notna() & x.notna()).sum(axis=1)
            valid_both = np.minimum(x.notna().sum(axis=1), y.notna().sum(axis=1))
            rng = np.random.default_rng(20261216)
            if method == "strict_observed":
                keep = observed >= np.ceil(.80 * n)
            elif method in {"observed", "unshifted_observed", "low_tail"}:
                keep = (observed >= np.ceil(.50 * n)) & (valid_both >= np.ceil(.60 * n))
            else:
                unambiguous_or_present = attr.Genes.fillna("").str.strip().ne("")
                keep = (np.maximum(x.notna().sum(axis=1), y.notna().sum(axis=1)) >=
                        np.ceil(.50 * n)) & unambiguous_or_present
            x, y = x.loc[keep], y.loc[keep]
            if method == "low_tail":
                # Stochastic near-minimum replacement on the log scale, per protein.
                bound = pd.concat([x, y], axis=1).min(axis=1).to_numpy()[:, None]
                x = x.where(x.notna(), bound - rng.uniform(0, 1, x.shape))
                y = y.where(y.notna(), bound - rng.uniform(0, 1, y.shape))
            elif method == "paper_like":
                # The article leaves the scope of the minimum unspecified. Use per protein.
                bound = pd.concat([x, y], axis=1).min(axis=1).to_numpy()[:, None]
                x = x.where(x.notna(), bound * rng.uniform(.50, 1, x.shape))
                y = y.where(y.notna(), bound * rng.uniform(.50, 1, y.shape))
            change = y - x
            name = f"{label}_{method}"
            out = features.loc[change.index, ["gene", "Genes", "mean_log2", "First.Protein.Description"]].copy()
            out["n_pairs_observed"] = observed.loc[out.index]
            out["n_pairs_used"] = change.notna().sum(axis=1)
            out["n_imputed_cells"] = (
                baseline.loc[x.index, x.columns].isna().sum(axis=1) +
                followup.loc[y.index, y.columns].isna().sum(axis=1)
                if method in {"low_tail", "paper_like"} else 0)
            fit = paired(change.to_numpy())
            out = out.assign(**fit)
            variants[name] = out
            summaries.append(dict(model=name, subjects=n, tested_groups=len(out),
                                  fdr05_up=((out.q < .05) & (out.log2FC > 0)).sum(),
                                  fdr05_down=((out.q < .05) & (out.log2FC < 0)).sum(),
                                  nominal05=(out.p < .05).sum(),
                                  imputed_cells=out.n_imputed_cells.sum(),
                                  prior_df=fit["prior_df"]))
    primary = variants["all19_observed"]
    for summary in summaries:
        current = variants[summary["model"]]
        common = primary.index.intersection(current.index)
        a, b = primary.loc[common], current.loc[common]
        summary.update(shared_with_primary=len(common),
                       spearman_log2FC_vs_primary=stats.spearmanr(a.log2FC, b.log2FC).statistic,
                       both_fdr05=((a.q < .05) & (b.q < .05)).sum(),
                       concordance_pct=100 * np.mean(np.sign(a.log2FC) == np.sign(b.log2FC)))
    save(pd.DataFrame(summaries), "pxd_sensitivity_summary")
    save(pd.concat(variants, names=["model"]).reset_index().sort_values(["model", "p"]),
         "pxd_differential")
    save((followup - baseline).rename_axis("Protein.Group"), "pxd_subject_protein_changes", index=True)
    return variants, features, baseline, followup


def representative(frame, use_raw_symbol=False):
    key = "raw_gene" if use_raw_symbol else "gene"
    # Select by coverage then observed mean intensity, without using the contrast.
    return (frame.loc[frame[key].ne("")].sort_index().sort_values(
        ["n_pairs_observed", "mean_log2"], ascending=False, kind="stable")
            .reset_index().drop_duplicates(key).set_index(key))
