"""Reproduce the subject-held-out PXD061070 visit classifiers and technical audit."""
import argparse
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import stats

from io_data import ROOT, TABLES, canonical, protein_data, read_gmt, save, single_symbol
from proteomics import center_columns, pca
from pxd_classifier import ELASTIC_GRID, METRICS, MODELS, SPARSE_GRID, metric_array, nested, subject_bootstrap

SCENARIOS = {"all19": (), "drop79_58": (79, 58), "drop79": (79,)}
OX_TERM = "HALLMARK_OXIDATIVE_PHOSPHORYLATION"
PRIMARY = "elastic_net"
SEED = 20261216


def load():
    log, meta, attr = protein_data()
    log = log.sort_index()
    attr = attr.loc[log.index].assign(gene=attr.Genes.map(single_symbol).map(canonical))
    meta = meta.sort_values(["subject", "month"])
    meta["run_number"] = meta.index.str.extract(
        r"^DRC_Garcia_2024FebMusTis_(\d{2})b?$", expand=False).astype(int).to_numpy()
    assert sorted(meta.run_number) == list(range(1, 39))
    assert meta.month.tolist() == [0, 6] * 19
    meta["missing_n"] = log.isna().sum(axis=0)
    meta["missing_fraction"] = meta.missing_n / len(log)
    ox_genes = read_gmt("h.all.v2025.1.Hs.symbols.gmt")[OX_TERM]
    mito = set().union(*read_gmt("MitoCarta3.0_complexes.gmt").values())
    return log, meta, attr, ox_genes, mito


def cohort(log, meta, key):
    meta = meta.loc[~meta.subject.isin(SCENARIOS[key])].copy()
    log = log.loc[:, meta.index]
    # Subtract each run's own observed median. The earlier cohort-wide
    # additive constant would cancel under training centering.
    x = (log - log.median(axis=0)).T.to_numpy().reshape(-1, 2, len(log))
    number = meta.run_number.to_numpy().reshape(-1, 2)
    return meta, x, number


def sign_draws(n, permutations):
    rng = np.random.default_rng(SEED + n)
    codes = np.r_[0, rng.choice(np.arange(1, 2**n), size=permutations, replace=False)]
    bits = ((codes[:, None] >> np.arange(n)) & 1).T
    return codes, (1 - 2 * bits).astype(float)


def perm_table(meta, x, number, genes, ox_genes, key, permutations):
    n = len(number)
    codes, signs = sign_draws(n, permutations)
    tested = (PRIMARY, "paired_elastic_net", "oxphos")
    results = []
    # Small blocks fit into cache, and each complete label allocation uses
    # exactly the same nested procedure as the observed allocation.
    start_time = perf_counter()
    for start in range(0, len(codes), 64):
        block = slice(start, start + 64)
        scores, _ = nested(x, number, genes, ox_genes, signs[:, block], tested)
        for model, value in scores.items():
            summary = metric_array(value, signs[:, block])
            results.append(pd.DataFrame(summary, columns=METRICS).assign(
                cohort=key, model=model, permutation=np.arange(len(codes))[block], flip_code=codes[block]))
        print(f"{key}: {min(start+64, len(codes))}/{len(codes)} label allocations "
              f"({perf_counter()-start_time:.0f} s)", flush=True)
    return pd.concat(results, ignore_index=True)


def permutation_summary(permutations):
    rows = []
    for (cohort_key, model), group in permutations.groupby(["cohort", "model"]):
        actual = group.loc[group.permutation.eq(0)].iloc[0]
        for metric in ("AUC", "pair_accuracy"):
            values = group.loc[group.permutation.ne(0), metric].to_numpy()
            exceed = int(np.sum(values >= actual[metric] - 1e-10))
            rows.append(dict(cohort=cohort_key, model=model, metric=metric,
                             observed=actual[metric], permutations=len(values),
                             exceedances=exceed, p_upper=(1+exceed)/(1+len(values)),
                             null_median=np.median(values), null_p95=np.quantile(values, .95)))
    result = pd.DataFrame(rows)
    # Primary AUC and pair ranking are a separate family in each cohort.
    # Four additional tests are exploratory, including both OXPHOS and
    # paired-elastic-net metrics.
    family = np.where(result.model.eq(PRIMARY), "primary", "exploratory")
    result["family"] = family
    for _, group in result.groupby(["cohort", "family"]):
        p = group.p_upper.sort_values()
        result.loc[p.index, "p_Holm"] = np.minimum(1, np.maximum.accumulate(
            p.to_numpy() * np.arange(len(p), 0, -1)))
    return result


def performance(scores, meta, fits, key):
    n = len(meta) // 2
    signs = np.ones((n, 1))
    bootstrap = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=10000)
    metrics, predictions, draws, comparisons = [], [], {}, []
    ox_members = {fit["holdout"]: len(fit["ox_members"]) for fit in fits if fit["model"] == "oxphos"}
    for model, array in scores.items():
        score = array[..., 0]
        prediction = meta.reset_index().assign(cohort=key, model=model, score=score.ravel())
        prediction["month6_score_minus_baseline"] = np.repeat(score[:, 1] - score[:, 0], 2)
        prediction["oxphos_n_training_complete"] = np.repeat(list(ox_members.values()), 2)
        predictions.append(prediction)
        estimate = metric_array(array, signs)[0]
        draws[model] = subject_bootstrap(score, bootstrap)
        intervals = np.quantile(draws[model], [.025, .975], axis=0).T
        gap = score[:, 1] - score[:, 0]
        n_success, n_ties = int((gap > 0).sum()), int((gap == 0).sum())
        pair_test = stats.binomtest(n_success, n - n_ties) if n_ties < n else None
        for metric, value, (lower, upper) in zip(METRICS, estimate, intervals):
            pair = metric == "pair_accuracy"
            ci = pair_test.proportion_ci() if pair and pair_test else None
            metrics.append(dict(cohort=key, model=model, metric=metric, n_subjects=n, estimate=value,
                                CI95_low=lower, CI95_high=upper, pair_correct=n_success if pair else np.nan,
                                pair_ties=n_ties if pair else np.nan,
                                exact_pair_CI95_low=ci.low if ci and not n_ties else np.nan,
                                exact_pair_CI95_high=ci.high if ci and not n_ties else np.nan,
                                fixed_rule_sign_p_upper=(
                                    stats.binomtest(n_success, n - n_ties, alternative="greater").pvalue
                                    if pair and model == "oxphos_rule" and not n_ties else np.nan)))
    estimates = pd.DataFrame(metrics)
    indexed = estimates.set_index(["model", "metric"]).estimate
    for reference, models in [
        ("oxphos", (PRIMARY, "sparse", "elastic_net_run")),
        ("oxphos_rule", ("paired_elastic_net",)),
    ]:
        for model in models:
            intervals = np.quantile(draws[model] - draws[reference], [.025, .975], axis=0).T
            for metric, (lower, upper) in zip(METRICS, intervals):
                comparisons.append(dict(cohort=key, model=model, reference=reference, metric=metric,
                                        difference=indexed[model, metric] - indexed[reference, metric],
                                        CI95_low=lower, CI95_high=upper))
    return estimates, pd.concat(predictions, ignore_index=True), pd.DataFrame(comparisons)


def fold_outputs(fits, meta, attr, key):
    subjects = meta.subject.to_numpy()[::2]
    summary, features = [], []
    for fit in fits:
        model, hold, k = (fit[name] for name in ("model", "holdout", "choice"))
        coef = fit["coef"]
        n_covariates = 2 if model == "elastic_net_run" else 1
        b = coef[:-n_covariates]
        selected = abs(b) > 1e-8
        common = dict(cohort=key, model=model, held_out_subject=subjects[hold])
        loss = fit["valid_log_loss"]
        l1, ridge = ELASTIC_GRID[k] if model.startswith("elastic_net") or model == "paired_elastic_net" else (0., .20)
        eligible = fit["eligible"][:len(attr)] if model == "elastic_net_run" else fit["eligible"]
        summary.append(dict(**common, training_subjects=len(subjects)-1, candidates=sum(eligible),
                            selected_features=sum(selected), l1_max_fraction=l1, ridge_bound_fraction=ridge,
                            sparse_k=SPARSE_GRID[k] if model == "sparse" else np.nan, intercept=coef[-1],
                            run_coefficient=coef[-2] if model == "elastic_net_run" else np.nan,
                            inner_selected_log_loss=loss[k] if loss is not None else np.nan,
                            inner_grid_log_losses=",".join(f"{z:.8g}" for z in loss) if loss is not None else "",
                            oxphos_groups=";".join(attr.index[fit["ox_members"]]) if model == "oxphos" else ""))
        if model == "oxphos":
            continue
        idx = np.flatnonzero(eligible)
        features.append(pd.DataFrame(dict(**common, protein_group=attr.index[idx], coef=b[idx],
                                          selected=selected[idx])))
    return pd.DataFrame(summary), pd.concat(features, ignore_index=True)


def stability(features, summary, attr, ox_genes, mito):
    genes = attr[["gene", "Genes", "First.Protein.Description"]].rename_axis("protein_group")
    different = pd.read_csv(TABLES / "pxd_differential.tsv", sep="\t", keep_default_na=False,
                            na_values=["NA"])
    pieces = []
    for (key, model), group in features.groupby(["cohort", "model"]):
        n = len(summary[summary.cohort.eq(key) & summary.model.eq(model)])
        ref_key = {"all19": "all19_observed", "drop79_58": "drop2_observed",
                   "drop79": "drop79_observed"}[key]
        differential = different.loc[different.model.eq(ref_key)].set_index("Protein.Group")
        differential["DA_abs_t_rank"] = differential.t.abs().rank(ascending=False, method="min")
        selected = group.assign(abs_coef=abs(group.coef), positive=group.coef.gt(1e-8),
                                negative=group.coef.lt(-1e-8))
        by_protein = selected.groupby("protein_group")
        stab = by_protein.agg(eligible_folds=("selected", "size"), selected_folds=("selected", "sum"),
                              n_positive=("positive", "sum"), n_negative=("negative", "sum"),
                              coef_sum=("coef", "sum"), abs_coef_sum=("abs_coef", "sum")).reindex(
                                  genes.index, fill_value=0)
        stab = stab.assign(cohort=key, model=model, n_folds=n,
                           selection_fraction=stab.selected_folds/n,
                           mean_coef_all_folds=stab.coef_sum/n,
                           mean_abs_coef_all_folds=stab.abs_coef_sum/n)
        stab["direction"] = np.where(stab.n_positive > stab.n_negative, "higher at month 6",
                                     np.where(stab.n_negative > stab.n_positive, "lower at month 6", "tie or unselected"))
        stab = stab.join(genes)
        stab["hallmark_oxphos"] = stab.gene.isin(ox_genes)
        stab["mitocarta_complexes"] = stab.gene.isin(mito)
        stab["differential_model"] = ref_key
        stab = stab.join(differential[["log2FC", "t", "q", "DA_abs_t_rank"]].add_prefix("prior_"))
        stab = stab.sort_values(["selected_folds", "mean_abs_coef_all_folds"],
                                ascending=False, kind="stable")
        stab["stability_rank"] = np.arange(1, len(stab)+1)
        pieces.append(stab.drop(columns=["coef_sum", "abs_coef_sum"]).reset_index())
    return pd.concat(pieces, ignore_index=True)


def exact_label_audit(values):
    n = len(values)
    rank = stats.rankdata(values.ravel()).reshape(n, 2)
    difference = rank[:, 1] - rank[:, 0]
    observed = .5 + difference.sum() / (2 * n**2)
    enumerated = np.arange(2**n)
    signs = 1 - 2 * ((enumerated[:, None] >> np.arange(n)) & 1)
    null = .5 + (signs @ difference) / (2 * n**2)
    wins = (values[:, 1] > values[:, 0]).sum()
    equal = (values[:, 1] == values[:, 0]).sum()
    return dict(statistic=observed, p=np.mean(abs(null-.5) >= abs(observed-.5)-1e-12),
                permutations=len(null), month6_higher=wins, ties=equal,
                p_exact_pair_sign=stats.binomtest(wins, n-equal).pvalue if n > equal else np.nan)


def audit_qc(log, meta, predictions):
    rows, audits = [], []
    for key in SCENARIOS:
        samples = meta.loc[~meta.subject.isin(SCENARIOS[key])].copy()
        n = len(samples) // 2
        core = center_columns(log.loc[:, samples.index]).dropna()
        coordinates, explained = pca(core.T.to_numpy())
        for i in range(2):
            samples[f"PC{i+1}"] = coordinates[:, i]
            samples[f"PC{i+1}_variance_fraction"] = explained[i]
        audits.append(samples.assign(cohort=key, pca_complete_proteins=len(core)))
        rng = np.random.default_rng(SEED + n)
        perms = np.vstack([np.arange(n), [rng.permutation(n) for _ in range(9999)]])
        technical = ("run_number", "missing_fraction")
        visit = samples[["PC1", "PC2"]].copy()
        for model in ("oxphos", "elastic_net", "paired_elastic_net", "sparse", "elastic_net_run"):
            sub = predictions.loc[predictions.cohort.eq(key) & predictions.model.eq(model)]
            visit[model] = sub.set_index("run").loc[visit.index, "score"]
        for predictor in technical:
            x = samples[predictor].to_numpy().reshape(n, 2)
            rows.append(dict(cohort=key, predictor=predictor, outcome="month6", test="AUC",
                             n_subjects=n, **exact_label_audit(x)))
            for outcome, values in visit.items():
                y = values.to_numpy().reshape(n, 2)
                for test in ("pooled_Spearman", "paired_gap_Spearman"):
                    if test == "pooled_Spearman":
                        a, b = [stats.rankdata(z.ravel()).reshape(n, 2) for z in (x, y)]
                        b = b[perms].reshape(len(perms), -1)
                    else:
                        a, b = [stats.rankdata(z[:, 1]-z[:, 0]) for z in (x, y)]
                        b = b[perms]
                    a = a.ravel() - a.mean()
                    b -= b.mean(axis=1, keepdims=True)
                    null = b @ a / (np.linalg.norm(a) * np.linalg.norm(b[0]))
                    rows.append(dict(cohort=key, predictor=predictor, outcome=outcome, test=test,
                                     n_subjects=n, statistic=null[0],
                                     p=np.mean(abs(null) >= abs(null[0])-1e-12), permutations=len(null)-1))
    return pd.concat(audits).reset_index(), pd.DataFrame(rows)


def run(observed_only=False, permutations=1000):
    log, meta, attr, ox_genes, mito = load()
    genes = attr.gene.to_numpy()
    full_metrics, full_predictions, full_comparisons, full_folds, full_features = [], [], [], [], []
    for key in SCENARIOS:
        samples, x, number = cohort(log, meta, key)
        observed, fits = nested(x, number, genes, ox_genes, np.ones((len(number), 1)), MODELS)
        metric, prediction, comparisons = performance(observed, samples, fits, key)
        folds, features = fold_outputs(fits, samples, attr, key)
        full_metrics.append(metric)
        full_predictions.append(prediction)
        full_comparisons.append(comparisons)
        full_folds.append(folds)
        full_features.append(features)
    metrics, predictions, comparisons, folds, features = [
        pd.concat(frames, ignore_index=True) for frames in
        (full_metrics, full_predictions, full_comparisons, full_folds, full_features)]
    audits, confounding = audit_qc(log, meta, predictions)
    stable = stability(features, folds, attr, ox_genes, mito)
    for table, file in [
        (audits, "52_pxd_classifier_run_qc"),
        (confounding, "53_pxd_classifier_confounding"),
        (metrics, "54_pxd_classifier_performance"),
        (predictions, "55_pxd_classifier_heldout_scores"),
        (comparisons, "56_pxd_classifier_model_differences"),
        (folds, "57_pxd_classifier_folds"),
        (stable, "58_pxd_classifier_feature_stability"),
        (features, "59_pxd_classifier_fold_features"),
        (stable.loc[stable.stability_rank.le(15)], "62_pxd_classifier_top_features"),
    ]:
        save(table, file)
    print("Observed models and technical audit complete.", flush=True)
    if not observed_only:
        pieces = []
        for key in ("all19", "drop79_58"):
            samples, x, number = cohort(log, meta, key)
            pieces.append(perm_table(samples, x, number, genes, ox_genes, key, permutations))
        permutation = pd.concat(pieces, ignore_index=True)
        inferred = permutation_summary(permutation)
        save(permutation, "60_pxd_classifier_permutation_draws")
        save(inferred, "61_pxd_classifier_permutation_summary")
    else:
        path = TABLES / "60_pxd_classifier_permutation_draws.tsv"
        if not path.exists():
            return
        permutation = pd.read_csv(path, sep="\t")
        inferred = permutation_summary(permutation)
    from pxd_classifier_figures import classifier_figures
    classifier_figures(metrics, audits, predictions, stable, permutation, inferred)


def permute_cohort(key, count, destination):
    log, meta, attr, ox_genes, _ = load()
    samples, x, number = cohort(log, meta, key)
    perm_table(samples, x, number, attr.gene.to_numpy(), ox_genes, key, count).to_csv(
        destination, sep="\t", index=False)


def combine_permutations(paths):
    permutation = pd.concat([pd.read_csv(path, sep="\t") for path in paths], ignore_index=True)
    tested = permutation.groupby(["cohort", "model"]).permutation.agg(["size", "nunique", "min"])
    assert set(permutation.cohort) == {"all19", "drop79_58"}
    assert tested["size"].ge(1001).all() and tested["size"].equals(tested["nunique"]) and tested["min"].eq(0).all()
    save(permutation, "60_pxd_classifier_permutation_draws")
    save(permutation_summary(permutation), "61_pxd_classifier_permutation_summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--observed-only", action="store_true")
    mode.add_argument("--permute-cohort", choices=("all19", "drop79_58"))
    mode.add_argument("--combine-permutations", nargs=2, type=Path)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--shard-output", type=Path)
    args = parser.parse_args()
    if args.permutations < 1000:
        parser.error("Use at least 1,000 sampled label reallocations per cohort.")
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("MPLBACKEND", "Agg")
        if args.permute_cohort:
            if args.shard_output is None:
                parser.error("--permute-cohort requires --shard-output")
            permute_cohort(args.permute_cohort, args.permutations, args.shard_output)
        elif args.combine_permutations:
            combine_permutations(args.combine_permutations)
        else:
            run(args.observed_only, args.permutations)
