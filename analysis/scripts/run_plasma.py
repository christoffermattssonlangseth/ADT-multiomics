"""Audit the selected PXD024448 plasma panel and compare it with muscle ADT."""
import csv
import os
import tempfile

import numpy as np
import pandas as pd
from scipy import optimize, stats

from io_data import DATA, ROOT, TABLES, canonical, save
from models import bh
from proteomics import representative
from pxd_classifier import elastic, label_matrix, metric_array, subject_bootstrap, with_intercept

SOURCE = DATA / "PXD024448"
VISITS = ("A", "B", "C")
LATER, EARLIER = [1, 2, 2], [0, 1, 0]
CONTRASTS = ("B-A", "C-B", "C-A")
SELECTED_NAMES = {"CO6": "C6", "4HPPD": "HPD"}
FOCUS = {"HRG", "C1S", "C6", "APOE", "SERPINF1", "F9", "FETUB"}
DRAWS = 9999
SEED = 74638


def load():
    s4 = pd.read_csv(SOURCE / "S4_expression_values.tsv", sep="\t")
    key = ["id", "Patient", "Time point"]
    assert s4.shape == (90, 34) and list(s4.columns[:3]) == key
    s4 = s4.sort_values(["Patient", "Time point"]).reset_index(drop=True)
    metadata = s4[key].rename(columns={"id": "sample", "Patient": "patient", "Time point": "visit"})
    assert metadata["sample"].is_unique and metadata["sample"].eq(metadata.patient + metadata.visit).all()
    visit_count = metadata.groupby(["patient", "visit"]).size().unstack()
    assert visit_count.shape == (30, 3) and tuple(visit_count.columns) == VISITS
    assert visit_count.eq(1).all().all()
    expression = s4.drop(columns=key)
    assert not np.isinf(expression.to_numpy()).any()
    assert not expression.duplicated().any()
    proteins = expression.columns.rename("analyte")
    assert proteins.is_unique
    values = expression.to_numpy().reshape(-1, 3, len(proteins))

    with (SOURCE / "S3_significant.tsv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.reader(file, delimiter="\t"))
    assert rows[1][1] == "Analyte"
    assert [cell.replace(" ", "").replace("\n", "") for cell in rows[1][4:7]] == [
        "Log2.FC(B-A)", "Log2.FC(C-B)", "Log2.FC(C-A)"]
    entries = [row for row in rows if row and row[0].isdigit()]
    authors = pd.DataFrame([row[4:11] for row in entries],
                           index=pd.Index([row[1] for row in entries], name="analyte"),
                           columns=["B-A", "C-B", "C-A", "ANOVA_p", "B-A_adjusted_p",
                                    "C-B_adjusted_p", "C-A_adjusted_p"]).astype(float)
    assert authors.index.is_unique and set(authors.index) == set(proteins)
    return metadata, proteins, values, authors.reindex(proteins)


def sample_qc(meta, values, proteins):
    flat = pd.DataFrame(values.reshape(-1, len(proteins)), columns=proteins)
    qc = meta.assign(n_observed=flat.notna().sum(axis=1), n_missing=flat.isna().sum(axis=1),
                     missing_proteins=flat.isna().apply(lambda z: ";".join(proteins[z]), axis=1))
    for q in (0, .25, .50, .75, 1):
        qc[f"log2_p{int(q*100):02}"] = flat.quantile(q, axis=1)
    pairs = qc.pivot(index="patient", columns="visit", values=["sample", "n_missing", "log2_p50"])
    pairs.columns = [f"{column}_{visit}" for column, visit in pairs]
    pairs["n_complete_triplet_proteins"] = np.isfinite(values).all(axis=1).sum(axis=1)
    for name, a, b in zip(CONTRASTS, LATER, EARLIER):
        d = values[:, a] - values[:, b]
        pairs[f"n_pairs_{name}"] = np.isfinite(d).sum(axis=1)
        pairs[f"median_change_{name}"] = np.nanmedian(d, axis=1)
        pairs[f"rms_change_{name}"] = np.sqrt(np.nanmean(d*d, axis=1))
        pairs[f"pearson_r_{name}"] = [stats.pearsonr(xa[keep], xb[keep]).statistic
                                     for xa, xb, keep in zip(values[:, a], values[:, b], np.isfinite(d))]
    return qc, pairs.reset_index()


def dz_ci(t, n):
    df = n - 1
    # Invert the noncentral t distribution, then convert ncp to Cohen dz.
    return [optimize.brentq(lambda nc: stats.nct.cdf(t, df, nc) - tail,
                            t - 8, t + 8) / np.sqrt(n) for tail in (.975, .025)]


def fit_contrasts(values, proteins):
    complete = np.isfinite(values).all(axis=1)
    triplets = np.where(complete[:, None, :], values, np.nan)
    results = []
    for mode, matrix in [("complete_triplets", triplets), ("available_pairs", values)]:
        for name, a, b in zip(CONTRASTS, LATER, EARLIER):
            for protein, difference in zip(proteins, (matrix[:, a] - matrix[:, b]).T):
                d = difference[np.isfinite(difference)]
                n = len(d)
                t, p = stats.ttest_1samp(d, 0)
                dz_low, dz_high = dz_ci(t, n)
                mean = d.mean()
                lo, hi = stats.t.interval(.95, n-1, loc=mean, scale=stats.sem(d))
                wilcoxon = stats.wilcoxon(np.round(d, 9), alternative="two-sided")
                results.append(dict(mode=mode, contrast=name, analyte=protein, n=n, log2FC=mean,
                                     CI95_low=lo, CI95_high=hi, median_change=np.median(d),
                                     sd_change=d.std(ddof=1), dz=t/np.sqrt(n), dz_CI95_low=dz_low,
                                     dz_CI95_high=dz_high, t=t, p_t=p,
                                     wilcoxon_W=wilcoxon.statistic, p_wilcoxon=wilcoxon.pvalue,
                                     n_positive=int((d > 0).sum()), n_negative=int((d < 0).sum())))
    fit = pd.DataFrame(results)
    for test in ("t", "wilcoxon"):
        fit[f"q_{test}"] = fit.groupby(["mode", "contrast"])[f"p_{test}"].transform(bh)
    return fit, triplets


def repeated_anova(x):
    grand = x.mean()
    visit = x.mean(axis=0) - grand
    residual = x - x.mean(axis=1, keepdims=True) - visit
    df_num, df_den = 2, 2 * (len(x) - 1)
    f = (len(x) * (visit**2).sum() / df_num) / ((residual**2).sum() / df_den)
    return stats.f.sf(f, df_num, df_den)


def check_s3(fit, triplets, authors):
    full = fit.loc[fit["mode"].eq("complete_triplets")].copy()
    avail = fit.loc[fit["mode"].eq("available_pairs")].set_index(["analyte", "contrast"])
    full["p_BH_three_within_analyte"] = full.groupby("analyte").p_t.transform(bh)
    anovas = {name: repeated_anova(x[np.isfinite(x).all(axis=1)])
              for name, x in zip(authors.index, triplets.transpose(2, 0, 1))}
    full["rm_ANOVA_p_complete_triplets"] = full.analyte.map(anovas)
    full["S3_ANOVA_p"] = full.analyte.map(authors.ANOVA_p)
    full["ANOVA_p_abs_difference"] = abs(full.rm_ANOVA_p_complete_triplets-full.S3_ANOVA_p)
    full["S3_log2FC"] = [authors.at[r.analyte, r.contrast] for r in full.itertuples()]
    full["S3_adjusted_p"] = [authors.at[r.analyte, f"{r.contrast}_adjusted_p"]
                             for r in full.itertuples()]
    full["log2FC_minus_S3"] = full.log2FC - full.S3_log2FC
    full["p_within_analyte_minus_S3"] = full.p_BH_three_within_analyte-full.S3_adjusted_p
    full["available_pair_n"] = [avail.at[(r.analyte, r.contrast), "n"] for r in full.itertuples()]
    full["available_pair_log2FC_minus_S3"] = [
        avail.at[(r.analyte, r.contrast), "log2FC"] - r.S3_log2FC for r in full.itertuples()]
    cols = ["analyte", "contrast", "n", "available_pair_n", "log2FC", "S3_log2FC", "log2FC_minus_S3",
            "available_pair_log2FC_minus_S3", "p_t", "p_BH_three_within_analyte", "S3_adjusted_p",
            "p_within_analyte_minus_S3", "rm_ANOVA_p_complete_triplets", "S3_ANOVA_p",
            "ANOVA_p_abs_difference"]
    return full[cols]


def reversal_flags(ba, cb):
    ca = ba + cb
    opposite = (ba*cb) < 0
    closer = abs(ca) < abs(ba)
    return opposite, closer


def summarize_recovery(values, triplets, proteins, subjects):
    d = triplets[:, LATER] - triplets[:, EARLIER]
    n = np.isfinite(d[:, 0]).sum(axis=0)
    means = np.nanmean(d, axis=0)
    opposite, closer = reversal_flags(means[0], means[1])
    person_opp, person_closer = reversal_flags(d[:, 0], d[:, 1])
    recovery = pd.DataFrame(dict(analyte=proteins, n_complete_triplets=n,
                                 log2FC_BA=means[0], log2FC_CB=means[1], log2FC_CA=means[2],
                                 opposite_signs=opposite, C_closer_to_A=closer,
                                 C_crosses_A=means[2]*means[0] < 0,
                                 residual_abs_ratio=np.abs(means[2])/np.abs(means[0]),
                                 n_men_with_opposite_signs=person_opp.sum(axis=0),
                                 n_men_with_C_closer=(person_closer & person_opp).sum(axis=0)))
    changes = pd.DataFrame(dict(patient=np.repeat(subjects, len(proteins)),
                                analyte=np.tile(proteins, len(subjects)),
                                complete_triplet=np.isfinite(d[:, 0]).ravel(),
                                opposite_signs=pd.array(np.where(np.isfinite(d[:, 0]), person_opp, np.nan).ravel(),
                                                        dtype="Float64"),
                                C_closer_to_A=pd.array(np.where(np.isfinite(d[:, 0]), person_closer, np.nan).ravel(),
                                                       dtype="Float64")))
    changes["opposite_signs"] = changes.opposite_signs.astype("boolean")
    changes["C_closer_to_A"] = changes.C_closer_to_A.astype("boolean")
    for i, visit in enumerate(VISITS):
        changes[f"log2_{visit}"] = values[:, i].ravel()
    for i, contrast in enumerate(CONTRASTS):
        changes[f"log2_{contrast}_available"] = (values[:, LATER[i]] - values[:, EARLIER[i]]).ravel()
    return recovery, changes


def permutation_recovery(triplets, recovery):
    n = len(triplets)
    permutations = np.array([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])
    rng = np.random.default_rng(SEED)
    allocations = np.vstack([np.zeros((1, n), dtype=int), rng.integers(6, size=(DRAWS, n))])
    outs = []
    for start in range(0, len(allocations), 512):
        ordering = permutations[allocations[start:start+512]]
        # Move the whole protein vector together and preserve within-subject
        # and cross-protein dependence, including the shared B in both effects.
        reshuffled = triplets[np.arange(n)[None, :, None], ordering, :]
        mean = np.nanmean(reshuffled, axis=1)
        opposite, closer = reversal_flags(mean[:, 1]-mean[:, 0], mean[:, 2]-mean[:, 1])
        outs.append(np.column_stack([opposite.sum(axis=1), (opposite & closer).sum(axis=1)]))
    names = ["opposite_signs_count", "opposite_and_closer_count"]
    draws = pd.DataFrame(np.vstack(outs), columns=names)
    assert draws.iloc[0].tolist() == [int(recovery.opposite_signs.sum()),
                                     int((recovery.opposite_signs & recovery.C_closer_to_A).sum())]
    result = []
    for metric in names:
        row = tail(draws[metric].to_numpy())
        result.append(dict(metric=metric, n_proteins=len(recovery), **row))
    result = pd.DataFrame(result)
    result["p_Holm"] = holm(result.p_upper)
    return result, draws.assign(analysis="reversal", contrast="A/B/C", draw=np.arange(len(draws)))


def tail(values):
    actual, null = values[0], values[1:]
    exceed = int(np.sum(null >= actual - 1e-10))
    return dict(observed=actual, n_permutations=len(null), exceedances=exceed, p_upper=(1+exceed)/len(values),
                null_median=np.median(null), null_95th=np.quantile(null, .95))


def holm(p):
    p = pd.Series(p)
    order = p.sort_values()
    adjusted = np.minimum(1, np.maximum.accumulate(order.to_numpy()*np.arange(len(p), 0, -1)))
    return pd.Series(adjusted, index=order.index).reindex(p.index)


def overlap_muscle(proteins, recovery, contrast_fit):
    genes = pd.Index([canonical(SELECTED_NAMES.get(name, name)) for name in proteins])
    assert genes.is_unique
    plasma = recovery.set_index("analyte")
    base = contrast_fit.loc[
        contrast_fit["mode"].eq("complete_triplets") & contrast_fit.contrast.eq("B-A")]
    base = base.set_index("analyte")
    muscle = pd.read_csv(TABLES / "pxd_differential.tsv", sep="\t", keep_default_na=False,
                         na_values=["NA"])
    models = ("all19_observed", "drop2_observed", "all19_paper_like")
    rows = []
    for model in models:
        resolved = representative(muscle.loc[muscle.model.eq(model)].set_index("Protein.Group"))
        selected = resolved.reindex(genes).set_axis(proteins)
        available_models = muscle.loc[muscle.gene.isin(genes)].groupby("gene").model.agg(
            lambda z: ";".join(sorted(set(z))))
        compared = pd.DataFrame(dict(analyte=proteins, gene=genes, muscle_model=model,
                                     named_plasma_type=genes.isin(FOCUS),
                                     plasma_n_triplets=base.loc[proteins, "n"].to_numpy(),
                                     plasma_B_A=plasma.loc[proteins, "log2FC_BA"].to_numpy(),
                                     plasma_B_A_CI95_low=base.loc[proteins, "CI95_low"].to_numpy(),
                                     plasma_B_A_CI95_high=base.loc[proteins, "CI95_high"].to_numpy(),
                                     plasma_C_B=plasma.loc[proteins, "log2FC_CB"].to_numpy(),
                                     plasma_C_A=plasma.loc[proteins, "log2FC_CA"].to_numpy(),
                                     muscle_group=selected["Protein.Group"].to_numpy(),
                                     muscle_log2FC=selected.log2FC.to_numpy(),
                                     muscle_CI95_low=selected.CI95_low.to_numpy(),
                                     muscle_CI95_high=selected.CI95_high.to_numpy(),
                                     muscle_n_pairs_observed=selected.n_pairs_observed.to_numpy(),
                                     muscle_n_pairs_used=selected.n_pairs_used.to_numpy(),
                                     muscle_n_imputed_cells=selected.n_imputed_cells.to_numpy(),
                                     muscle_q=selected.q.to_numpy(),
                                     observed_in_any_muscle_differential_model=genes.isin(available_models.index),
                                     available_muscle_models=available_models.reindex(genes).fillna("").to_numpy()))
        product = compared.plasma_B_A * compared.muscle_log2FC
        compared["sign_agreement"] = np.select([product > 0, product < 0, product == 0],
                                                ["same", "opposite", "zero"], default="no tested muscle match")
        rows.append(compared)
    return pd.concat(rows, ignore_index=True)


def paired_classifier(x, subjects, contrast):
    """Fixed-ridge logistic on mean-centered pairs, with whole-man holdouts."""
    n, _, p = x.shape
    rng = np.random.default_rng(SEED + (1 if contrast == "B-A" else 2))
    codes = np.r_[0, 1 + rng.choice(2**n - 1, size=DRAWS, replace=False)]
    signs = 1 - 2 * ((codes[None, :] >> np.arange(n)[:, None]) & 1)
    fold = []
    for held in range(n):
        keep = np.arange(n) != held
        med = np.nanmedian(x[keep].reshape(-1, p), axis=0)
        train = np.where(np.isfinite(x[keep]), x[keep], med)
        test = np.where(np.isfinite(x[held]), x[held], med)
        change = train[:, 1] - train[:, 0]
        # Centering the two visits around their midpoint turns each pair
        # into symmetric, oppositely labeled examples. Scale on training only.
        scale = np.sqrt((change**2).mean(axis=0))
        scale = np.where(scale > 1e-8, scale, 1)
        train_design = with_intercept((change[:, None, :] / scale * np.array([-.5, .5])[None, :, None])
                                      .reshape(-1, p))
        test_design = with_intercept(((test[1]-test[0]) / scale)[None, :] * np.array([[-.5], [.5]]))
        labels = label_matrix(signs[keep])
        all_features = np.ones((p+1, 1), dtype=bool)
        weights = elastic(train_design, labels, all_features, ((0., .20),), dtype=np.float64)[0]
        fold.append(test_design @ weights)
    scores = np.stack(fold)
    metric_names = ["AUC", "accuracy", "pair_accuracy"]
    metrics = metric_array(scores, signs)
    np.testing.assert_allclose(metrics[:, 1], metrics[:, 2])
    bootstrap_rng = np.random.default_rng(SEED + 3)
    weights = bootstrap_rng.multinomial(n, np.full(n, 1/n), size=10000)
    intervals = np.quantile(subject_bootstrap(scores[..., 0], weights), [.025, .975], axis=0)
    gap = scores[:, 1, 0] - scores[:, 0, 0]
    correct, ties = int((gap > 0).sum()), int((gap == 0).sum())
    result = []
    for j in (0, 1):
        row = tail(metrics[:, j])
        exact = stats.binomtest(correct, n).proportion_ci() if j == 1 and not ties else None
        result.append(dict(contrast=contrast, metric=metric_names[j], n_men=n, n_features=p,
                           CI95_low=intervals[0, j], CI95_high=intervals[1, j],
                           n_correct_pairs=correct if j == 1 else np.nan,
                           n_tied_pairs=ties if j == 1 else np.nan,
                           exact_CI95_low=exact.low if exact else np.nan,
                           exact_CI95_high=exact.high if exact else np.nan, **row))
    first, second = contrast.split("-")[::-1]
    result = pd.DataFrame(result)
    predictions = pd.DataFrame(dict(contrast=contrast, patient=np.repeat(subjects, 2),
                                    visit=np.tile([first, second], n), truth=np.tile([0, 1], n),
                                    held_out_logit=scores[..., 0].ravel(),
                                    imputed_features=(~np.isfinite(x)).sum(axis=2).ravel()))
    draws = pd.DataFrame(metrics, columns=metric_names).assign(
        analysis="classifier", contrast=contrast, draw=np.arange(len(codes)),
        flip_code=pd.array(codes, dtype="Int64"))
    return result, predictions, draws


def run():
    from plasma_figures import plasma_figures

    meta, proteins, values, authors = load()
    subjects = meta.patient.unique()
    qc, patient = sample_qc(meta, values, proteins)
    fit, triplets = fit_contrasts(values, proteins)
    check = check_s3(fit, triplets, authors)
    reversal, changes = summarize_recovery(values, triplets, proteins, subjects)
    reversal_test, reversal_draws = permutation_recovery(triplets, reversal)
    overlap = overlap_muscle(proteins, reversal, fit)
    results, predictions, classifier_draws = zip(
        *(paired_classifier(values[:, [i, j]], subjects, key)
          for key, i, j in [("B-A", 0, 1), ("C-B", 1, 2)]))
    classified = pd.concat(results, ignore_index=True)
    classified["p_Holm"] = holm(classified.p_upper)
    all_draws = pd.concat([reversal_draws, *classifier_draws], ignore_index=True)
    for frame, tag in [
        (qc, "63_pxd024448_sample_qc"),
        (patient, "64_pxd024448_patient_qc"),
        (fit, "65_pxd024448_differential"),
        (check, "66_pxd024448_s3_crosscheck"),
        (changes, "67_pxd024448_patient_changes"),
        (reversal, "68_pxd024448_reversal"),
        (reversal_test, "69_pxd024448_reversal_permutation"),
        (overlap, "70_pxd024448_muscle_overlap"),
        (classified, "71_pxd024448_classifier_performance"),
        (pd.concat(predictions, ignore_index=True), "72_pxd024448_classifier_heldout"),
        (all_draws, "73_pxd024448_permutation_draws"),
    ]:
        save(frame, tag)
    plasma_figures(triplets, proteins, subjects, fit, overlap)
    print("PXD024448 paired audit, recovery, cross-study comparisons and classification complete.",
          flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run()
