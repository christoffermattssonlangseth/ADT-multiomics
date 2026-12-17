"""Reproduce the GSE186045 analysis from deposited TPM and cached reference data."""
import argparse
from itertools import product
import os
import tempfile

import numpy as np
import pandas as pd

from bedrest_data import sample_qc, study_data
from integration import cross_reference
from io_data import ROOT, TABLES, annotated_probes, canonical, save
from models import bh, independent, paired
from proteomics import representative
from run_extension import PXD, TESTOSTERONE, TRAINING, exact_arms
from transcriptomics import contrast_weights

STUDY = "GSE186045"
CONTROL, EXERCISE, INTERACTION = "control_change", "exercise_change", "exercise_minus_control"
CONTRASTS = (CONTROL, EXERCISE, INTERACTION)
OXPHOS = "Oxidative phosphorylation"


def fit_genes(change, features, treated):
    fits = {
        CONTROL: paired(change.loc[:, ~treated].to_numpy()),
        EXERCISE: paired(change.loc[:, treated].to_numpy()),
        INTERACTION: independent(change.to_numpy(), treated),
    }
    # Keep one representative per canonical symbol for scoring and cross-study
    # comparisons. Use pooled abundance, without looking at any contrast.
    ranked = features.loc[features.gene.ne("")].sort_values(
        ["mean_log2_tpm_plus1", "ensembl"], ascending=[False, True])
    selected = ranked.drop_duplicates("gene").index
    fits = {key: features.assign(symbol_representative=features.index.isin(selected), **result)
            for key, result in fits.items()}
    for key, fit in fits.items():
        assert np.isfinite(fit[["log2FC", "CI95_low", "CI95_high", "t", "p", "q"]]).all().all(), key
    np.testing.assert_allclose(fits[EXERCISE].log2FC - fits[CONTROL].log2FC,
                               fits[INTERACTION].log2FC, rtol=0, atol=1e-12)
    symbol_fits = {key: fit.loc[selected].set_index("gene") for key, fit in fits.items()}
    symbol_change = change.loc[selected].set_axis(features.loc[selected, "gene"])
    return fits, symbol_fits, symbol_change


def focused_paths(change, pairs, treated, focus):
    from pathways import reference_pathway_scores

    previous = pd.read_csv(TABLES / "pathway_sample_scores.tsv", sep="\t")
    pxd_members = set(previous.loc[previous.model.eq("all19_observed") &
                                   previous.pathway.eq(OXPHOS), "members"].item().split(";"))
    scopes = {"standard": focus, "ADT OXPHOS members": {OXPHOS: pxd_members}}
    results, profiles = [], []
    slices = {CONTROL: change.loc[:, ~treated], EXERCISE: change.loc[:, treated], INTERACTION: change}
    # Restrict arm reassignments to the five published male matching pairs
    # and the female trio, while preserving the number assigned in each.
    labels = exact_arms(treated) > 0
    restricted = np.ones(len(labels), dtype=bool)
    for stratum in pairs.matching_stratum.unique():
        group = pairs.matching_stratum.eq(stratum).to_numpy()
        restricted &= labels[:, group].sum(axis=1) == treated[group].sum()
    assert restricted[0] and restricted.sum() == 96
    restricted_weights = contrast_weights(labels[restricted])
    for scope, pathways in scopes.items():
        for key, submatrix in slices.items():
            interaction = key == INTERACTION
            rows, scores = reference_pathway_scores(key, submatrix, pathways,
                                                    treated=treated if interaction else None)
            rows = rows.assign(scope=scope, n_control=0 if key == EXERCISE else int((~treated).sum()),
                               n_exercise=0 if key == CONTROL else int(treated.sum()),
                               matched_strata_p=np.nan, matched_strata_assignments=np.nan)
            if interaction:
                rows["null"] = "exact unrestricted arm labels of participant changes"
                distribution = restricted_weights @ scores.to_numpy()
                # With a 1:2 female stratum, unrestricted mean differences may
                # have a nonzero center conditional on this composition.
                distance = abs(distribution - distribution.mean(axis=0))
                rows["matched_strata_p"] = (distance >= distance[0] - 1e-10).mean(axis=0)
                rows["matched_strata_assignments"] = len(distribution)
                scores = scores.join(pairs[["arm", "sex", "matching_stratum"]])
                profiles.append(scores.reset_index().melt(
                    id_vars=["subject", "arm", "sex", "matching_stratum"],
                    var_name="pathway", value_name="log2_change").assign(scope=scope))
            results.append(rows)
    results = pd.concat(results, ignore_index=True)
    main = results.scope.eq("standard")
    results.loc[main, "q_39_focused"] = bh(results.loc[main, "p"])
    rows = main & results.model.eq(INTERACTION)
    results.loc[rows, "q_13_matched_strata"] = bh(results.loc[rows, "matched_strata_p"])
    return results, pd.concat(profiles, ignore_index=True)


def reference_fits():
    pxd = pd.read_csv(TABLES / "pxd_differential.tsv", sep="\t", keep_default_na=False,
                      na_values={"CI95_low": ["NA"], "CI95_high": ["NA"]})
    refs = {PXD: representative(pxd[pxd.model.eq("all19_observed")].set_index("Protein.Group"))}
    for study, filename, model in [
        (TRAINING, "34_gse267512_gene_differential", "gse267512_primary"),
        (TESTOSTERONE, "28_gse5106_gene_differential", "gse5106_primary"),
    ]:
        table = pd.read_csv(TABLES / f"{filename}.tsv", sep="\t", index_col="gene",
                            keep_default_na=False)
        refs[study] = table.loc[table.model.eq(model)]
    assert all(fit.index.is_unique for fit in refs.values())
    return refs


def exact_flips(n):
    # First row must be the observed all-positive sign pattern.
    return np.array(list(product([1., -1.], repeat=n))) / n


def cross_study(fits, change, treated, focus):
    targets = {
        CONTROL: (change.loc[:, ~treated], exact_flips((~treated).sum()), "exact paired sign flips"),
        EXERCISE: (change.loc[:, treated], exact_flips(treated.sum()), "exact paired sign flips"),
        INTERACTION: (change, exact_arms(treated), "exact unrestricted arm labels of participant changes"),
    }
    all_tests, matched = [], []
    for study, reference in reference_fits().items():
        for key, (matrix, weights, null) in targets.items():
            overlap, tests = cross_reference(reference, fits[key], matrix, weights, focus)
            labels = dict(reference=study, target=STUDY, target_contrast=key)
            matched.append(overlap.assign(**labels).reset_index())
            all_tests.append(tests.assign(**labels, model="primary", null=null))
            print(f"Cross-study {study} / {key}: {len(overlap):,} genes, {len(weights):,} permutations",
                  flush=True)
    old = pd.read_csv(TABLES / "39_four_study_cross_tests.tsv", sep="\t", keep_default_na=False,
                      na_values=["NA"])
    old = old.loc[old.model.eq("primary")].rename(columns={"q": "q_four_study",
                                                            "n_tests_in_family": "n_four_study"})
    old = old.assign(target_contrast="published primary contrast")
    pooled = pd.concat([old, *all_tests], ignore_index=True)
    pooled["q"] = pooled.groupby("family").p.transform(bh)
    pooled["n_tests_in_family"] = pooled.groupby("family").p.transform("size")
    cols = ["model", "reference", "target", "target_contrast", "family", "test",
            "n", "statistic", "p", "q", "n_tests_in_family"]
    return pooled[cols + pooled.columns.difference(cols, sort=False).tolist()], pd.concat(matched, ignore_index=True)


def enrich(fits, libraries):
    from pathways import gsea_result

    results = []
    for key, fit in fits.items():
        for library, sets in libraries.items():
            minimum = 3 if library.startswith("MitoCarta") else 10
            result = gsea_result(fit.t, sets, minimum=minimum)
            uncalibrated = result.nominal_p.isna()
            if uncalibrated.any():
                subset = {term: sets[term] for term in result.loc[uncalibrated, "pathway"]}
                retry = gsea_result(fit.t, subset, minimum=minimum, perms=64000)
                result = pd.concat([result.loc[~uncalibrated], retry], ignore_index=True)
                calibrated = result.nominal_p.notna()
                result.loc[calibrated, "gsea_fdr"] = bh(result.loc[calibrated, "nominal_p"])
                result = result.sort_values(["gsea_fdr", "nominal_p", "pathway"])
            results.append(result.assign(model=key, library=library))
            print(f"GSEA {key} {library}: {len(result):,} sets", flush=True)
    gsea = pd.concat(results, ignore_index=True)
    calibrated = gsea.nominal_p.notna()
    gsea.loc[calibrated, "q_all_bedrest_enrichments"] = bh(gsea.loc[calibrated, "nominal_p"])
    return gsea


def run(stage):
    from pathways import collections

    _, go = annotated_probes()
    go = {key: {canonical(symbol) for symbol in members} for key, members in go.items()}
    libraries, focus = collections(go)
    tpm, logged, features, samples = study_data()
    samples, pairs, cor, change = sample_qc(tpm, logged, samples)
    treated = pairs.arm.eq("Exercise").to_numpy()
    fits, symbol_fits, symbol_change = fit_genes(change, features, treated)
    print(f"{len(tpm):,} submitted IDs, {len(features):,} retained, {len(symbol_change):,} unique symbols",
          flush=True)
    if stage != "gsea":
        from bedrest_figures import bedrest_figures
        pathways, scores = focused_paths(symbol_change, pairs, treated, focus)
        cross, matched = cross_study(symbol_fits, symbol_change, treated, focus)
        differential = pd.concat([fit.sort_values("p").assign(model=key).reset_index()
                                  for key, fit in fits.items()], ignore_index=True)
        summary = pd.DataFrame([
            dict(model=key, features_submitted=len(tpm), features_tested=len(fit),
                 symbol_representatives=int(fit.symbol_representative.sum()),
                 n_control=0 if key == EXERCISE else int((~treated).sum()),
                 n_exercise=0 if key == CONTROL else int(treated.sum()),
                 n_nominal_p_lt_05=int(fit.p.lt(.05).sum()), n_BH_q_lt_05=int(fit.q.lt(.05).sum()),
                 minimum_p=fit.p.min(), minimum_q=fit.q.min(),
                 top_ensembl_version=fit.p.idxmin(), top_gene=fit.loc[fit.p.idxmin(), "gene"])
            for key, fit in fits.items()
        ])
        for frame, tag, index in [
            (samples, "42_gse186045_sample_qc", True),
            (pairs, "43_gse186045_pair_audit", True),
            (cor, "44_gse186045_sample_correlations", True),
            (differential, "45_gse186045_differential", False),
            (scores, "46_gse186045_participant_scores", False),
            (pathways, "47_gse186045_pathway_scores", False),
            (cross, "49_five_study_cross_tests", False),
            (matched, "50_gse186045_matched_genes", False),
            (summary, "51_gse186045_model_summary", False),
        ]:
            save(frame, tag, index=index)
        bedrest_figures(samples, pairs, cor, pathways, scores, cross)
    if stage != "main":
        save(enrich(symbol_fits, libraries), "48_gse186045_fgsea")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    work = parser.add_mutually_exclusive_group()
    work.add_argument("--skip-gsea", action="store_const", const="main", dest="stage")
    work.add_argument("--gsea-only", action="store_const", const="gsea", dest="stage")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run(args.stage)
