"""Extend the processed-data analyses with two GEO reference contrasts."""
from itertools import combinations
import os
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy import stats

from extension_data import compute_testosterone, compute_training
from integration import cross_reference
from io_data import ROOT, TABLES, annotated_probes, canonical, geo_data, save
from models import bh
from proteomics import representative
from transcriptomics import allocations, contrast_weights, probe_profiles

PXD = "PXD061070"
GOSERELIN = "GSE43437"
TESTOSTERONE = "GSE5106"
TRAINING = "GSE267512"


def load_original():
    pxd = pd.read_csv(TABLES / "pxd_differential.tsv", sep="\t", keep_default_na=False,
                      na_values={"CI95_low": ["NA"], "CI95_high": ["NA"]})
    proteome = representative(pxd[pxd.model.eq("all19_observed")].set_index("Protein.Group"))
    goserelin = pd.read_csv(TABLES / "geo_gene_differential.tsv", sep="\t", index_col="gene",
                            keep_default_na=False)
    rna, metadata = geo_data()
    annotation, go = annotated_probes()
    _, _, expression, _ = probe_profiles(rna, annotation)
    assert set(expression.index) == set(goserelin.index)
    go = {key: {canonical(symbol) for symbol in members} for key, members in go.items()}
    return proteome, goserelin, expression, metadata.treatment.eq("Goserelin").to_numpy(), go


def exact_arms(treated):
    labels = allocations(len(treated), treated.sum())
    observed = np.all(labels == treated, axis=1)
    assert observed.sum() == 1
    return contrast_weights(np.vstack([treated, labels[~observed]]))


def training_flips(n_subjects, draws=19999):
    rng = np.random.default_rng(20261216)
    signs = rng.choice([-1., 1.], size=(draws, n_subjects))
    return np.vstack([np.ones(n_subjects), signs]) / n_subjects


def compute_cross(primary, goserelin_x, goserelin_mask, t_fits, t_x, t_masks, r_fits, r_x, focus):
    tested, matched = [], []
    target_weights = {
        GOSERELIN: exact_arms(goserelin_mask),
        TESTOSTERONE: exact_arms(t_masks["gse5106_primary"]),
        TRAINING: training_flips(r_x["gse267512_primary"].shape[1]),
    }
    matrices = {GOSERELIN: goserelin_x, TESTOSTERONE: t_x["gse5106_primary"],
                TRAINING: r_x["gse267512_primary"]}
    hypotheses = [(PXD, GOSERELIN), (PXD, TESTOSTERONE), (PXD, TRAINING), (GOSERELIN, TRAINING)]
    for ref, target in hypotheses:
        overlap, result = cross_reference(primary[ref], primary[target], matrices[target],
                                          target_weights[target], focus, monte_carlo=target == TRAINING)
        tested.append(result.assign(reference=ref, target=target, model="primary"))
        matched.append(overlap.assign(reference=ref, target=target).reset_index())
        print(f"Cross-dataset permutations {ref} / {target}: {len(target_weights[target]):,}", flush=True)

    for model in ["gse5106_omit_odd", "gse5106_quantile"]:
        _, result = cross_reference(primary[PXD], t_fits[model], t_x[model],
                                    exact_arms(t_masks[model]), focus)
        tested.append(result.assign(reference=PXD, target=TESTOSTERONE, model=model))
    model = "gse267512_library_only"
    _, result = cross_reference(primary[PXD], r_fits[model], r_x[model], target_weights[TRAINING],
                                focus, monte_carlo=True)
    tested.append(result.assign(reference=PXD, target=TRAINING, model=model))
    tests = pd.concat(tested, ignore_index=True)
    tests["q"] = tests.groupby(["model", "family"]).p.transform(bh)
    tests["n_tests_in_family"] = tests.groupby(["model", "family"]).p.transform("size")
    cols = list(tests.columns)
    front = ["model", "reference", "target", "family", "test", "n", "statistic", "p", "q"]
    save(tests[front + [x for x in cols if x not in front]], "39_four_study_cross_tests")
    matches = pd.concat(matched, ignore_index=True)
    save(matches, "40_four_study_matched_genes")
    return tests


def concordance(primary, tests):
    rows = []
    common = set.intersection(*(set(model.index) for model in primary.values()))
    for ref, target in combinations(primary, 2):
        joined = primary[ref].log2FC.to_frame("reference").join(
            primary[target].log2FC.to_frame("target"), how="inner").sort_index()
        pair = tests.loc[tests.model.eq("primary") & tests.reference.eq(ref) & tests.target.eq(target)]
        signs = np.sign(joined.reference) * np.sign(joined.target)
        subset = joined.loc[sorted(common)]
        rho = stats.spearmanr(joined.reference, joined.target).statistic
        same = float((signs > 0).mean())
        if len(pair):
            observed = pair.set_index("test")
            assert np.isclose(rho, observed.loc["Spearman log2FC", "statistic"])
            assert np.isclose(same, observed.loc["Sign concordance fraction", "statistic"])
        def inferred(test, field):
            return float(observed.loc[test, field]) if len(pair) else np.nan
        rows.append(dict(reference=ref, target=target, pairwise_shared_genes=len(joined),
                         spearman_log2FC=rho, direction_agrees=same, direction_opposes=(signs < 0).mean(),
                         zero_effect_fraction=(signs == 0).mean(),
                         p_spearman=inferred("Spearman log2FC", "p"),
                         q_spearman=inferred("Spearman log2FC", "q"),
                         p_direction=inferred("Sign concordance fraction", "p"),
                         q_direction=inferred("Sign concordance fraction", "q"),
                         n_shared_by_all_four=len(common),
                         spearman_all_four_universe=stats.spearmanr(subset.reference, subset.target).statistic))
    result = pd.DataFrame(rows)
    save(result, "41_four_study_concordance")
    return result


def four_study_panel(focus, t_matrix, t_mask, r_change):
    from pathways import reference_pathway_scores
    original = pd.read_csv(TABLES / "pathway_sample_scores.tsv", sep="\t")
    original = original[original.model.isin(["all19_observed", "geo_primary"])].copy()
    original["study"] = original.model.map({"all19_observed": PXD, "geo_primary": GOSERELIN})
    original["null"] = np.where(original.study.eq(PXD),
                                 "exact paired sign flips (two-sided representatives)", "exact group labels")
    original = original.rename(columns={"q_focused": "q_within_model"})
    panels, profiles = [original], []
    for model, x in {**t_matrix, **r_change}.items():
        treated = t_mask.get(model)
        study = TESTOSTERONE if treated is not None else TRAINING
        frame, scores = reference_pathway_scores(model, x, focus, treated=treated)
        panels.append(frame.assign(study=study))
        if model.endswith("_primary"):
            profiles.append(scores.rename_axis("sample_or_subject").reset_index().assign(study=study))
    panel = pd.concat(panels, ignore_index=True)
    is_primary = panel.model.isin(["all19_observed", "geo_primary", "gse5106_primary", "gse267512_primary"])
    panel["q_four_studies"] = np.nan
    panel.loc[is_primary, "q_four_studies"] = bh(panel.loc[is_primary, "p"])
    save(panel, "37_four_study_pathway_scores")
    save(pd.concat(profiles, ignore_index=True), "38_new_sample_pathway_scores")
    return panel.loc[is_primary]


def enrich_new(libraries, t_fit, r_fit):
    from pathways import gsea_result
    results = []
    for model, fit in {**t_fit, **r_fit}.items():
        for library, sets in libraries.items():
            if not model.endswith("_primary") and library not in {"Hallmark_2025.1", "MitoCarta_3.0"}:
                continue
            result = gsea_result(fit.t, sets, minimum=3 if library.startswith("MitoCarta") else 10)
            result.insert(0, "library", library)
            result.insert(0, "model", model)
            print(f"{model} {library}: {len(result)} sets", flush=True)
            results.append(result)
    save(pd.concat(results, ignore_index=True), "36_new_pathway_fgsea")


def run():
    from pathways import collections
    from figures import extension_figures
    pxd, geo, geo_x, geo_mask, go = load_original()
    libraries, focus = collections(go)
    t = compute_testosterone()
    r = compute_training()
    _, _, _, _, t_fit, t_x, t_mask = t
    _, _, _, _, _, r_fit, r_change = r
    primary = {PXD: pxd, GOSERELIN: geo, TESTOSTERONE: t_fit["gse5106_primary"],
               TRAINING: r_fit["gse267512_primary"]}
    panel = four_study_panel(focus, t_x, t_mask, r_change)
    tests = compute_cross(primary, geo_x, geo_mask, t_fit, t_x, t_mask, r_fit, r_change, focus)
    concord = concordance(primary, tests)
    extension_figures(t, r, panel, concord)
    if "--skip-gsea" not in sys.argv:
        enrich_new(libraries, t_fit, r_fit)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run()
