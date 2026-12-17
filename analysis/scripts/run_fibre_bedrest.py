"""Reproduce the participant-level PXD028435 single-fibre analysis."""
import argparse
from itertools import product
import os
import tempfile

import numpy as np
import pandas as pd
from scipy import stats

from fibre_bedrest_data import (ADT_OX, ALL, FOCUS, IMPUTED, OX, RELAXED, STRICT,
                                aggregate, cell_audit, load, low_tail, paired_cells)
from integration import rank_concordance
from io_data import ROOT, TABLES, save
from models import bh, paired
from proteomics import representative

STRATA = ("1", "2A", "2X", ALL)
VISITS = ("BR5", "BR10")


def libraries_and_reference():
    from pathways import collections

    libraries, focus = collections({})
    libraries = {name: genes for name, genes in libraries.items() if genes}
    pxd = pd.read_csv(TABLES / "pxd_differential.tsv", sep="\t", keep_default_na=False,
                      na_values={"CI95_low": ["NA"], "CI95_high": ["NA"]})
    ref = representative(pxd[pxd.model.eq("all19_observed")].set_index("Protein.Group"))
    previous = pd.read_csv(TABLES / "pathway_sample_scores.tsv", sep="\t")
    adt_members = set(previous.loc[previous.model.eq("all19_observed") & previous.pathway.eq(OX),
                                   "members"].item().split(";"))
    adt_scores = pd.read_csv(TABLES / "pxd_subject_pathway_scores.tsv", sep="\t")
    assert len(adt_members) == 80 and adt_members.issubset(ref.index)
    np.testing.assert_allclose(adt_scores[OX].mean(), ref.loc[sorted(adt_members), "log2FC"].mean(),
                               atol=1e-8)
    focus[ADT_OX] = adt_members
    return libraries, {name: focus[name] for name in FOCUS}, ref


def representatives(frame, features):
    annotation = features.assign(n_pairs_observed=frame.notna().sum(axis=1))
    return representative(annotation.loc[annotation.n_pairs_observed.gt(0)])["Protein.Group"]


def protein_fit(change, features):
    available = change.notna().sum(axis=1)
    minimum = max(3, (change.shape[1]+1)//2)
    eligible = available.ge(minimum)
    matrix = change.loc[eligible]
    if matrix.empty:
        return None, minimum
    fit = features.loc[matrix.index].assign(n_pairs_observed=available.loc[matrix.index],
                                            **paired(matrix.to_numpy()))
    assert np.isfinite(fit[["log2FC", "t", "p", "q"]]).all().all()
    return fit, minimum


def pathway_scores(pre, end, gene_groups, focus, categories, fixed=None):
    from pathways import mean_ci, signflip_p

    subjects = pre.columns
    n = len(subjects)
    complete_groups = pre.notna().all(axis=1) & end.notna().all(axis=1)
    complete = gene_groups.index[gene_groups.isin(complete_groups.index[complete_groups])]
    if not n:
        complete = []
    summaries, scores, used = [], [], {}
    for name, genes in focus.items():
        members = sorted(set(complete).intersection(genes)) if fixed is None else fixed[name]
        # Fixed membership is used only in the imputation sensitivity on the same cells.
        assert set(members).issubset(set(complete))
        used[name] = members
        row = dict(pathway=name, n_genes=len(members), n_pairs=n,
                   members=";".join(members), subjects=";".join(subjects),
                   mean_log2FC=np.nan, CI95_low=np.nan, CI95_high=np.nan, p=np.nan,
                   sign_patterns=np.nan, n_decrease=np.nan, n_increase=np.nan)
        if members:
            selected = gene_groups.loc[members].to_list()
            base = pre.loc[selected].mean(axis=0)
            follow = end.loc[selected].mean(axis=0)
            values = (follow-base).to_numpy()[None, :]
            row.update(mean_log2FC=values.mean(), n_decrease=int((values < 0).sum()),
                       n_increase=int((values > 0).sum()))
            if n >= 2:
                p, _ = signflip_p(values)
                mean, low, high = mean_ci(values)
                row.update(mean_log2FC=mean.item(), CI95_low=low.item(), CI95_high=high.item(),
                           p=p.item(), sign_patterns=2**n)
            for person in subjects:
                scores.append(dict(pathway=name, subject=person, n_genes=len(members),
                                   matched_fibre_types=";".join(categories[person]),
                                   baseline_score=base[person], followup_score=follow[person],
                                   change=follow[person]-base[person]))
        summaries.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(scores), used


def descriptive_trajectories(matrix, gene_groups, focus):
    rows = []
    for fibre in ("1", "2A", "2X"):
        values = matrix.xs(fibre, axis=1, level="fibre_type")
        members = sorted(genes for genes, group in gene_groups.items()
                         if genes in focus[OX] and values.loc[group].notna().all())
        scores = values.loc[gene_groups.loc[members].to_list()].mean(axis=0).rename("score_log2")
        rows.append(scores.reset_index().assign(fibre_type=fibre, n_genes=len(members),
                                                 members=";".join(members)))
    return pd.concat(rows, ignore_index=True)


def adjust_p(frame, field, target, grouped=None):
    valid = frame[field].notna()
    if grouped is None:
        frame.loc[valid, target] = bh(frame.loc[valid, field])
    else:
        frame.loc[valid, target] = frame.loc[valid].groupby(grouped)[field].transform(bh)


def analyse(log, metadata, features, focus):
    passed = metadata.loc[metadata.passes_detection_qc]
    # The additive reference constant used by the ADT code cancels in contrasts.
    centred = log[passed.index] - log[passed.index].median(axis=0)
    main = aggregate(centred, passed, 2)
    branches = {
        STRICT: main,
        RELAXED: aggregate(centred, passed, 1),
        "strict_unshifted": aggregate(log, passed, 2),
        "strict_omit_filename_flags": aggregate(centred, passed[~passed.filename_flag], 2),
        IMPUTED: low_tail(main),
    }
    rows, scores, design, fits, matrices = [], [], [], {}, {}
    primary_sets = {}
    primary_groups = representatives(main, features)
    for branch, matrix in branches.items():
        gene_groups = representatives(matrix, features) if branch == RELAXED else primary_groups
        for visit in VISITS:
            contrast = visit + "-BR0"
            for stratum in STRATA:
                pre, post, categories = paired_cells(matrix, visit, stratum)
                n = len(categories)
                model_key = (branch, contrast, stratum)
                pair_key = (contrast, stratum)
                tags = dict(branch=branch, contrast=contrast, stratum=stratum)
                if stratum != "2X":
                    fixed = primary_sets[pair_key] if branch == IMPUTED else None
                    summary, ps, used = pathway_scores(pre, post, gene_groups, focus, categories, fixed)
                    if branch == STRICT:
                        primary_sets[pair_key] = used
                    rows.append(summary.assign(**tags))
                    if not ps.empty:
                        scores.append(ps.assign(**tags))
                change = post - pre
                fit, min_pair = (protein_fit(change, features)
                                 if branch in {STRICT, RELAXED} and stratum != "2X" else (None, np.nan))
                if fit is not None:
                    fits[model_key] = fit
                    matrices[model_key] = change
                design.append(dict(**tags, n_pairs=n, min_pairs_for_feature=min_pair,
                                   n_proteins_tested=len(fit) if fit is not None else 0,
                                   n_groups_observed_in_every_pair=change.notna().all(axis=1).sum() if n else 0,
                                   subjects=";".join(categories),
                                   matched_types_by_subject=";".join(f"{key}={','.join(types)}"
                                                                     for key, types in categories.items())))
    summary = pd.concat(rows, ignore_index=True)
    adjust_p(summary, "p", "q_within_contrast_and_stratum", ["branch", "contrast", "stratum"])
    adjust_p(summary, "p", "q_within_branch_pool", ["branch"])
    summary["n_tests_in_branch_pool"] = summary.groupby("branch").p.transform("count")
    trajectories = descriptive_trajectories(main, primary_groups, focus)
    differential = pd.concat([frame.reset_index().assign(branch=key[0], contrast=key[1], stratum=key[2])
                              for key, frame in fits.items()], ignore_index=True)
    return summary, pd.concat(scores, ignore_index=True), trajectories, pd.DataFrame(design), differential, fits, matrices


def cross_study(ref, fits, changes, focus):
    tests, matches = [], []
    for (branch, contrast, stratum), fit in fits.items():
        if contrast != "BR10-BR0":
            continue
        model = (branch, contrast, stratum)
        ranks = representative(fit)
        common = ranks.index.intersection(ref.index).sort_values()
        ref_x = ref.loc[common, "log2FC"].to_numpy()
        d = changes[model].loc[ranks.loc[common, "Protein.Group"]].to_numpy()
        flips = np.asarray(list(product([1., -1.], repeat=d.shape[1])))
        effects = np.nan_to_num(d) @ flips.T / np.isfinite(d).sum(axis=1)[:, None]
        np.testing.assert_allclose(effects[:, 0], ranks.loc[common, "log2FC"], atol=1e-12)
        rho, sign, _ = rank_concordance(ref_x, effects)
        membership = common.isin(focus[OX])
        adt_subset = common.isin(focus[ADT_OX])
        info = dict(branch=branch, contrast=contrast, stratum=stratum, n_shared_genes=len(common),
                    n_bedrest_pairs=d.shape[1], assignments=len(flips),
                    n_shared_hallmark_oxphos=membership.sum(),
                    n_shared_adt80_in_tested_genes=adt_subset.sum(),
                    adt_oxphos_mean=ref_x[membership].mean(),
                    bedrest_oxphos_mean=effects[membership, 0].mean())
        for test, null, center in [("Spearman log2FC", rho, 0),
                                   ("Sign concordance fraction", sign, np.median(sign))]:
            p = (abs(null-center) >= abs(null[0]-center)-1e-10).mean()
            tests.append(dict(**info, test=test, statistic=null[0], perm_null_center=center, p=p))
        matches.append(pd.DataFrame(dict(branch=branch, contrast=contrast, stratum=stratum,
                                         gene=common, hallmark_oxphos=membership,
                                         member_of_ADT_80_score=adt_subset,
                                         adt_group=ref.loc[common, "Protein.Group"].to_numpy(),
                                         fibre_group=ranks.loc[common, "Protein.Group"].to_numpy(),
                                         adt_log2FC=ref_x, bedrest_log2FC=effects[:, 0],
                                         n_bedrest_pairs=np.isfinite(d).sum(axis=1),
                                         agree=np.sign(ref_x)*np.sign(effects[:, 0]) > 0)))
    result = pd.DataFrame(tests)
    adjust_p(result, "p", "q_new_within_branch", ["branch"])
    result["reference"] = "PXD061070"
    result["target"] = "PXD028435"
    result["target_contrast"] = result.contrast + " " + result.stratum
    result["family"] = "global"
    # Add only the primary observed BR10 comparisons. Earlier family and
    # exploratory one-fibre sensitivities keep their separate q values.
    old = pd.read_csv(TABLES / "49_five_study_cross_tests.tsv", sep="\t")
    covered = old.loc[old.family.eq("global"), ["reference", "target", "target_contrast",
                                                "family", "test", "n", "statistic", "p", "q"]]
    pooled = pd.concat([covered.rename(columns={"q": "q_five_study"}),
                        result.loc[result.branch.eq(STRICT)].rename(columns={"n_shared_genes": "n"})],
                       ignore_index=True)
    pooled["q_expanded_global"] = bh(pooled.p)
    pooled["n_tests_in_expanded_global"] = len(pooled)
    return result, pd.concat(matches, ignore_index=True), pooled


def enrich(fits, libraries):
    from pathways import gsea_result

    results = []
    for (branch, contrast, stratum), fit in fits.items():
        # Primary analyses plus the day-ten type 2A fit that needs one-fibre cells.
        if branch != STRICT and (contrast, stratum) != ("BR10-BR0", "2A"):
            continue
        ranks = representative(fit).t
        for library, sets in libraries.items():
            minimum = 3 if library.startswith("MitoCarta") else 10
            result = gsea_result(ranks, sets, minimum=minimum)
            if result.empty:
                continue
            results.append(result.assign(branch=branch, contrast=contrast, stratum=stratum, library=library))
            print(f"GSEA {branch} {contrast} {stratum} {library}: {len(result):,} sets", flush=True)
    result = pd.concat(results, ignore_index=True)
    adjust_p(result, "nominal_p", "q_across_bedrest_enrichments", ["branch"])
    return result


def import_saved_fits():
    differential = pd.read_csv(TABLES / "80_pxd028435_protein_differential.tsv", sep="\t",
                               keep_default_na=False, na_values=["NA"])
    return {key: part.set_index("Protein.Group") for key, part in
            differential.groupby(["branch", "contrast", "stratum"], sort=False)}


def run(stage):
    libraries, focus, ref = libraries_and_reference()
    if stage == "gsea":
        save(enrich(import_saved_fits(), libraries), "81_pxd028435_fgsea")
        return
    from fibre_bedrest_figures import fibre_figures

    log, metadata, features, quality = load()
    paths, scores, trajectories, design, diff, fits, changes = analyse(log, metadata, features, focus)
    is_adt = paths.pathway.eq(ADT_OX) & paths.n_genes.gt(0)
    paths.loc[is_adt, "adt_log2FC_on_exact_same_members"] = paths.loc[is_adt, "members"].map(
        lambda value: ref.loc[value.split(";"), "log2FC"].mean())
    cross, matches, pooled = cross_study(ref, fits, changes, focus)
    for frame, tag, index in [
        (metadata, "74_pxd028435_fibre_qc", True),
        (cell_audit(metadata), "75_pxd028435_fibre_counts", False),
        (quality, "76_pxd028435_qc_summary", False),
        (design, "77_pxd028435_pair_design", False),
        (scores, "78_pxd028435_participant_scores", False),
        (paths, "79_pxd028435_pathway_contrasts", False),
        (diff, "80_pxd028435_protein_differential", False),
        (cross, "82_pxd028435_adt_cross_tests", False),
        (matches, "83_pxd028435_adt_matched_genes", False),
        (pooled, "84_six_study_global_cross_tests", False),
        (trajectories, "85_pxd028435_oxphos_trajectories", False),
    ]:
        save(frame, tag, index=index)
    fibre_figures(trajectories, paths, cross, matches)
    print("PXD028435 fibre, paired and cross-study outputs complete.", flush=True)
    if stage != "main":
        # Read the saved, fixed-precision statistics so --gsea-only reproduces
        # the same ranks, tie handling and enrichment output as a full run.
        save(enrich(import_saved_fits(), libraries), "81_pxd028435_fgsea")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--skip-gsea", action="store_const", const="main", dest="stage")
    mode.add_argument("--gsea-only", action="store_const", const="gsea", dest="stage")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as temp:
        os.environ.setdefault("MPLCONFIGDIR", temp)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run(args.stage)
