"""Reproduce the observed-pair PXD032969 plasma bedrest analysis."""
from itertools import product
import os
import tempfile

import numpy as np
import pandas as pd
from scipy import stats

from bedrest_plasma_data import PLASMA, RED_CELL, load_plasma
from integration import rank_concordance
from io_data import ROOT, TABLES, canonical, read_gmt, save
from models import bh, paired
from proteomics import representative
from transcriptomics import allocations, contrast_weights

UNLOAD, RECOVERY = "BR10-BR0", "R+2-BR10"
CONTRASTS = {UNLOAD: ("BR0", "BR10"), RECOVERY: ("BR10", "R+2")}
OBS = "observed"
LOW = "low_tail"
CHECK = "omit_high_fibrinogen_visit"
NAMES = ("Plasma marker panel", "Red-cell and ferritin panel", "Hallmark coagulation",
         "Hallmark complement", "Hallmark OXPHOS", "MitoCarta OXPHOS complexes")
CAS, REP, ADT = "PXD024448 B-A", "PXD024448 C-B", "PXD061070"
# The anonymized minor-atrophy group was explicitly identified in Fig. 4B
# (doi:10.1002/jcsm.13146). No subject-level clinical values are exported.
MINOR_ATROPHY = {"S2", "S6", "S8"}
PROTEIN_TEST_MIN = 5


def gene_sets():
    hall = read_gmt("h.all.v2025.1.Hs.symbols.gmt")
    mito = set().union(*read_gmt("MitoCarta3.0_complexes.gmt").values())
    return dict(zip(NAMES, [set(PLASMA), set(RED_CELL), hall["HALLMARK_COAGULATION"],
                            hall["HALLMARK_COMPLEMENT"], hall["HALLMARK_OXIDATIVE_PHOSPHORYLATION"],
                            mito]))


def paired_visits(matrix, contrast):
    start, stop = CONTRASTS[contrast]
    pre = matrix.xs(start, axis=1, level="visit")
    post = matrix.xs(stop, axis=1, level="visit")
    subjects = pre.columns.intersection(post.columns).sort_values()
    return pre[subjects], post[subjects]


def fit_proteins(matrix, features, raw, handling_omission):
    min_fill = matrix.min(axis=1)-.5
    filled = matrix.T.fillna(min_fill).T
    outputs, paired_changes = [], {}
    for branch, values in ((OBS, matrix), (LOW, filled), ("unshifted", raw), (CHECK, handling_omission)):
        for contrast in CONTRASTS:
            pre, post = paired_visits(values, contrast)
            obs_pre, obs_post = (part[pre.columns] for part in paired_visits(matrix, contrast))
            n = len(pre.columns)
            change = post-pre
            observed_pairs = (obs_pre.notna() & obs_post.notna()).sum(axis=1)
            eligible = observed_pairs.ge(PROTEIN_TEST_MIN)
            test = change.loc[eligible]
            fit = features.loc[test.index].assign(
                n_men_with_both_visits=n,
                n_pairs_observed=observed_pairs.loc[test.index],
                n_pairs_used=test.notna().sum(axis=1),
                n_men_detected_first=obs_pre.loc[test.index].notna().sum(axis=1),
                n_men_detected_second=obs_post.loc[test.index].notna().sum(axis=1),
                **paired(test.to_numpy()))
            fit["n_imputed_cells"] = 0
            if branch == LOW:
                fit["n_imputed_cells"] = 2*n-fit.n_men_detected_first-fit.n_men_detected_second
            if branch == OBS:
                paired_changes[contrast] = test
            outputs.append(fit.reset_index().assign(branch=branch, contrast=contrast))
    protein = pd.concat(outputs, ignore_index=True)
    # Pool the two protein contrasts into one BH family for each analysis branch.
    protein["q"] = protein.groupby("branch").p.transform(bh)
    protein["n_tests_in_branch"] = protein.groupby("branch").p.transform("size")
    cols = ["branch", "contrast", "Protein.Group", "gene", "Genes", "Protein names",
            "log2FC", "CI95_low", "CI95_high", "t", "p", "q"]
    return protein[cols + protein.columns.difference(cols, sort=False).tolist()], paired_changes


def panel_scores(main, raw, strict, omission, eligible_groups, sets):
    from pathways import mean_ci, signflip_p

    panels, individuals = [], []
    names = list(sets)
    required = {}
    for branch, matrix in ((OBS, main), ("unshifted", raw), ("two_replicates_per_visit", strict),
                           (CHECK, omission)):
        for contrast in CONTRASTS:
            pre, post = paired_visits(matrix, contrast)
            subjects = pre.columns
            complete = pre.notna().all(axis=1) & post.notna().all(axis=1)
            genes = set(eligible_groups.index[eligible_groups.isin(complete.index[complete])])
            for name in names:
                keep = sorted(genes & sets[name])
                if branch in ("unshifted", CHECK):
                    # Isolate centering/sample removal without replacing panel members.
                    keep = required[contrast, name]
                    assert set(keep).issubset(genes)
                if branch == OBS:
                    required[contrast, name] = keep
                row = dict(branch=branch, contrast=contrast, panel=name, n_genes=len(keep),
                           n_reference_genes=len(sets[name]), n_pairs=len(subjects) if keep else 0,
                           members=";".join(keep), estimate=np.nan, CI95_low=np.nan,
                           CI95_high=np.nan, p=np.nan, permutations=0)
                if keep:
                    ids = eligible_groups.loc[keep]
                    base, end = pre.loc[ids].mean(axis=0), post.loc[ids].mean(axis=0)
                    d = (end-base).to_numpy()[None, :]
                    mean, lo, hi = mean_ci(d)
                    p, _ = signflip_p(d)
                    row.update(estimate=mean.item(), CI95_low=lo.item(), CI95_high=hi.item(),
                               p=p.item(), permutations=2**len(subjects))
                    individuals.append(pd.DataFrame(dict(branch=branch, contrast=contrast, panel=name,
                                                         subject=subjects, pre_score=base.to_numpy(),
                                                         post_score=end.to_numpy(), change=d[0])))
                panels.append(row)
    return pd.DataFrame(panels), pd.concat(individuals, ignore_index=True)


def reference_tables():
    adt = pd.read_csv(TABLES / "pxd_differential.tsv", sep="\t", keep_default_na=False,
                      na_values={"CI95_low": ["NA"], "CI95_high": ["NA"]})
    adt = representative(adt.loc[adt.model.eq("all19_observed")].set_index("Protein.Group"))
    g = pd.read_csv(TABLES / "65_pxd024448_differential.tsv", sep="\t")
    g = g.loc[g["mode"].eq("complete_triplets")].pivot(index="analyte", columns="contrast", values="log2FC")
    direction = pd.read_csv(TABLES / "68_pxd024448_reversal.tsv", sep="\t").set_index("analyte")
    for this, other in [("B-A", "log2FC_BA"), ("C-B", "log2FC_CB")]:
        np.testing.assert_allclose(g[this], direction.loc[g.index, other], atol=1e-8)
    aliases = {"CO6": "C6", "4HPPD": "HPD"}
    g["gene"] = [canonical(aliases.get(name, name)) for name in g.index]
    g = g.reset_index().set_index("gene")
    assert len(g) == 31 and g.index.is_unique
    return adt, g


def observed_fit(proteins, contrast):
    return representative(proteins.loc[proteins.branch.eq(OBS) & proteins.contrast.eq(contrast)]
                          .set_index("Protein.Group"))


def exact_concordance(bedrest, changes, ref_effect, definition, contrast):
    common = bedrest.index.intersection(ref_effect.dropna().index).sort_values()
    ref = ref_effect.loc[common].to_numpy()
    d = changes.loc[bedrest.loc[common, "Protein.Group"]].to_numpy()
    if len(common) < 3:
        return []
    flips = np.asarray(list(product([1., -1.], repeat=d.shape[1])))
    perm = np.nan_to_num(d) @ flips.T / np.isfinite(d).sum(axis=1)[:, None]
    np.testing.assert_allclose(perm[:, 0], bedrest.loc[common, "log2FC"], atol=1e-10)
    r, signs, _ = rank_concordance(ref, perm)
    rows = []
    for metric, null, central in [("Spearman", r, 0), ("Sign agreement", signs, np.median(signs))]:
        p = np.mean(abs(null-central) >= abs(null[0]-central)-1e-10)
        rows.append(dict(endpoint="cross-study", comparison=definition, contrast=contrast,
                         metric=metric, n_genes=len(common), n_pairs=d.shape[1],
                         estimate=null[0], p=p, permutations=len(flips), null_center=central,
                         n_same_sign=int((np.sign(ref)*np.sign(perm[:, 0])>0).sum()),
                         members=";".join(common)))
    return rows


def cross_tables(diff, observations, sets, feature_groups, main):
    adt, s4 = reference_tables()
    fibre = pd.read_csv(TABLES / "80_pxd028435_protein_differential.tsv", sep="\t",
                        keep_default_na=False, dtype={"stratum": str})
    fibre = representative(fibre.loc[fibre.branch.eq("strict_observed") &
                                     fibre.contrast.eq("BR10-BR0") &
                                     fibre.stratum.eq("all_adjusted")].set_index("Protein.Group"))
    ox = sets[NAMES[4]] | sets[NAMES[5]]
    adt_scope = set().union(*[sets[name] for name in NAMES[:4]])
    all_targets = adt_scope | ox
    marker_rows, androgen_rows, tests = [], [], []
    for contrast in CONTRASTS:
        model = observed_fit(diff, contrast)
        raw_pre, raw_post = paired_visits(main, contrast)
        visits_detected = main.loc[feature_groups].notna().sum(axis=1).set_axis(feature_groups.index)
        coverage_change = (raw_post.loc[feature_groups]-raw_pre.loc[feature_groups]).set_axis(
            feature_groups.index)
        paired_count = coverage_change.notna().sum(axis=1)
        tested = model.reindex(sorted(all_targets))
        marker = pd.DataFrame(dict(
            contrast=contrast, bedrest_group=tested["Protein.Group"], bedrest_log2FC=tested.log2FC,
            bedrest_CI95_low=tested.CI95_low, bedrest_CI95_high=tested.CI95_high, bedrest_q=tested.q,
            n_bedrest_pairs_tested_group=tested.n_pairs_observed,
            maxquant_representative_any_coverage=feature_groups,
            n_bedrest_visits_measured=visits_detected, n_pairs_coverage_representative=paired_count,
            descriptive_bedrest_mean_for_coverage_group=coverage_change.mean(axis=1),
            adt_log2FC=adt.log2FC, adt_CI95_low=adt.CI95_low, adt_CI95_high=adt.CI95_high, adt_q=adt.q,
            single_fibre_BR10_B0_log2FC=fibre.log2FC.loc[fibre.index.isin(ox)],
        )).reindex(sorted(all_targets))
        marker["panels"] = [";".join(name for name, members in sets.items() if gene in members)
                             for gene in marker.index]
        marker["named_marker"] = marker.index.isin(PLASMA+RED_CELL)
        marker["ADT_positive"] = marker.adt_log2FC.gt(0) & marker.adt_log2FC.notna()
        fold_sign = marker.adt_log2FC * marker.bedrest_log2FC
        marker["agreement"] = np.select([fold_sign.gt(0), fold_sign.lt(0)],
                                        ["same", "opposite"], default="")
        marker_rows.append(marker.rename_axis("gene").reset_index().assign(contrast=contrast))
        g = s4.join(model[["Protein.Group", "log2FC", "n_pairs_observed", "q"]].rename(columns={
            "Protein.Group": "bedrest_group", "log2FC": "bedrest_log2FC", "q": "bedrest_q"}),
                    how="left")
        g["n_bedrest_visits_measured"] = visits_detected
        g["n_pairs_coverage_representative"] = paired_count
        g["quantified_any_bedrest_visit"] = g.n_bedrest_visits_measured.gt(0)
        g["tested_bedrest"] = g.bedrest_group.notna()
        for side in ("B-A", "C-B"):
            direction = g[side] * g.bedrest_log2FC
            g[f"agreement_vs_{side}"] = np.select([direction.gt(0), direction.lt(0)],
                                                  ["same", "opposite"], default="")
            tests.extend(exact_concordance(model, observations[contrast], s4[side],
                                           "PXD024448 "+side, contrast))
        androgen_rows.append(g.reset_index().assign(contrast=contrast))
        if contrast == UNLOAD:
            tests.extend(exact_concordance(model, observations[contrast],
                                           adt.log2FC.loc[adt.index.isin(adt_scope)], ADT, contrast))
    return pd.concat(marker_rows, ignore_index=True), pd.concat(androgen_rows, ignore_index=True), pd.DataFrame(tests)


def atrophy_tests(scores):
    rows = []
    for panel, group in scores.loc[scores.branch.eq(OBS) & scores.contrast.eq(UNLOAD)].groupby("panel"):
        group = group.sort_values("subject")
        marked = ~group.subject.isin(MINOR_ATROPHY).to_numpy()
        if len(marked) < 3 or min(marked.sum(), (~marked).sum()) < 2:
            continue
        d = group.change.to_numpy()
        observed = d[marked].mean()-d[~marked].mean()
        label = allocations(len(d), marked.sum())
        null = contrast_weights(label) @ d
        p = (abs(null) >= abs(observed)-1e-10).mean()
        ci = stats.ttest_ind(d[marked], d[~marked], equal_var=False).confidence_interval()
        rows.append(dict(endpoint="atrophy subgroup", comparison=panel, contrast=UNLOAD,
                         metric="More minus minor atrophy", n_pairs=len(group), n_more_atrophy=marked.sum(),
                         n_minor_atrophy=(~marked).sum(), estimate=observed, p=p, permutations=len(null),
                         CI95_low=ci.low, CI95_high=ci.high))
    return pd.DataFrame(rows)


def run():
    from plasma_bedrest_figures import bedrest_plasma_figures

    (main, raw, strict, omission), features, meta, visits, quality = load_plasma()
    panels = gene_sets()
    availability = main.notna().sum(axis=1)
    available = features.loc[availability.gt(0)].assign(n_pairs_observed=availability)
    groups = representative(available)["Protein.Group"]
    diff, observations = fit_proteins(main, features, raw, omission)
    panel, scores = panel_scores(main, raw, strict, omission, groups, panels)
    marker, hormone, cross = cross_tables(diff, observations, panels, groups, main)
    subgroup = atrophy_tests(scores)
    primary = panel.loc[panel.branch.eq(OBS) & panel.p.notna()].rename(
        columns={"panel": "comparison"}).assign(endpoint="paired panel", metric="Mean paired log2 change")
    all_targeted = pd.concat([primary.drop(columns=["branch"]), cross, subgroup], ignore_index=True)
    all_targeted["q_targeted"] = bh(all_targeted.p)
    all_targeted["n_tests_targeted_family"] = len(all_targeted)
    table_q = all_targeted.loc[all_targeted.endpoint.eq("paired panel")].set_index(
        ["contrast", "comparison"])["q_targeted"]
    panel["q_targeted"] = [table_q.get((r.contrast, r.panel), np.nan) if r.branch == OBS else np.nan
                           for r in panel.itertuples()]
    summary = diff.groupby(["branch", "contrast"], as_index=False).agg(
        n_groups_tested=("p", "size"), n_groups_FDR05=("q", lambda x: x.lt(.05).sum()),
        n_FDR05_increase=("log2FC", lambda x: ((x > 0) & diff.loc[x.index, "q"].lt(.05)).sum()),
        n_FDR05_decrease=("log2FC", lambda x: ((x < 0) & diff.loc[x.index, "q"].lt(.05)).sum()),
        min_q=("q", "min"), n_men=("n_men_with_both_visits", "first"),
        n_tests_in_branch=("n_tests_in_branch", "first"),
    )
    for table, tag, index in [
        (meta, "86_pxd032969_run_qc", True),
        (visits, "87_pxd032969_visit_qc", False),
        (quality, "88_pxd032969_qc_summary", False),
        (diff, "89_pxd032969_protein_differential", False),
        (scores, "90_pxd032969_participant_panel_scores", False),
        (panel, "91_pxd032969_panel_contrasts", False),
        (marker, "92_pxd032969_blood_and_mitochondrial_markers", False),
        (hormone, "93_pxd032969_androgen_panel_overlap", False),
        (all_targeted, "94_pxd032969_targeted_tests", False),
        (summary, "95_pxd032969_model_summary", False),
    ]:
        save(table, tag, index=index)
    bedrest_plasma_figures(diff, panel, marker, hormone, all_targeted, summary)
    print("PXD032969 plasma-only audit, paired fits and targeted analyses complete.", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as temp:
        os.environ.setdefault("MPLCONFIGDIR", temp)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run()
