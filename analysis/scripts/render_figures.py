"""Redraw the ten figures from cached estimates and existing QC inputs."""
import os
import tempfile

import numpy as np
import pandas as pd

from extension_data import series
from io_data import DATA, ROOT, TABLES, geo_data, protein_data
from proteomics import center_columns, pca


def table(name, index=None):
    return pd.read_csv(TABLES / f"{name}.tsv", sep="\t", index_col=index)


def fractions(expression, qc, *, variable_only=False):
    """Recover the PCA axis labels from the same input as the cached scores."""
    if variable_only:
        expression = expression.loc[expression.std(axis=1).nlargest(5000).index]
    coords, fraction = pca(expression[qc.index].T.to_numpy())
    expected = qc[["PC1", "PC2", "PC3"]].to_numpy()
    # Eigenvector signs are arbitrary. Plots use the saved orientation.
    orientation = np.sign((coords[:, :3] * expected).sum(axis=0))
    np.testing.assert_allclose(coords[:, :3] * orientation, expected, rtol=2e-6, atol=1e-5)
    return fraction


def run():
    from figures import (
        concordance_plot, cross_plot, differential, focused_plot, four_study_pathways,
        geo_qc, pxd_qc, testosterone_qc, training_qc,
    )

    prot, _, _ = protein_data()
    p_qc = table("pxd_sample_qc", 0)
    pxd_qc(prot, p_qc, table("pxd_pair_qc", 0), table("pxd_sample_correlations", 0),
           fractions(center_columns(prot).dropna(), p_qc))

    rna, _ = geo_data()
    r_qc = table("geo_sample_qc", 0)
    geo_qc(rna, r_qc, table("geo_sample_correlations", 0), fractions(rna, r_qc, variable_only=True))

    pxd = table("pxd_differential")
    variants = {model: pxd[pxd.model.eq(model)] for model in ("all19_observed", "drop2_observed")}
    differential(variants, table("geo_gene_differential", "gene"))
    scores = table("pxd_subject_pathway_scores", "subject").T
    focused_plot(table("pathway_sample_scores"), scores, table("pxd_clusters"))
    tests = table("cross_tests")
    oxphos = tests.loc[tests.model.eq("primary") & tests.test.eq("Oxidative phosphorylation"),
                       "shared_members"].item().split(";")
    cross_plot(table("cross_matched_genes", "gene"), tests, {"Oxidative phosphorylation": oxphos})

    _, raw = series("GSE5106", read_values=True)
    t = np.log2(raw)
    t_qc = table("25_gse5106_sample_qc", 0)
    testosterone_qc(t, t_qc, table("26_gse5106_sample_correlations", 0),
                    fractions(t, t_qc, variable_only=True))

    r_qc = table("30_gse267512_sample_qc", 0)
    kept = r_qc[r_qc.included]
    feature_ids = table("33_gse267512_feature_differential", "ENSEMBL").index
    counts = pd.read_csv(DATA / "GSE267512" / "GSE267512_GeneCounts_RAW_DATA.csv.gz", index_col="ENSEMBL")
    counts = counts.loc[counts.index.isin(feature_ids), kept.index]
    depth = kept.raw_library_total * kept.TMM_factor
    log_cpm = np.log2(counts.div(depth, axis=1)*1e6 + .5)
    training_qc(r_qc, fractions(log_cpm, kept, variable_only=True), table("31_gse267512_pair_audit", 0))

    summary = table("37_four_study_pathway_scores")
    four_study_pathways(summary[summary.q_four_studies.notna()])
    concordance_plot(table("41_four_study_concordance"))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as temp:
        os.environ.setdefault("MPLCONFIGDIR", temp)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run()
