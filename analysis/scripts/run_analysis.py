"""Reproduce the two processed-data analyses. Run from any working directory."""
import os
import platform
import sys
import tempfile

import numpy as np
import pandas as pd
import scipy

from io_data import FIGURES, ROOT, TABLES, geo_data, protein_data, save
from integration import compare, heterogeneity
from proteomics import audit, compute, representative
from transcriptomics import compute_geo


def run():
    TABLES.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    import gseapy
    import matplotlib
    from pathways import collections, focused_scores, perform_gsea
    from figures import make_figures

    backend = os.environ.get("ADT_MODEL_BACKEND", "python")
    if backend not in {"python", "limma"}:
        raise ValueError(f"Unknown ADT_MODEL_BACKEND {backend!r}")
    save(pd.DataFrame(dict(package=["Python", "NumPy", "pandas", "SciPy", "Matplotlib", "GSEApy", "Differential model backend"],
                           version=[platform.python_version(), np.__version__, pd.__version__,
                                    scipy.__version__, matplotlib.__version__, gseapy.__version__, backend])),
         "software_versions")
    prot, meta, attr = protein_data()
    p_qc, pairs, p_cor, candidates, p_fraction = audit(prot, meta)
    variants, features, baseline, followup = compute(prot, meta, attr, candidates)
    rna, geo_meta = geo_data()
    r_qc, r_cor, r_fraction, genes, matrix, averages, averaged, go = compute_geo(rna, geo_meta)
    libraries, focus = collections(go)

    mapping = representative(variants["all19_observed"])
    changes = followup - baseline
    gene_changes = changes.loc[mapping["Protein.Group"]].set_axis(mapping.index)
    scores, pathway_scores = focused_scores(focus, gene_changes, matrix, geo_meta, candidates, averaged)
    overlap, cross = compare(variants, genes, matrix, averages, averaged, geo_meta, focus)
    clusters = heterogeneity(changes, pairs)
    make_figures(prot, p_qc, pairs, p_cor, p_fraction, rna, r_qc, r_cor, r_fraction,
                 variants, genes, scores, pathway_scores, overlap, cross, clusters, focus)
    if "--skip-gsea" not in sys.argv:
        perform_gsea(variants, genes, averages, libraries)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix=".matplotlib-", dir=ROOT) as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("MPLBACKEND", "Agg")
        run()
