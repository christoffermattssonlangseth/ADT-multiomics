"""Public RMA matrix, treatment-blind probe selection, and GEO label permutations."""
from itertools import combinations

from math import comb

import numpy as np
import pandas as pd

from io_data import annotated_probes, canonical, save
from models import independent
from proteomics import pca


def probe_profiles(expression, annotation, mean_column="mean_RMA"):
    assert set(expression.index).issubset(annotation.index)
    annotation = annotation.reindex(expression.index).rename_axis("ID")
    annotation["raw_gene"] = annotation.gene
    annotation["gene"] = annotation.gene.map(canonical)
    annotation[mean_column] = expression.mean(axis=1)
    annotation["probe_sd"] = expression.std(axis=1)
    # Highest mean expression among uniquely mapped probes, without looking at treatment.
    mapped = annotation[annotation.gene.ne("")]
    priority = mapped.sort_index().sort_values(mean_column, ascending=False, kind="stable")
    gene_map = priority.drop_duplicates("gene").reset_index().set_index("gene")
    annotation["representative_probe"] = annotation.index.isin(gene_map.ID)
    annotation["n_probes_for_gene"] = annotation.gene.map(mapped.gene.value_counts())
    selected = expression.loc[gene_map.ID].set_axis(gene_map.index)
    averaged = expression.loc[mapped.index].groupby(mapped.gene).mean().reindex(gene_map.index)
    return annotation, gene_map, selected, averaged


def compute_geo(expression, info):
    annotation, go = annotated_probes()
    annotation, gene_map, gene_matrix, averaged = probe_profiles(expression, annotation)
    info = info.copy()
    info["missing_n"] = expression.isna().sum(axis=0)
    info["RMA_median"] = expression.median(axis=0)
    info["RMA_min"] = expression.min(axis=0)
    info["RMA_max"] = expression.max(axis=0)
    cor = expression.corr()
    info["median_sample_r"] = cor.where(~np.eye(len(info), dtype=bool)).median()
    # Highest variable 5,000 probes selected without group labels for QC PCA.
    top = annotation.probe_sd.nlargest(5000).index
    coords, fraction = pca(expression.loc[top].T.to_numpy())
    for i in range(3):
        info[f"PC{i+1}"] = coords[:, i]
    treated = info.treatment.eq("Goserelin").to_numpy()
    probes = annotation.assign(**independent(expression.to_numpy(), treated))
    genes = gene_map.assign(**independent(gene_matrix.to_numpy(), treated))
    averages = pd.DataFrame(independent(averaged.to_numpy(), treated), index=averaged.index)
    save(info, "geo_sample_qc", index=True)
    save(cor, "geo_sample_correlations", index=True)
    save(probes.sort_values("p"), "geo_probe_differential", index=True)
    save(genes.sort_values("p"), "geo_gene_differential", index=True)
    save(averages.sort_values("p"), "geo_gene_probe_average", index=True)
    go = {key: {canonical(symbol) for symbol in members} for key, members in go.items()}
    return info, cor, fraction, genes, gene_matrix, averages, averaged, go


def allocations(n, n_treated):
    mask = np.zeros((comb(n, n_treated), n), dtype=bool)
    for row, positions in enumerate(combinations(range(n), n_treated)):
        mask[row, list(positions)] = True
    return mask


def contrast_weights(mask):
    return mask / mask.sum(axis=1, keepdims=True) - ~mask / (~mask).sum(axis=1, keepdims=True)
