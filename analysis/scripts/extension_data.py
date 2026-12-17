"""Processed array and paired RNA-seq reference analyses."""
import csv
import gzip

import numpy as np
import pandas as pd
from scipy import stats

from io_data import DATA, RESOURCES, canonical, platform_table, save, single_symbol, unique_probe_symbols
from models import independent, paired
from proteomics import pca, robust_z
from transcriptomics import probe_profiles


def series(accession, read_values=False):
    path = DATA / accession / f"{accession}_series_matrix.txt.gz"
    metadata = {}
    with gzip.open(path, "rt", encoding="latin1") as handle:
        for record in csv.reader(handle, delimiter="\t"):
            if not record:
                continue
            key, *values = record
            if key == "!series_matrix_table_begin":
                break
            if key in {"!Sample_title", "!Sample_geo_accession", "!Sample_platform_id", "!Sample_data_processing"}:
                metadata[key.removeprefix("!Sample_")] = values
            if key == "!Sample_characteristics_ch1":
                fields = [value.partition(": ") for value in values]
                keys = {key.lower() for key, delim, value in fields if delim}
                if len(keys) == 1 and keys.pop() in {"sex", "age of_donor", "treatment"}:
                    metadata[fields[0][0].lower()] = [value for _, _, value in fields]
        matrix = pd.read_csv(handle, sep="\t", index_col=0, comment="!") if read_values else None
    return pd.DataFrame(metadata).set_index("geo_accession"), matrix


def annotation_571(probes):
    native = RESOURCES / "GPL571.annot.gz"
    if native.exists():
        annotation = platform_table(native, ["Gene symbol", "Gene ID"])
        annotation["annotation_source"] = "GEO GPL571"
    else:
        fallback = RESOURCES / "GPL571_shared_GPL570_probe_annotation.tsv.gz"
        if fallback.exists():
            annotation = pd.read_csv(fallback, sep="\t", index_col="ID", dtype=str)
        else:
            shared = platform_table(RESOURCES / "GPL570.annot.gz", ["Gene symbol", "Gene ID"])
            assert probes.isin(shared.index).all(), "GPL570 lacks some GSE5106 probe IDs"
            annotation = shared.loc[probes].rename_axis("ID").copy()
            annotation["annotation_source"] = "GEO GPL570 exact probe-ID match"
            annotation.to_csv(fallback, sep="\t", compression={"method": "gzip", "mtime": 0})
    assert annotation.index.is_unique and probes.isin(annotation.index).all()
    annotation["gene"] = unique_probe_symbols(annotation)
    return annotation


def quantile_normalize(matrix):
    # Average sorted values across arrays, respecting tied intensities within each array.
    reference = np.sort(matrix.to_numpy(), axis=0).mean(axis=1)
    result = {}
    for array in matrix:
        counts = matrix[array].value_counts(sort=False).sort_index()
        start = np.r_[0, counts.cumsum().to_numpy()[:-1]]
        tied = pd.Series(np.add.reduceat(reference, start) / counts.to_numpy(), index=counts.index)
        result[array] = matrix[array].map(tied)
    return pd.DataFrame(result, index=matrix.index)


def sample_qc(matrix):
    correlation = matrix.corr()
    coords, fraction = pca(matrix.loc[matrix.std(axis=1).nlargest(5000).index].T.to_numpy())
    summary = pd.DataFrame(coords[:, :3], index=matrix.columns, columns=["PC1", "PC2", "PC3"])
    summary["median_sample_r"] = correlation.where(~np.eye(len(summary), dtype=bool)).median()
    summary["median_sample_r_robust_z"] = robust_z(summary.median_sample_r.to_numpy())
    summary["exact_duplicate_profile"] = matrix.T.duplicated(keep=False)
    return summary, correlation, fraction


def compute_testosterone():
    info, raw = series("GSE5106", read_values=True)
    assert raw.shape == (22277, 19) and raw.index.is_unique and set(raw.columns) == set(info.index)
    info = info.loc[raw.columns].rename_axis("sample")
    info["treatment"] = info.title.str.extract(r"^(Placebo|Testosterone) treated")[0]
    info["array_label"] = info.treatment.str[0] + info.title.str.extract(r"\((\d+)\)$")[0]
    assert info.treatment.value_counts().to_dict() == {"Testosterone": 10, "Placebo": 9}
    assert info.platform_id.eq("GPL571").all() and info.title.str.contains("day 14").all()
    assert np.isfinite(raw.to_numpy()).all() and (raw > 0).all().all()
    expression = np.log2(raw)
    annotation = annotation_571(expression.index)
    qc, cor, fraction = sample_qc(expression)
    info = info.join(qc)
    info["missing_n"] = raw.isna().sum(axis=0)
    for quantile in (0, .05, .50, .95, 1):
        info[f"raw_q{100*quantile:.0f}"] = raw.quantile(quantile)
    odd = info.median_sample_r.idxmin()
    info["excluded_in_sensitivity"] = info.index == odd
    treated = info.treatment.eq("Testosterone")
    profiles = {
        "gse5106_primary": expression,
        "gse5106_omit_odd": expression.drop(columns=odd),
        "gse5106_quantile": quantile_normalize(expression),
    }
    fit, gene_matrices, gene_meta, sensitivities = {}, {}, {}, []
    for model, x in profiles.items():
        annotations, gene_map, tx, averaged = probe_profiles(x, annotation, "mean_log2")
        mask = treated.loc[tx.columns].to_numpy()
        if model == "gse5106_primary":
            probe_fit = annotations.assign(**independent(x.to_numpy(), mask))
            save(probe_fit.sort_values("p"), "27_gse5106_probe_differential", index=True)
        fit[model] = gene_map.assign(**independent(tx.to_numpy(), mask))
        gene_matrices[model] = tx
        gene_meta[model] = mask
        if model == "gse5106_primary":
            alternate = "gse5106_probe_average"
            fit[alternate] = pd.DataFrame(independent(averaged.to_numpy(), mask), index=averaged.index)
            gene_matrices[alternate] = averaged
            gene_meta[alternate] = mask
    for model, frame in fit.items():
        primary = fit["gse5106_primary"]
        shared = primary.index.intersection(frame.index)
        sensitivities.append(dict(model=model, n_samples=len(gene_meta[model]), n_genes=len(frame),
                                  genes_BH05=(frame.q < .05).sum(), top_q=frame.q.min(),
                                  logFC_rho_vs_primary=stats.spearmanr(primary.loc[shared, "log2FC"],
                                                                     frame.loc[shared, "log2FC"]).statistic))
    save(pd.DataFrame(sensitivities), "29_gse5106_model_summary")
    save(pd.concat(fit, names=["model"]).reset_index().sort_values(["model", "p"]), "28_gse5106_gene_differential")
    save(info, "25_gse5106_sample_qc", index=True)
    save(cor, "26_gse5106_sample_correlations", index=True)
    return expression, info, cor, fraction, fit, gene_matrices, gene_meta


def tmm(counts, depth):
    """edgeR-style weighted trimmed mean of M values on a common library reference."""
    count = counts.to_numpy(dtype=float)
    lib = depth.to_numpy(dtype=float)
    upper = np.quantile(count / lib, .75, axis=0)
    ref = np.argmin(abs(upper - upper.mean()))
    reference = count[:, ref]
    factors = []
    for i, sample in enumerate(count.T):
        positive = (sample > 0) & (reference > 0)
        x, y = sample[positive], reference[positive]
        lx, ly = np.log2(x/lib[i]), np.log2(y/lib[ref])
        m, a = lx-ly, (lx+ly)/2
        var = (lib[i]-x)/(lib[i]*x) + (lib[ref]-y)/(lib[ref]*y)
        m_start, a_start = np.floor(.30*len(m)), np.floor(.05*len(a))
        m_rank, a_rank = stats.rankdata(m), stats.rankdata(a)
        keep = ((m_rank > m_start) & (m_rank <= len(m)-m_start) &
                (a_rank > a_start) & (a_rank <= len(a)-a_start) & (var > 0))
        assert keep.any()
        factors.append(2 ** np.average(m[keep], weights=1/var[keep]))
    factors = np.asarray(factors)
    return pd.Series(factors / stats.gmean(factors), index=counts.columns), counts.columns[ref]


def fit_training(counts, mapping, pairs, depth, factors, keep):
    log_cpm = np.log2(counts.loc[keep].div(depth*factors, axis=1)*1e6 + .5)
    pre = log_cpm[pairs.PRE].set_axis(pairs.index, axis=1)
    post = log_cpm[pairs.POST].set_axis(pairs.index, axis=1)
    change = post - pre
    summary = mapping.loc[change.index].assign(mean_log2CPM=log_cpm.mean(axis=1),
                                               **paired(change.to_numpy()))
    valid = summary.gene.ne("")
    priority = summary.loc[valid].sort_index().sort_values("mean_log2CPM", ascending=False, kind="stable")
    gene_fit = priority.reset_index().drop_duplicates("gene").set_index("gene")
    summary["representative_symbol"] = summary.index.isin(gene_fit.ENSEMBL)
    symbol_change = change.loc[gene_fit.ENSEMBL].set_axis(gene_fit.index)
    return summary, gene_fit, log_cpm, symbol_change


def compute_training():
    source = DATA / "GSE267512" / "GSE267512_GeneCounts_RAW_DATA.csv.gz"
    raw = pd.read_csv(source, index_col="ENSEMBL")
    info, _ = series("GSE267512")
    info = info.reset_index().set_index("title").rename_axis("sample")
    counts = raw.drop(columns="SYMBOL")
    assert counts.shape == (40514, 57) and counts.index.is_unique
    assert all(dtype.kind == "i" for dtype in counts.dtypes) and (counts >= 0).all().all()
    assert info.index.is_unique and set(counts.columns) == set(info.index) and info.sex.eq("Female").all()
    parsed = info.index.str.extract(r"^(?P<subject>[A-Z]+?)(?P<visit>PRE|POST)$")
    assert parsed.notna().all().all()
    assert np.array_equal(parsed.visit, info.treatment)
    info["subject"], info["age"] = np.asarray(parsed.subject), info["age of_donor"].astype(int)
    pairs = info.reset_index().pivot(index="subject", columns="treatment", values="sample")
    complete = pairs.dropna()
    info["included"] = info.subject.isin(complete.index)
    for side in ("PRE", "POST"):
        pairs[f"age_{side}"] = pairs[side].map(info.age)
    pairs["included"] = pairs.index.isin(complete.index)
    pairs["age_differs"] = pairs.included & pairs.age_PRE.ne(pairs.age_POST)
    all_depth = counts.sum(axis=0)
    counts = counts.loc[:, info.index[info.included]]
    depth = all_depth.loc[counts.columns]
    unscaled = counts.div(depth, axis=1) * 1e6
    support = (unscaled >= 1).sum(axis=1)
    keep = (support >= 12) & (counts.sum(axis=1) >= 15)
    factors, reference = tmm(counts.loc[keep], depth)
    mapping = pd.DataFrame({"submitted_symbol": raw.SYMBOL, "gene": raw.SYMBOL.map(single_symbol).map(canonical),
                            "n_samples_CPM_ge1": support, "total_counts_paired_samples": counts.sum(axis=1)})
    specifications = {
        "gse267512_primary": (factors, keep, complete),
        "gse267512_library_only": (pd.Series(1., index=depth.index), keep, complete),
        "gse267512_stricter_filter": (factors, support >= 24, complete),
    }
    fits, deltas, profiles, sensitivity = {}, {}, {}, []
    for model, (scale, threshold, model_pairs) in specifications.items():
        results, genes, matrix, change = fit_training(counts, mapping, model_pairs, depth, scale, threshold)
        if model == "gse267512_primary":
            features, primary_matrix = results, matrix
        fits[model], deltas[model], profiles[model] = genes, change, results
    primary = fits["gse267512_primary"]
    for model, genes in fits.items():
        matched = primary.index.intersection(genes.index)
        sensitivity.append(dict(model=model, pairs=len(complete), features=len(profiles[model]),
                                features_BH05=(profiles[model].q < .05).sum(),
                                features_BH05_up=((profiles[model].q < .05) & (profiles[model].log2FC > 0)).sum(),
                                features_BH05_down=((profiles[model].q < .05) & (profiles[model].log2FC < 0)).sum(),
                                representative_genes=len(genes), top_q=profiles[model].q.min(),
                                logFC_rho_vs_primary=stats.spearmanr(primary.loc[matched, "log2FC"],
                                                                   genes.loc[matched, "log2FC"]).statistic))
    qc, cor, fraction = sample_qc(primary_matrix)
    info = info.drop(columns=["age of_donor"]).join(qc)
    info["raw_library_total"] = all_depth
    info["TMM_factor"] = factors
    info["effective_library_total"] = all_depth * factors
    info["TMM_reference"] = info.index == reference
    pairs["paired_r"] = [cor.at[a,b] if use else np.nan
                         for a,b,use in zip(pairs.PRE,pairs.POST,pairs.included)]
    save(info, "30_gse267512_sample_qc", index=True)
    save(pairs, "31_gse267512_pair_audit", index=True)
    save(cor, "32_gse267512_sample_correlations", index=True)
    save(features.sort_values("p"), "33_gse267512_feature_differential", index=True)
    save(pd.concat(fits, names=["model"]).reset_index().sort_values(["model", "p"]), "34_gse267512_gene_differential")
    save(pd.DataFrame(sensitivity), "35_gse267512_model_summary")
    return primary_matrix, info, cor, fraction, pairs, fits, deltas
