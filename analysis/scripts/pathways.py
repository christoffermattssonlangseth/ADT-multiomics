"""Rank-based GSEA and sample-level tests of the focused biological pathways."""
import gseapy
import numpy as np
import pandas as pd
from scipy import stats

from io_data import read_gmt, save
from models import bh
from proteomics import representative
from transcriptomics import allocations, contrast_weights

MITO_SUBUNITS = {f"C{roman}_subunits": f"Complex {roman} subunits"
                 for roman in ("I", "II", "III", "IV", "V")}
FOCUS_KEYS = {
    "HALLMARK_OXIDATIVE_PHOSPHORYLATION": "Oxidative phosphorylation",
    "HALLMARK_COAGULATION": "Coagulation",
    "HALLMARK_INFLAMMATORY_RESPONSE": "Inflammatory response",
    "HALLMARK_ANDROGEN_RESPONSE": "Androgen response",
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB": "TNFα via NF-κB",
    "Extracellular Matrix Organization": "ECM organization",
    "Citric Acid Cycle (TCA Cycle)": "TCA cycle",
    "Respiratory Electron Transport": "Respiratory electron transport",
    **MITO_SUBUNITS,
}


def collections(go):
    libraries = {
        "Hallmark_2025.1": read_gmt("h.all.v2025.1.Hs.symbols.gmt"),
        "Reactome_2024_Enrichr": read_gmt("Enrichr.Reactome_Pathways_2024.gmt"),
        "GO_GPL570_2016": go,
        "MitoCarta_3.0": read_gmt("MitoCarta3.0_complexes.gmt"),
    }
    flat = {key.upper(): genes for sets in libraries.values() for key, genes in sets.items()}
    focus = {name: flat[key.upper()] for key, name in FOCUS_KEYS.items()}
    return libraries, focus


def gsea_result(rank, sets, minimum=10, perms=1000):
    # For exact statistic ties the stable input order is gene symbol ascending.
    rank = rank.sort_index().sort_values(ascending=False, kind="stable")
    measured = {term: set(rank.index).intersection(genes) for term, genes in sets.items()}
    measured = {term: genes for term, genes in measured.items()
                if minimum <= len(genes) <= min(500, len(rank) - 1)}
    if not measured:
        return pd.DataFrame()
    def fit(subsets, permutations):
        result = gseapy.prerank(
            rnk=rank, gene_sets={k: sorted(v) for k, v in subsets.items()},
            min_size=minimum, max_size=500, permutation_num=permutations,
            weight=1, seed=20261216, threads=2, outdir=None, verbose=False,
            ascending=None, method="multilevel", sample_size=101, eps=1e-50).res2d
        return result.assign(nes_null_permutations=permutations)

    out = fit(measured, perms)
    uncalibrated = out["NOM p-val"].isna()
    if uncalibrated.any():
        subset = {term: measured[term] for term in out.loc[uncalibrated, "Term"]}
        out = pd.concat([out.loc[~uncalibrated], fit(subset, 8000)], ignore_index=True)

    out = out.drop(columns="Name").rename(columns={
        "Term": "pathway", "NOM p-val": "nominal_p", "FDR q-val": "gsea_fdr",
        "log2err": "log2_p_error", "Tag %": "tag_fraction",
        "Gene %": "rank_fraction", "Lead_genes": "leading_edge",
    })
    out["n_measured"] = out.pathway.map(lambda term: len(measured[term]))
    out["n_reference"] = out.pathway.map(lambda term: len(sets[term]))
    for key in ["ES", "NES", "nominal_p", "gsea_fdr", "log2_p_error"]:
        out[key] = out[key].astype(float)
    eligible = out.nominal_p.notna()
    out.loc[eligible, "gsea_fdr"] = bh(out.loc[eligible, "nominal_p"])
    return out.sort_values(["gsea_fdr", "nominal_p", "pathway"])


def perform_gsea(variants, geo, geo_average, libraries):
    results = []
    for model, differential in {**variants, "geo_primary": geo, "geo_probe_average": geo_average}.items():
        primary = model in {"all19_observed", "drop2_observed", "geo_primary"}
        ranks = differential.t if model.startswith("geo") else representative(differential).t
        requested = libraries if primary else {k: v for k, v in libraries.items()
                                              if k in {"Hallmark_2025.1", "MitoCarta_3.0"}}
        for library, sets in requested.items():
            result = gsea_result(ranks, sets, minimum=3 if library.startswith("MitoCarta") else 10,
                                 perms=1000)
            result.insert(0, "library", library)
            result.insert(0, "model", model)
            print(f"{model} {library}: {len(result)} sets", flush=True)
            results.append(result)
    save(pd.concat(results, ignore_index=True), "pathway_fgsea")


def mean_ci(x):
    delta = x.mean(axis=-1)
    bound = stats.sem(x, axis=-1) * stats.t.ppf(.975, x.shape[-1] - 1)
    return delta, delta - bound, delta + bound


def signflip_p(change):
    # Fix the first sign positive because both tails are pooled. Stream exact permutations.
    comparison = abs(change.sum(axis=1)) - 1e-10
    total = 2 ** (change.shape[1] - 1)
    bits = np.arange(change.shape[1] - 1, dtype=np.uint64)
    exceed = np.zeros(len(change), dtype=int)
    for start in range(0, total, 16384):
        indices = np.arange(start, min(start + 16384, total), dtype=np.uint64)
        signs = 2. * ((indices[:, None] >> bits) & 1) - 1.
        values = signs @ change[:, 1:].T + change[:, 0]
        exceed += np.sum(abs(values) >= comparison, axis=0)
    return exceed / total, total


def focused_scores(focus, change, geo_matrix, geo_info, candidates, geo_average):
    protein_scores, rna_scores, rows = {}, {}, []
    masked_datasets = {
        "all19_observed": change,
        "drop2_same_genes": change.dropna().drop(columns=candidates),
        "drop2_observed": change.drop(columns=candidates),
        "drop79_observed": change.drop(columns=[79]),
        "drop79_51_observed": change.drop(columns=[79, 51]),
    }
    treated = geo_info.treatment.eq("Goserelin").to_numpy()
    assignment = contrast_weights(allocations(len(treated), treated.sum()))
    weights = contrast_weights(treated[None, :])[0]
    for label, matrix in masked_datasets.items():
        # Require the same complete set of proteins to be averaged for every subject.
        full = matrix.dropna()
        scores = {name: full.reindex(sorted(genes & set(full.index))).mean(axis=0) for name, genes in focus.items()}
        scoreframe = pd.DataFrame(scores).T
        if label == "all19_observed":
            protein_scores = scoreframe
        p, tests = signflip_p(scoreframe.to_numpy())
        means, lower, upper = mean_ci(scoreframe.to_numpy())
        for i, (name, genes) in enumerate(focus.items()):
            members = sorted(set(full.index).intersection(genes))
            rows.append(dict(model=label, pathway=name, n_genes=len(members),
                             mean_log2FC=means[i], CI95_low=lower[i], CI95_high=upper[i],
                             p=p[i], assignments=tests, members=";".join(members)))
    for label, matrix in {"geo_primary": geo_matrix, "geo_probe_average": geo_average}.items():
        for name, genes in focus.items():
            members = sorted(set(matrix.index).intersection(genes))
            scores = matrix.loc[members].mean(axis=0).to_numpy()
            if label == "geo_primary":
                rna_scores[name] = scores
            effect = scores @ weights
            n, m = treated.sum(), (~treated).sum()
            pooled = ((n-1)*scores[treated].var(ddof=1) +
                      (m-1)*scores[~treated].var(ddof=1)) / (n+m-2)
            band = stats.t.ppf(.975, n+m-2) * np.sqrt(pooled * (1/n + 1/m))
            p = np.mean(abs(assignment @ scores) >= abs(effect)-1e-10)
            rows.append(dict(model=label, pathway=name, n_genes=len(members),
                             mean_log2FC=effect, CI95_low=effect-band, CI95_high=effect+band,
                             p=p, assignments=len(assignment), members=";".join(members)))
    results = pd.DataFrame(rows)
    results["q_focused"] = results.groupby("model").p.transform(lambda p: bh(p))
    save(results, "pathway_sample_scores")
    save(protein_scores.T.rename_axis("subject"), "pxd_subject_pathway_scores", index=True)
    save(pd.DataFrame(rna_scores, index=geo_matrix.columns).rename_axis("sample"),
         "geo_sample_pathway_scores", index=True)
    return protein_scores, results


def reference_pathway_scores(model, matrix, focus, treated=None):
    """The same equal-feature pathway scores and sample-level nulls as round 1."""
    measured = {name: sorted(genes.intersection(matrix.index)) for name, genes in focus.items()}
    scores = pd.DataFrame({name: matrix.loc[members].mean(axis=0)
                           for name, members in measured.items()})
    assert scores.notna().all().all()
    values = scores.to_numpy().T
    if treated is None:
        p, assignments = signflip_p(values)
        means, lower, upper = mean_ci(values)
        null = "exact paired sign flips (two-sided representatives)"
    else:
        n, m = treated.sum(), (~treated).sum()
        weights = contrast_weights(allocations(len(treated), n))
        means = values @ contrast_weights(treated[None, :])[0]
        variance = ((n-1)*values[:, treated].var(axis=1, ddof=1) +
                    (m-1)*values[:, ~treated].var(axis=1, ddof=1)) / (n+m-2)
        margin = stats.t.ppf(.975, n+m-2) * np.sqrt(variance * (1/n + 1/m))
        lower, upper = means - margin, means + margin
        p = (abs(values @ weights.T) >= abs(means[:, None])-1e-10).mean(axis=1)
        assignments = len(weights)
        null = "exact group labels"
    rows = pd.DataFrame(dict(model=model, pathway=list(measured),
                             n_genes=[len(x) for x in measured.values()],
                             mean_log2FC=means, CI95_low=lower, CI95_high=upper,
                             p=p, q_within_model=bh(p), assignments=assignments, null=null,
                             members=[";".join(x) for x in measured.values()]))
    return rows, scores
