"""Cross-dataset rank and direction tests, and exploratory subject clustering."""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.spatial.distance import squareform, pdist

from io_data import save
from models import bh
from proteomics import representative
from transcriptomics import allocations, contrast_weights


def rank_concordance(reference, effects):
    """Spearman effect ranks and sign agreement for each target contrast."""
    ranks = stats.rankdata(effects, axis=0)
    ranks = (ranks - ranks.mean(axis=0)) / (len(reference) - 1)
    centered = stats.rankdata(reference) - (len(reference) + 1) / 2
    rho = centered @ ranks / (np.linalg.norm(centered) * np.linalg.norm(ranks, axis=0))
    agreement = np.mean(np.sign(reference[:, None]) * np.sign(effects) > 0, axis=0)
    return rho, agreement, ranks


def cross_test(protein, genes, expression, info, focus):
    pxd = representative(protein).rename(columns={
        "n_pairs_observed": "pxd_n_pairs", "Protein.Group": "protein_group"})
    columns = ["log2FC", "t", "q"]
    overlap = pxd[["protein_group", "pxd_n_pairs", *columns]].join(
        genes.reindex(columns=["ID", *columns]), how="inner", lsuffix="_protein", rsuffix="_rna").sort_index()
    all_weights = contrast_weights(allocations(len(info), sum(info.treatment == "Goserelin")))
    treated = info.treatment.eq("Goserelin").to_numpy()
    idx = np.flatnonzero(np.all(np.isclose(all_weights, contrast_weights(treated[None, :])), axis=1))
    assert len(idx) == 1
    sample_values = expression.loc[overlap.index].to_numpy()
    all_effects = sample_values @ all_weights.T
    assert np.allclose(all_effects[:, idx[0]], overlap.log2FC_rna)
    delta = overlap.log2FC_protein.to_numpy()
    rho, sign_agreement, ranks = rank_concordance(delta, all_effects)
    # Protein-defined tails, fixed while the GEO sample labels are permuted.
    top = overlap[overlap.t_protein > 0].nlargest(100, "t_protein").index
    bottom = overlap[overlap.t_protein < 0].nsmallest(100, "t_protein").index
    up, down = overlap.index.isin(top), overlap.index.isin(bottom)
    overlap["protein_rank_tail"] = np.where(up, "up_100", np.where(down, "down_100", "middle"))
    overlap["direction_agrees"] = np.sign(overlap.log2FC_protein) * np.sign(overlap.log2FC_rna) > 0

    def row(test, null, n, family, pxd_effect=np.nan, shared_members=""):
        observed = null[idx[0]]
        center = np.median(null) if test == "Sign concordance fraction" else 0
        p = np.mean(abs(null - center) >= abs(observed - center) - 1e-10)
        return dict(test=test, n=n, statistic=observed, p_exact=p, tests=len(null),
                    family=family, protein_mean_log2FC=pxd_effect, shared_members=shared_members)

    rows = [row("Spearman log2FC", rho, len(overlap), "global"),
            row("Sign concordance fraction", sign_agreement, len(overlap), "global"),
            row("Protein-up mean centered RNA rank", ranks[up].mean(axis=0), up.sum(), "global"),
            row("Protein-down mean centered RNA rank", ranks[down].mean(axis=0), down.sum(), "global"),
            row("Protein-up minus protein-down mean RNA rank", ranks[up].mean(axis=0) -
                ranks[down].mean(axis=0), up.sum() + down.sum(), "global")]
    for name, members in focus.items():
        shared = overlap.index.isin(members)
        nonmember = ~shared
        rho_rank = ranks[shared].mean(axis=0) - ranks[nonmember].mean(axis=0)
        rows.append(row(name, rho_rank, shared.sum(), "focused_sets", delta[shared].mean(),
                        ";".join(overlap.index[shared])))
    results = pd.DataFrame(rows)
    results["q_family"] = results.groupby("family").p_exact.transform(bh)
    return overlap, results


def compare(variants, genes, expression, averages, averaged, info, focus):
    branches = {
        "primary": (variants["all19_observed"], genes, expression),
        "drop2_protein": (variants["drop2_observed"], genes, expression),
        "drop79_protein": (variants["drop79_observed"], genes, expression),
        "unshifted_protein": (variants["all19_unshifted_observed"], genes, expression),
        "probe_average": (variants["all19_observed"], averages, averaged),
    }
    tables = {}
    for branch, (protein, rna, rna_matrix) in branches.items():
        overlap, result = cross_test(protein, rna, rna_matrix, info, focus)
        tables[branch] = result
        if branch == "primary":
            save(overlap, "cross_matched_genes", index=True)
            primary = overlap
    tests = pd.concat(tables, names=["model"]).reset_index(level="model")
    save(tests, "cross_tests")

    # GEO influence analysis for the global rho, holding the ADT protein profile fixed.
    x = expression.loc[primary.index]
    loo = {}
    for omitted in info.index:
        kept = info.drop(index=omitted)
        treated = kept.treatment.eq("Goserelin").to_numpy()
        delta = x[kept.index].to_numpy() @ contrast_weights(treated[None, :])[0]
        loo[omitted] = dict(treatment=info.loc[omitted, "treatment"],
                            spearman_log2FC=stats.spearmanr(primary.log2FC_protein, delta).statistic,
                            sign_concordance=np.mean(np.sign(primary.log2FC_protein) * np.sign(delta) > 0))
    save(pd.DataFrame.from_dict(loo, orient="index").rename_axis("omitted_sample"),
         "cross_geo_leave_one_out", index=True)
    return primary, tests


def silhouette(distance, clusters):
    matrices = []
    for cluster in sorted(set(clusters)):
        keep = clusters == cluster
        a = distance[np.ix_(keep, keep)].sum(axis=1) / max(1, keep.sum() - 1)
        b = np.column_stack([distance[np.ix_(keep, clusters == other)].mean(axis=1)
                             for other in set(clusters) if other != cluster]).min(axis=1)
        matrices.extend((b - a) / np.maximum(a, b) if keep.sum() > 1 else [0])
    return np.mean(matrices)


def heterogeneity(change, pairs):
    rng = np.random.default_rng(20261216)
    labels = pairs.index[pairs.excluded_in_sensitivity].to_list()
    assignments, summaries = [], []
    for name, matrix in {"all19": change, "drop2": change.drop(columns=labels)}.items():
        complete = matrix.dropna().T
        values = complete.to_numpy()
        tree = linkage(values, method="ward")
        order = leaves_list(tree)
        coassignment = {}
        for k in (2, 3):
            clusters = cut_tree(tree, n_clusters=k).ravel()
            distance = squareform(pdist(values))
            bootstrap = []
            for _ in range(500):
                genes = rng.integers(0, values.shape[1], values.shape[1])
                boot_tree = linkage(values[:, genes], method="ward")
                bootstrap.append(cut_tree(boot_tree, n_clusters=k).ravel())
            repeats = np.asarray(bootstrap)
            stable = np.mean(repeats[:, :, None] == repeats[:, None, :], axis=0)
            coassignment[str(k)] = pd.DataFrame(stable, index=complete.index, columns=complete.index)
            sizes = np.bincount(clusters)
            diag = np.eye(len(clusters), dtype=bool)
            same = (clusters[:, None] == clusters) & ~diag
            different = clusters[:, None] != clusters
            summaries.append(dict(model=name, k=k, complete_groups=values.shape[1],
                                  cluster_sizes=";".join(map(str, sizes)),
                                  silhouette=silhouette(distance, clusters),
                                  mean_coassignment_within=stable[same].mean(),
                                  mean_coassignment_between=stable[different].mean()))
            assignments.extend(dict(model=name, k=k, subject=complete.index[i],
                                    cluster=clusters[i] + 1, dendrogram_order=j+1)
                               for j, i in enumerate(order))
        save(pd.concat(coassignment, names=["k", "subject"]).reset_index(),
             f"pxd_cluster_coassignment_{name}")
    save(pd.DataFrame(assignments), "pxd_clusters")
    save(pd.DataFrame(summaries), "pxd_cluster_summary")
    return pd.DataFrame(assignments)


def cross_reference(reference, target, observations, weights, focus, monte_carlo=False):
    """Hold the reference fixed and permute target labels or paired signs."""
    shared = reference.index.intersection(target.index).sort_values()
    ref = reference.loc[shared, ["log2FC", "t"]].rename(columns=lambda key: f"reference_{key}")
    overlap = ref.join(target.loc[shared, ["log2FC", "t"]].rename(columns=lambda key: f"target_{key}"))
    delta = overlap.reference_log2FC.to_numpy()
    values = observations.loc[shared].to_numpy()
    actual = values @ weights[0]
    assert np.allclose(actual, overlap.target_log2FC)
    opposite = np.sign(delta) * np.sign(actual) < 0
    overlap["direction_agrees"] = np.sign(delta) * np.sign(actual) > 0
    overlap["direction_opposes"] = opposite

    # Select the two reference tails before permutation using reference moderated t.
    up = shared.isin(ref[ref.reference_t > 0].nlargest(100, "reference_t").index)
    down = shared.isin(ref[ref.reference_t < 0].nsmallest(100, "reference_t").index)
    overlap["reference_rank_tail"] = np.where(up, "up_100", np.where(down, "down_100", "middle"))
    names = ["Spearman log2FC", "Sign concordance fraction",
             "Reference-up mean centered target rank", "Reference-down mean centered target rank",
             "Reference-up minus reference-down target rank"]
    rows = [dict(test=name, family="global", n=n, ref_set_log2FC=np.nan,
                 target_set_log2FC=np.nan, within_set_opposite_fraction=np.nan, members="")
            for name, n in zip(names, [len(shared), len(shared), up.sum(), down.sum(), (up|down).sum()])]
    focus_weights = []
    for name, genes in focus.items():
        keep = shared.isin(genes)
        if not (0 < keep.sum() < len(shared)):
            continue
        focus_weights.append(keep/keep.sum() - (~keep)/(~keep).sum())
        rows.append(dict(test=name, family="focused_sets", n=keep.sum(),
                         ref_set_log2FC=delta[keep].mean(), target_set_log2FC=actual[keep].mean(),
                         within_set_opposite_fraction=opposite[keep].mean(),
                         members=";".join(shared[keep])))
    focus_weights = np.asarray(focus_weights)
    all_scores = np.empty((len(rows), len(weights)))
    for start in range(0, len(weights), 256):
        block = weights[start:start+256]
        effect = values @ block.T
        # The observed contrast is column zero; use the fitted effects for stable signs.
        if start == 0:
            effect[:, 0] = overlap.target_log2FC.to_numpy()
        rho, agreement, ranks = rank_concordance(delta, effect)
        rank_up, rank_down = ranks[up].mean(axis=0), ranks[down].mean(axis=0)
        all_scores[:, start:start+len(block)] = np.vstack(
            [rho, agreement, rank_up, rank_down, rank_up-rank_down, focus_weights @ ranks])
    centers = np.zeros(len(rows))
    centers[1] = np.median(all_scores[1, 1:] if monte_carlo else all_scores[1])
    centered = abs(all_scores - centers[:, None])
    # Column zero is the observed result. Including it gives the add-one p
    # for Monte Carlo sampling and the ordinary exact p for enumerated labels.
    p = (centered >= centered[:, [0]] - 1e-10).mean(axis=1)
    out = pd.DataFrame(rows).assign(statistic=all_scores[:, 0], p=p,
                                    permutation_evaluations=len(weights),
                                    null="paired sign flips, Monte Carlo" if monte_carlo else "exact group labels")
    return overlap, out
