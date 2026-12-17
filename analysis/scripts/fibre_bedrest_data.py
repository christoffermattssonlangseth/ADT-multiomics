"""Read and audit the public PXD028435 single-fibre LFQ matrix."""
import numpy as np
import pandas as pd

from io_data import DATA, canonical, single_symbol

SOURCE = DATA / "PXD028435"
MATRIX = SOURCE / "ext" / "txt 6 Dicembre" / "proteinGroups.txt"
METADATA = {
    "characteristics[individual]": "subject",
    "factor value[bed rest time]": "visit",
    "characteristics[fiber type]": "fibre_type",
}
PERSEUS = {"Categorical subject": "subject", "Categorical bed rest time": "visit",
           "Categorical fiber type": "fibre_type"}
SUBJECTS = [f"S{i}" for i in range(1, 11)]
VISITS = ["BR0", "BR5", "BR10"]
TYPES = ["1", "2A", "2X", "mix12a", "mix2ax"]
ALL = "all_adjusted"
STRICT = "strict_observed"
RELAXED = "one_fibre_observed"
IMPUTED = "strict_low_tail"
OX = "Oxidative phosphorylation"
ADT_OX = "ADT 80-protein OXPHOS set"
FOCUS = (OX, ADT_OX, "Complex I subunits", "Complex II subunits", "Complex III subunits",
         "Complex IV subunits", "Complex V subunits", "ECM organization", "Coagulation")
CELL = ["subject", "visit", "fibre_type"]
LFQ = "LFQ intensity "
FLAGS = ["Potential contaminant", "Reverse", "Only identified by site"]
MIN_DETECTED = 1000


def load():
    sdrf = pd.read_csv(SOURCE / "PXD028435_community_annotated.sdrf.tsv", sep="\t", dtype=str)
    assert sdrf["assay name"].is_unique
    keep = (sdrf["characteristics[organism part]"].eq("vastus lateralis") &
            sdrf["characteristics[individual]"].isin(SUBJECTS))
    metadata = sdrf.loc[keep].set_index("assay name")[list(METADATA)].rename(columns=METADATA)
    metadata.index.name = "run"
    perseus = pd.read_csv(SOURCE / "METADATA_annotation.txt", sep="\t", skiprows=1,
                          index_col=0, dtype=str).T
    assert perseus.index.str.startswith(LFQ).all()
    perseus.index = perseus.index.str.removeprefix(LFQ)
    perseus = perseus[list(PERSEUS)].rename(columns=PERSEUS)
    for name in CELL:
        # Perseus stores the categorical annotation directive on the first run.
        perseus[name] = perseus[name].str.replace(r"^#!\{[^}]+\}", "", regex=True)
    assert perseus.index.is_unique and set(metadata.index) == set(perseus.index)
    assert metadata[CELL].equals(perseus.loc[metadata.index, CELL])

    attrs = ["id", "Protein IDs", "Majority protein IDs", "Gene names", "Protein names"]
    matrix = pd.read_csv(MATRIX, sep="\t", usecols=lambda c: c.startswith(LFQ) or c in (*attrs, *FLAGS),
                         low_memory=False)
    assert LFQ in matrix, "Expected the MaxQuant pooled LFQ column"
    runs = [c.removeprefix(LFQ) for c in matrix if c.startswith(LFQ) and c != LFQ]
    assert len(set(runs)) == len(runs) == 233 and set(metadata.index) == set(runs)
    metadata = metadata.loc[runs].copy()
    assert set(metadata.subject) == set(SUBJECTS)
    assert set(metadata.visit) == set(VISITS) and set(metadata.fibre_type) == set(TYPES)
    assert metadata.groupby(["subject", "visit"]).ngroups == 30
    metadata["perseus_agrees"] = True
    pattern = r"(?i)MuscleFib(?:er|re)2?_(S\d+)_Day(\d+r?)_"
    from_name = metadata.index.str.extract(pattern, expand=True)
    metadata["filename_subject"] = from_name[0].to_numpy()
    metadata["filename_day"] = from_name[1].to_numpy()
    metadata["filename_visit"] = metadata.filename_day.map({"0": "BR0", "5": "BR5", "9": "BR10", "10": "BR10"})
    metadata["filename_no_standard_tokens"] = metadata.filename_subject.isna()
    metadata["filename_subject_disagrees"] = metadata.filename_subject.notna() & metadata.filename_subject.ne(metadata.subject)
    metadata["filename_visit_unresolved_or_disagrees"] = (
        metadata.filename_day.notna() & metadata.filename_visit.ne(metadata.visit))
    metadata["filename_flag"] = metadata[["filename_no_standard_tokens", "filename_subject_disagrees",
                                          "filename_visit_unresolved_or_disagrees"]].any(axis=1)

    flag = matrix[FLAGS].eq("+")
    clean = matrix.loc[~flag.any(axis=1)].set_index("id")
    clean.index = ("MQ" + clean.index.astype(str)).rename("Protein.Group")
    assert clean.index.is_unique
    lfq = clean[[LFQ + run for run in runs]].set_axis(runs, axis=1)
    assert lfq.notna().all().all() and (lfq >= 0).all().all()
    metadata["n_protein_groups_after_row_qc"] = len(lfq)
    metadata["n_detected"] = lfq.gt(0).sum(axis=0)
    metadata["missing_fraction"] = 1 - metadata.n_detected / len(lfq)
    metadata["passes_detection_qc"] = metadata.n_detected.ge(MIN_DETECTED)
    metadata["n_pass_qc_in_cell"] = metadata.groupby(CELL).passes_detection_qc.transform("sum")
    log = np.log2(lfq.where(lfq > 0))
    metadata["observed_log2_median"] = log.median(axis=0)
    stats = pd.DataFrame([
        ("SDRF_rows", len(sdrf)), ("SDRF_non_vastus_or_non_bedrest", int((~keep).sum())),
        ("MaxQuant_all_LFQ_headers", len(runs) + 1), ("Matched_individual_fibres", len(runs)),
        ("Pooled_LFQ_headers_excluded", 1), ("MaxQuant_protein_groups_submitted", len(matrix)),
        *[(name, int(flag[name].sum())) for name in FLAGS],
        ("Protein_groups_with_any_flag", int(flag.any(axis=1).sum())),
        ("Protein_groups_after_row_QC", len(clean)),
        ("Protein_groups_detected_in_any_bedrest_fibre", int(log.notna().any(axis=1).sum())),
        ("Detection_QC_min_groups", MIN_DETECTED),
        ("Runs_failing_detection_QC", int((~metadata.passes_detection_qc).sum())),
    ], columns=["quantity", "n"])
    features = clean[attrs[1:]].rename(columns={"Gene names": "Genes"})
    features["gene"] = features.Genes.map(single_symbol).map(canonical)
    features["mean_log2"] = log.mean(axis=1)
    return log, metadata, features, stats


def cell_audit(metadata):
    grid = pd.MultiIndex.from_product([SUBJECTS, VISITS, TYPES], names=CELL)
    counts = metadata.groupby(CELL).size().reindex(grid, fill_value=0)
    qc = metadata[metadata.passes_detection_qc]
    retained = qc.groupby(CELL).size().reindex(grid, fill_value=0)
    unflagged = qc[~qc.filename_flag].groupby(CELL).size().reindex(grid, fill_value=0)
    cell = pd.DataFrame(dict(n_submitted=counts, n_pass_qc=retained, n_unflagged=unflagged,
                             qualifies_strict=retained.ge(2), qualifies_relaxed=retained.ge(1),
                             qualifies_strict_unflagged=unflagged.ge(2)))
    return cell.reset_index()


def aggregate(log, metadata, min_fibres):
    values = {}
    for key, group in metadata.groupby(CELL):
        if len(group) < min_fibres:
            continue
        x = log[group.index]
        values[key] = x.median(axis=1).where(x.notna().sum(axis=1).ge(min_fibres))
    matrix = pd.DataFrame(values, index=log.index)
    matrix.columns = pd.MultiIndex.from_tuples(matrix.columns, names=CELL)
    return matrix


def low_tail(matrix):
    """Deterministic sensitivity on missing protein values in eligible cells."""
    out = matrix.copy()
    for fibre in matrix.columns.get_level_values("fibre_type").unique():
        cols = matrix.columns[matrix.columns.get_level_values("fibre_type") == fibre]
        values = matrix[cols]
        fill = values.min(axis=1) - .5
        out[cols] = values.T.fillna(fill).T
    return out


def paired_cells(matrix, visit, stratum):
    """Return matched baseline and follow-up arrays, plus eligible types per man.

    Composition-adjusted arrays use the same measured categories at both visits
    of a man, with equal weights over categories in which the protein pairs.
    """
    base = matrix.xs("BR0", axis=1, level="visit")
    post = matrix.xs(visit, axis=1, level="visit")
    both = base.columns.intersection(post.columns)
    if stratum != ALL:
        both = both[both.get_level_values("fibre_type") == stratum]
    both = both.sort_values()
    x, y = base[both], post[both]
    observed = x.notna() & y.notna()
    if not len(both):
        return x.droplevel("fibre_type", axis=1), y.droplevel("fibre_type", axis=1), {}
    pre = x.where(observed).T.groupby(level="subject").mean().T
    end = y.where(observed).T.groupby(level="subject").mean().T
    categories = {key: tuple(both[both.get_level_values("subject") == key].get_level_values("fibre_type"))
                  for key in pre}
    assert pre.columns.equals(end.columns)
    return pre, end, categories
