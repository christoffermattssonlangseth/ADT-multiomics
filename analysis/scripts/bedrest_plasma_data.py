"""Reconcile PXD032969 bedrest-only technical injections and aggregate them."""
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from io_data import DATA, canonical, single_symbol

SOURCE = DATA / "PXD032969"
LFQ = "LFQ intensity "
VISITS = ("BR0", "BR10", "R+2")
SUBJECTS = [f"S{i}" for i in range(1, 11)]
PLASMA = ("FGA", "FGB", "FGG", "HP", "HPX", "ALB", "C3")
RED_CELL = ("HBB", "FTL", "FTH1")
FLAGS = ("Potential contaminant", "Reverse", "Only identified by site")
HANDLING_PROXY_CUTOFF = .20


def workbook_labels():
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with ZipFile(SOURCE / "Metadata_bed_rest.xlsx") as book:
        strings = ["".join(el.itertext())
                   for el in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//"+ns+"row"):
        values = {}
        for cell in row.findall(ns+"c"):
            value = cell.findtext(ns+"v")
            if value is not None:
                values[cell.attrib["r"].rstrip("0123456789")] = (
                    strings[int(value)] if cell.get("t") == "s" else value)
        assert list(values) == ["A", "B", "C", "D"]
        rows.append(list(values.values()))
    assert rows[0] == ["Identifier", "Bed rest time", "Subjects", "Replicate"]
    output = pd.DataFrame(rows[1:], columns=["run", "visit", "subject", "replicate"])
    assert output.run.str.startswith(LFQ).all()
    output["run"] = output.run.str.removeprefix(LFQ)
    assert output.run.is_unique
    return output.set_index("run")


def sdrf_labels():
    sdrf = pd.read_csv(SOURCE / "PXD032969_community_annotated.sdrf.tsv", sep="\t", dtype=str)
    keep = sdrf["characteristics[organism part]"].eq("blood plasma")
    meta = sdrf.loc[keep].rename(columns={"assay name": "run",
                                         "characteristics[time point]": "visit",
                                         "characteristics[individual]": "subject"})
    assert meta.run.is_unique and meta.visit.eq(meta["factor value[time point]"]).all()
    wb = workbook_labels()
    selected = meta.set_index("run")[["subject", "visit"]]
    assert set(selected.index) == set(wb.index)
    assert selected.equals(wb.loc[selected.index, ["subject", "visit"]])
    assert set(wb.subject) == set(SUBJECTS) and set(wb.visit) == set(VISITS)
    assert wb.groupby(["subject", "visit"]).ngroups == len(SUBJECTS)*len(VISITS)
    assert wb.visit.value_counts().to_dict() == {"BR0": 30, "BR10": 30, "R+2": 27}
    return wb, int((~keep).sum())


def aggregate(log, chosen, minimum_replicates=1):
    # First collapse distinct injections with the same workbook replicate ID.
    # This gives the three nominal replicate slots equal weight.
    levels = ["subject", "visit", "replicate"]
    injection = log[chosen.index].T.set_index(pd.MultiIndex.from_frame(chosen[levels]))
    replicates = injection.groupby(level=levels).median()
    groups = replicates.groupby(level=levels[:2])
    return groups.median().where(groups.count().ge(minimum_replicates)).T


def load_plasma():
    meta, other = sdrf_labels()
    file = SOURCE / "ext" / "txt MarsPre Plasma with library" / "proteinGroups.txt"
    attr = ["id", "Protein IDs", "Majority protein IDs", "Gene names", "Protein names"]
    mq = pd.read_csv(file, sep="\t", usecols=lambda c: c.startswith(LFQ) or c in (*attr, *FLAGS))
    raw_lfq = [c for c in mq if c.startswith(LFQ)]
    assert len(raw_lfq) == 89 and LFQ in raw_lfq
    names = [c.removeprefix(LFQ) for c in raw_lfq]
    assert set(meta.index).issubset(names)
    assert set(names)-set(meta.index) == {"", "R3_BR9_S8"}
    flags = mq[list(FLAGS)].eq("+")
    clean = mq.loc[~flags.any(axis=1)].set_index("id")
    clean.index = ("MQ" + clean.index.astype(str)).rename("Protein.Group")
    features = clean[attr[1:]].rename(columns={"Gene names": "Genes"}).copy()
    features["gene"] = features.Genes.map(single_symbol).map(canonical)
    lfq = clean[raw_lfq].set_axis(names, axis=1)
    assert lfq.notna().all().all() and (lfq >= 0).all().all()
    meta = meta.reindex(names)
    meta.index.name = "run"
    meta["used"] = meta.subject.notna()
    meta["exclusion_reason"] = np.where(meta.used, "",
                                        np.where(meta.index == "", "unnamed pooled LFQ",
                                                 "absent from both annotations"))
    meta["metadata_agrees"] = meta.used
    meta["n_detected_groups"] = lfq.gt(0).sum(axis=0)
    meta["missing_fraction"] = 1 - meta.n_detected_groups/len(lfq)
    log = np.log2(lfq.where(lfq > 0))
    meta["run_log2_median"] = log.median(axis=0)
    fibrinogen = features.gene.isin(PLASMA[:3])
    assert fibrinogen.sum() == 3
    meta["fibrinogen_LFQ_fraction"] = lfq.loc[fibrinogen].sum(axis=0)/lfq.sum(axis=0)
    meta["repeated_replicate_label"] = meta.used & meta.duplicated(
        ["subject", "visit", "replicate"], keep=False)
    keep = meta.loc[meta.used].copy()
    assert not lfq[keep.index].T.duplicated().any()
    assert keep.repeated_replicate_label.sum() == 2

    visits = []
    for (subject, visit), part in keep.groupby(["subject", "visit"]):
        matrix = log[part.index]
        cor = matrix.corr(min_periods=5).to_numpy()
        visits.append(dict(subject=subject, visit=visit, injections=len(part),
                           nominal_replicates=part.replicate.nunique(),
                           n_detected_any_injection=matrix.notna().any(axis=1).sum(),
                           median_injection_Pearson_r=np.median(cor[np.triu_indices(len(part), 1)]),
                           median_fibrinogen_LFQ_fraction=part.fibrinogen_LFQ_fraction.median()))
    visits = pd.DataFrame(visits)
    visits["flag_fibrinogen_fraction_gt_20pct"] = visits.median_fibrinogen_LFQ_fraction.gt(
        HANDLING_PROXY_CUTOFF)
    assert visits.flag_fibrinogen_fraction_gt_20pct.sum() == 1
    flagged = visits.loc[visits.flag_fibrinogen_fraction_gt_20pct, ["subject", "visit"]]
    suspect = flagged.iloc[0].tolist()
    meta["flag_fibrinogen_visit"] = meta.subject.eq(suspect[0]) & meta.visit.eq(suspect[1])

    centred = log - meta.run_log2_median
    features["mean_log2"] = log[keep.index].mean(axis=1)
    main = aggregate(centred, keep)
    raw = aggregate(log, keep)
    strict = aggregate(centred, keep, 2)
    omission = main.drop(columns=[tuple(suspect)])
    quality = pd.DataFrame([
        ("LFQ_headers", len(raw_lfq)), ("unlabelled_pooled_LFQ_headers", 1),
        ("unannotated_named_LFQ_runs", 1), ("nonplasma_SDRF_rows_ignored", other),
        ("annotated_plasma_injections", len(keep)), ("distinct_nominal_replicate_slots",
                                                     keep[["subject", "visit", "replicate"]].drop_duplicates().shape[0]),
        ("independent_participants", keep.subject.nunique()), ("participant_visits", len(visits)),
        ("submitted_protein_groups", len(mq)), *[(name, flags[name].sum()) for name in FLAGS],
        ("groups_excluded_by_any_flag", flags.any(axis=1).sum()),
        ("groups_after_row_QC", len(clean)), ("groups_detected_in_annotated_runs", main.notna().any(axis=1).sum()),
        ("ALB_flagged_contaminant_and_detected", int(
            (mq["Gene names"].eq("ALB") & flags["Potential contaminant"] &
             mq[[LFQ + run for run in keep.index]].gt(0).any(axis=1)).sum())),
        ("workbook_columns_with_muscle_loss", 0), ("handling_flagged_visit_count", len(flagged)),
    ], columns=["quantity", "n"])
    return (main, raw, strict, omission), features, meta, visits, quality
