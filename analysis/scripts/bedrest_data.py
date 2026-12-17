"""Audit the submitted GSE186045 TPM workbook and GEO sample metadata."""
import csv
import gzip
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

from io_data import DATA, RESOURCES, canonical, single_symbol

SOURCE = DATA / "GSE186045"
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
VISITS = {"pre-bedrest": "PRE", "post 5 week bedrest": "POST"}


def workbook():
    identifiers, symbols, values = [], [], []
    with ZipFile(SOURCE / "GSE186045_tpm_table.xlsx") as book:
        shared = ["".join(el.itertext())
                  for el in ElementTree.fromstring(book.read("xl/sharedStrings.xml"))]
        with book.open("xl/worksheets/sheet1.xml") as sheet:
            for _, row in ElementTree.iterparse(sheet, events=("end",)):
                if row.tag != XML + "row":
                    continue
                cells = {}
                for cell in row.findall(XML + "c"):
                    column = re.fullmatch(r"([A-Z]+)\d+", cell.get("r"))[1]
                    value = cell.findtext(XML + "v")
                    if value is not None:
                        cells[column] = shared[int(value)] if cell.get("t") == "s" else value
                if row.get("r") == "1":
                    assert cells == {"A": "Coding gene TPMs for each sample"}
                elif row.get("r") == "2":
                    assert [cells.pop(key) for key in ("A", "B")] == ["ensembl Gene ID", "Gene Name"]
                    header = cells
                    assert len(header) == len(set(header.values())) == 26
                elif cells.get("A") == "-" and cells.get("B") == "SUM":
                    totals = [float(cells[key]) for key in header]
                else:
                    identifier = cells["A"]
                    if not re.fullmatch(r"ENSG\d+(?:\.\d+)?", identifier):
                        raise ValueError(f"Unexpected TPM workbook row {row.get('r')}: {identifier}")
                    assert set(cells) == {"A", "B", *header}
                    identifiers.append(identifier)
                    symbols.append(cells["B"])
                    values.append([float(cells[key]) for key in header])
                row.clear()
    frame = pd.DataFrame(values, index=pd.Index(identifiers, name="ensembl_version"),
                         columns=header.values())
    assert frame.index.is_unique and frame.index.str.split(".").str[0].is_unique
    assert np.isfinite(frame.to_numpy()).all() and (frame >= 0).all().all()
    np.testing.assert_allclose(frame.sum(), totals, rtol=0, atol=1e-5)
    features = pd.DataFrame({"submitted_symbol": symbols}, index=frame.index)
    features["ensembl"] = frame.index.str.split(".").str[0]
    features["gene"] = features.submitted_symbol.map(single_symbol).map(canonical)
    return frame, features


def sample_metadata(columns):
    rows = {}
    filename = SOURCE / "GSE186045_series_matrix.txt.gz"
    with gzip.open(filename, "rt", encoding="utf-8") as handle:
        for record in csv.reader(handle, delimiter="\t"):
            if not record:
                continue
            key, *values = record
            if key == "!series_matrix_table_begin":
                break
            if key in {"!Sample_title", "!Sample_geo_accession"}:
                rows[key.removeprefix("!Sample_")] = values
            if key == "!Sample_characteristics_ch1":
                fields, entries = zip(*(value.split(": ", 1) for value in values))
                assert len(set(fields)) == 1 and fields[0] not in rows
                rows[fields[0]] = entries
    meta = pd.DataFrame(rows).rename(columns={
        "geo_accession": "sample", "subject id": "subject", "Sex": "sex",
        "subject age at sample biopsy": "geo_age", "sample regimen": "geo_regimen",
        "sample intervention": "geo_intervention",
    })
    meta["visit"] = meta.geo_regimen.map(VISITS)
    assert meta.visit.notna().all()
    meta["geo_age"] = meta.geo_age.astype(int)
    meta["tpm_column"] = meta.subject + "-" + meta.visit
    titles = meta.title.str.extract(r"^(\w+)-(pre|post) bedrest muscle biopsy RNA-seq library$")
    assert meta.tpm_column.equals(titles[0] + "-" + titles[1].str.upper())
    assert meta.tpm_column.is_unique and meta["sample"].is_unique
    assert set(meta.tpm_column) == set(columns), "GEO titles and workbook headers differ"
    pairs = meta.pivot(index="subject", columns="visit", values="sample")
    assert len(pairs) == 13 and pairs.notna().all().all()
    pre = meta.visit.eq("PRE")
    assert meta.loc[pre, "geo_intervention"].eq("Not applicable (Pre-regimen)").all()
    arm = meta.loc[~pre].set_index("subject").geo_intervention
    assert arm.value_counts().to_dict() == {"Exercise": 7, "Control": 6}
    meta["arm"] = meta.subject.map(arm)
    assert meta.groupby("subject").sex.nunique().eq(1).all()
    paper = pd.read_csv(RESOURCES / "GSE186045_published_sample_sheet.tsv", sep="\t")
    meta = meta.merge(paper, on=["subject", "visit"], how="left", validate="one_to_one")
    assert meta.paper_arm.equals(meta.arm)
    assert meta.paper_sex.equals(meta.sex.map({"male": "M", "female": "F"}))
    assert meta.genic_reads.notna().all()
    meta["age_agrees"] = meta.geo_age.eq(meta.paper_age)
    return meta.set_index("tpm_column").loc[list(columns)].rename_axis("tpm_column")


def study_data():
    tpm, features = workbook()
    samples = sample_metadata(tpm.columns)
    tpm.columns = samples["sample"]
    samples = samples.reset_index().set_index("sample")
    logged = np.log2(tpm + 1)
    features["n_biopsies_tpm_ge1"] = tpm.ge(1).sum(axis=1)
    features["mean_log2_tpm_plus1"] = logged.mean(axis=1)
    keep = features.n_biopsies_tpm_ge1.ge(6) & logged.max(axis=1).gt(logged.min(axis=1))
    return tpm, logged.loc[keep], features.loc[keep], samples


def sample_qc(tpm, logged, samples):
    samples = samples.assign(
        tpm_sum=tpm.sum(),
        n_nonzero_tpm=tpm.gt(0).sum(),
        n_tpm_ge1=tpm.ge(1).sum(),
        top20_tpm_fraction=tpm.apply(lambda x: x.nlargest(20).sum() / x.sum()),
    )
    cor = logged.corr()
    samples["median_r_to_other_biopsies"] = cor.where(~np.eye(len(cor), dtype=bool)).median()
    pca = logged.loc[logged.var(axis=1).nlargest(5000).index].T.to_numpy()
    u, s, _ = np.linalg.svd(pca - pca.mean(axis=0), full_matrices=False)
    for i in range(2):
        pc = u[:, i] * s[i]
        samples[f"PC{i+1}"] = pc * np.sign(pc[np.argmax(abs(pc))])
        samples[f"PC{i+1}_variance_fraction"] = s[i]**2 / (s @ s)
    pre, post = (samples.loc[samples.visit.eq(visit)].reset_index().set_index("subject")
                 for visit in ("PRE", "POST"))
    pre = pre.loc[post.index]
    pair = post[["arm", "sex", "matching_stratum"]].copy()
    for key in ["sample", "tpm_column", "geo_age", "paper_age", "genic_reads"]:
        pair[f"pre_{key}"], pair[f"post_{key}"] = pre[key], post[key]
    pair["ages_agree_with_paper"] = pre.age_agrees & post.age_agrees
    pair["paired_r"] = [cor.at[a, b] for a, b in zip(pre["sample"], post["sample"])]
    pair["nearest_other_biopsy_pre"] = [cor[a].drop(a).idxmax() for a in pre["sample"]]
    pair["nearest_other_biopsy_post"] = [cor[b].drop(b).idxmax() for b in post["sample"]]
    changes = logged[post["sample"]].to_numpy() - logged[pre["sample"]].to_numpy()
    pair["rms_log2_change"] = np.sqrt((changes**2).mean(axis=0))
    return samples, pair, cor, pd.DataFrame(changes, index=logged.index, columns=pair.index)
