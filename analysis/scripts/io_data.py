"""Read the public matrices and build the audited sample and gene maps."""
from collections import Counter, defaultdict
import csv
import gzip
from pathlib import Path, PureWindowsPath
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "data"
RESOURCES = ROOT / "resources"
TABLES = ROOT / "tables"
FIGURES = ROOT / "figures"


def save(frame, name, index=False):
    frame.to_csv(TABLES / f"{name}.tsv", sep="\t", index=index, na_rep="NA",
                 float_format="%.8g")


def run_name(path):
    return PureWindowsPath(path).stem


def xlsx_labels(path):
    namespace = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with ZipFile(path) as book:
        strings = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(el.itertext()) for el in strings]
        sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
    rows = []
    for row in sheet.findall(".//s:row", namespace):
        values = {}
        for cell in row.findall("s:c", namespace):
            val = cell.findtext("s:v", namespaces=namespace)
            if val is not None:
                values[re.sub(r"\d+$", "", cell.attrib["r"])] = (
                    shared[int(val)] if cell.attrib.get("t") == "s" else val)
        rows.append(values)
    header = next(i for i, row in enumerate(rows) if "ID Manuscript" in row.values())
    keys = {value: key for key, value in rows[header].items()}
    output = {}
    for row in rows[header + 1:]:
        label = row.get(keys["ID Manuscript"], "")
        match = re.fullmatch(r"(\d+)_(Pre|V3)", label)
        if match:
            name = run_name(row[keys["LCMS_FileName"]])
            assert name not in output
            output[name] = (int(match[1]), {"Pre": 0, "V3": 6}[match[2]], label)
    return output


def protein_data():
    source = DATA / "PXD061070"
    raw = pd.read_csv(source / "report.pg_matrix.tsv", sep="\t", index_col="Protein.Group")
    sdrf = pd.read_csv(source / "PXD061070_community_annotated.sdrf.tsv", sep="\t")
    sheet = xlsx_labels(source / "LucasPaper_PRIDE_SampleListForSubmission.xlsx")
    matrix_cols = [name for name in raw if PureWindowsPath(name).suffix.lower() == ".raw"]
    runs = [run_name(name) for name in matrix_cols]
    assert len(set(runs)) == len(runs) == 38
    sdrf["run"] = sdrf["comment[data file]"].map(run_name)
    assert sdrf.run.is_unique
    meta = sdrf.set_index("run").loc[runs, [
        "characteristics[individual]", "characteristics[sampling time]", "comment[data file]"]]
    meta.columns = ["subject", "time_label", "raw_name"]
    meta["subject"] = meta.subject.astype(int)
    meta["month"] = meta.time_label.map({"0 month": 0, "6 month": 6})
    assert set(sheet) == set(runs) == set(sdrf.run)
    meta[["sheet_subject", "sheet_month", "study_id"]] = [sheet[run] for run in meta.index]
    meta["metadata_agrees"] = ((meta.subject == meta.sheet_subject) &
                               (meta.month == meta.sheet_month))
    meta["matrix_column_number"] = np.arange(1, 39)
    assert meta.metadata_agrees.all()
    assert (meta.groupby(["subject", "month"]).size().unstack() == 1).all().all()
    matrix = raw[matrix_cols].set_axis(runs, axis=1)
    attr = raw.drop(columns=matrix_cols)
    assert raw.index.is_unique and attr.shape[1] == 4
    meta["nonpositive_values"] = (matrix <= 0).sum(axis=0)
    return np.log2(matrix.where(matrix > 0)), meta, attr


def geo_data():
    metadata = {}
    path = DATA / "GSE43437" / "GSE43437_series_matrix.txt.gz"
    with gzip.open(path, "rt", encoding="latin1") as handle:
        for record in csv.reader(handle, delimiter="\t"):
            if not record:
                continue
            key, *values = record
            if key == "!series_matrix_table_begin":
                break
            if key in {"!Sample_title", "!Sample_geo_accession"}:
                metadata[key] = values
            if key == "!Sample_characteristics_ch1" and values[0].startswith(("treatment:", "age:")):
                key = values[0].split(":")[0]
                metadata[key] = [value.split(": ", 1)[1] for value in values]
        expr = pd.read_csv(handle, sep="\t", index_col=0, comment="!")
    info = pd.DataFrame(metadata).set_index("!Sample_geo_accession")
    info.index.name = "sample"
    info = info.rename(columns={"!Sample_title": "title"}).loc[expr.columns]
    info["subject"] = info.title.str.split("Subject-").str[-1]
    assert (info.title.str.split(",").str[0] == info.treatment).all()
    assert info.treatment.value_counts().to_dict() == {"Goserelin": 5, "Placebo": 4}
    assert expr.shape == (54675, 9) and expr.index.is_unique
    assert np.isfinite(expr.to_numpy()).all()
    return expr, info


def platform_table(path, columns):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if line.startswith("!platform_table_begin"):
                break
        return pd.read_csv(handle, sep="\t", comment="!", dtype=str,
                           usecols=["ID", *columns]).set_index("ID")


def unique_probe_symbols(annotation):
    symbol = annotation["Gene symbol"].fillna("").map(single_symbol)
    valid = annotation["Gene ID"].fillna("").str.fullmatch(r"\d+")
    return symbol.where(valid, "")


def annotated_probes():
    go_columns = [f"GO:{kind}{suffix}" for kind in ("Process", "Component", "Function")
                  for suffix in ("", " ID")]
    annotation = platform_table(RESOURCES / "GPL570.annot.gz", ["Gene symbol", "Gene ID", *go_columns])
    annotation["gene"] = unique_probe_symbols(annotation)
    go = defaultdict(set)
    term_names = defaultdict(Counter)
    for probe in annotation.loc[annotation.gene.ne("")].itertuples(name=None):
        data = dict(zip(annotation.columns, probe[1:]))
        gene = data["gene"]
        for kind in ("Process", "Component", "Function"):
            name, code = f"GO:{kind}", f"GO:{kind} ID"
            if pd.isna(data[name]) or pd.isna(data[code]):
                continue
            terms, ids = data[name].split("///"), data[code].split("///")
            if len(terms) != len(ids):
                continue
            for term, ontology_id in zip(terms, ids):
                if re.fullmatch(r"GO:\d{7}", ontology_id) and not term.startswith("NOT "):
                    go[(kind, ontology_id)].add(gene)
                    term_names[(kind, ontology_id)][term.partition(" [")[0]] += 1
    sets = {f"{kind} | {ontology_id} | {term_names[kind, ontology_id].most_common(1)[0][0]}": members
            for (kind, ontology_id), members in go.items()}
    return annotation[["Gene symbol", "Gene ID", "gene"]], sets


def single_symbol(field):
    if pd.isna(field):
        return ""
    genes = set(re.split(r";|///", field.upper().strip()))
    return next(iter(genes)) if len(genes) == 1 and "" not in genes else ""


def canonical_symbols():
    # Keep approved symbols and only the aliases with verified unique gene IDs.
    aliases = pd.read_csv(RESOURCES / "symbol_aliases.tsv", sep="\t", dtype=str)
    assert aliases.old_symbol.is_unique
    return aliases.set_index("old_symbol").approved_symbol.to_dict()


ALIASES = canonical_symbols()


def canonical(gene):
    return ALIASES.get(gene, gene)


def read_gmt(filename):
    sets = {}
    with open(RESOURCES / filename) as handle:
        for line in handle:
            name, _description, *genes = line.rstrip().split("\t")
            assert name not in sets, name
            sets[name] = {canonical(gene.upper()) for gene in genes if gene}
    return sets
