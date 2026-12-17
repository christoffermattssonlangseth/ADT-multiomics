# Public datasets (metadata + processed files only)

Downloaded 2026-12-16.

## PXD061070 (PRIDE) — Caeiro et al., Nat Commun 2026, doi:10.1038/s41467-026-73542-x
- Vastus lateralis DIA proteomics (Orbitrap Exploris 480; FragPipe 21.1 library, DIA-NN 1.8.2 quant)
- 19 men with prostate cancer, paired: baseline (0 month) and 6 months of ADT -> 38 runs. No exercise arm.
- report.pg_matrix.tsv: 1824 protein groups x 38 samples (column names are Windows .raw paths)
- PXD061070_community_annotated.sdrf.tsv: run -> individual + timepoint
- LucasPaper_PRIDE_SampleListForSubmission.xlsx: run -> study ID (e.g. 18_Pre / 18_V3)
- libraryGPF1.tsv: spectral library
- NOT downloaded: 41 raw/mzML files, about 90 GB
- The paper says 2 outlier subjects were excluded from analysis (the IDs are not given)

## GSE43437 (GEO) — Kvorning et al. (goserelin vs placebo + 8 wk strength training)
- Affymetrix HG-U133 Plus 2.0 (GPL570), vastus lateralis 4 h after last training session
- 9 healthy young men (19-31 y): 4 placebo, 5 goserelin; single timepoint, no baseline
- GSE43437_series_matrix.txt.gz: normalised expression, 54,675 probes

---
# Added 2026-12-16 (second round)

## GSE5106 (GEO) — testosterone vs placebo, HIV+ men with weight loss (PMID 17440010)
- Affymetrix HG-U133A 2.0 (GPL571), vastus lateralis, day 14 of weekly testosterone enanthate 300 mg or placebo
- 19 arrays (9 placebo, 10 testosterone), single timepoint (no baseline arrays in the series)
- Opposite direction to ADT (androgen gain). Caveat: HIV, weight loss, hypogonadal at entry, ART

## GSE311673 (GEO) — adipose RNA-seq, gender-affirming hormone therapy, before and 1 y after
- Subcutaneous white adipose tissue; 32 samples = 8 trans women (oestrogen + anti-androgen) and 8 trans men (testosterone), visits V1 and V3
- Closest public proxy for androgen deprivation in human fat, but oestrogen is a confounder
- BLOCKER: counts columns are A1..A28 / B1..B28 while GEO sample titles are MtFV1_i_1 etc.; the series matrix has no mapping. Cannot assign group or visit until the authors/GEO supply one
- Files: GSE311673_counts_raw.txt.gz (60,650 genes), series matrix

## GSE267512 (GEO) — 12 wk resistance training, young women, muscle RNA-seq (PMID 39393048)
- Vastus lateralis pre/post training, raw gene counts (about 40,500 genes), about 57 samples
- Exercise-response reference only; female, healthy, not ADT

## Third round: GSE186045 (bedrest ± exercise, muscle RNA-seq)
Muscle biopsy RNA-seq pre and post 5 weeks of bedrest, healthy young men (PMID 35133080; Krainski 2014 cohort). Samples carry an intervention label (Exercise or Control), so it is a disuse × exercise design, not an ADT dataset. Files: series matrix (metadata), `GSE186045_tpm_table.xlsx` (TPM, no raw counts).

## Fourth round: PXD024448 (plasma proteomics, chemical castration)
Giwercman et al., eLife 2022 (doi 10.7554/eLife.74638). 30 healthy men (19-32 y), plasma at three time points (A baseline, B after 3 weeks GnRH antagonist, C 2 weeks after testosterone undecanoate), label-free MS. `PXD024448/`: `supp_tables.xlsx` (figshare 10.6084/m9.figshare.14875431) and TSV extracts of Table S2 (all 676 proteins, no per-sample values), S3 (significant analytes), S4 (per-sample values for a panel of selected proteins). Raw files stay on PRIDE (not downloaded).

## Fifth round · PXD028435 single-fibre proteomics during bedrest

Murgia et al., PNAS Nexus 2022 ([doi:10.1093/pnasnexus/pgac086](https://doi.org/10.1093/pnasnexus/pgac086)). Single vastus lateralis fibres were sampled from ten men at baseline (BR0), day five (BR5) and day ten (BR10). The processed MaxQuant table at `PXD028435/ext/txt 6 Dicembre/proteinGroups.txt` contains 233 named bedrest LFQ runs and a pooled LFQ column. `PXD028435/PXD028435_community_annotated.sdrf.tsv` and `PXD028435/METADATA_annotation.txt` agree on participant, visit and fibre type for all 233 runs after parsing the Perseus directives. The SDRF's 30 astronaut soleus entries are outside the bedrest analysis. Some raw-file stems differ from the annotations. The analysis uses the agreed labels and reports an omission sensitivity. The processed archive and annotations suffice to reproduce the [bedrest analysis](../analysis/REPORT.md). Raw acquisitions were not used.

## Sixth round · PXD032969 plasma proteomics during bedrest and recovery

Murgia et al., JCSM 2023 ([doi:10.1002/jcsm.13146](https://doi.org/10.1002/jcsm.13146)). Ten men contributed plasma at BR0, BR10 and R+2. The processed bedrest file `PXD032969/ext/txt MarsPre Plasma with library/proteinGroups.txt` has 89 LFQ headers. The SDRF and `PXD032969/Metadata_bed_rest.xlsx` match 87 technical injections (30/30/27), representing 30 participant-visits and 86 nominal replicate slots. The unnamed pooled LFQ column, an unannotated named run and the cancer-serum SDRF rows are outside the analysis. The workbook supplies run, visit, participant and replicate labels. The article reports atrophy strata, but the workbook lacks participant-level muscle-volume measurements. See the [plasma bedrest analysis](../analysis/REPORT.md).
