# ADT-multiomics

Re-analysis of public muscle (and plasma) omics datasets relevant to androgen deprivation therapy (ADT) with or without exercise.

- `analysis/` scripts, numbered tables and figures, and `REPORT.md` (start here)
- `paper/` LaTeX draft (`main.tex`, build with `tectonic main.tex`) and a one-page sample-size note
- `data/README.md` lists the public datasets and where to download them (PXD061070, GSE43437, GSE5106, GSE267512, GSE186045, PXD024448, PXD028435, PXD032969). Raw data are not stored in this repository.

## Key takeaways

1. **Mitochondrial (OXPHOS) direction is the main ADT signal, but modest.** In the 19-man ADT muscle proteome (PXD061070) no single protein passes a 5% FDR. The OXPHOS participant score falls by 0.45 log2 (95% CI -0.95 to +0.05; 15 of 19 men), and reaches conventional significance only after a post hoc exclusion of two men.
2. **Disuse gives the same direction, and exercise opposes it.** Five weeks of bedrest lowers the OXPHOS score (-0.25) and bedrest plus exercise raises it (+0.13; difference +0.38, q = 0.003; 6 vs 7 adults, 10 men and 3 women in total; RNA, healthy adults; neither arm alone passes correction). This supports OXPHOS as the lead pathway for the trial but cannot show that exercise rescues ADT.
3. **Public data cannot answer the ADT-by-exercise question.** No dataset has it, and none has adipose or plasma omics for ADT with or without exercise. That gap is what the trial fills.
4. **Gene-level agreement between datasets is weak.** Agreement with the ADT proteome is not distinguishable from chance for goserelin, testosterone, training and bedrest, and nothing passes correction across the pooled cross-study tests.
5. **The ADT effect is small relative to differences between men.** A leave-one-man-out classifier on all measured proteins (about 1,770 screened per fold) separates baseline from six months poorly (AUC 0.61), whereas the OXPHOS score read within a man ranks 15 of 19 pairs correctly (one-sided exact p = 0.0096; two-sided about 0.019). This favours a paired baseline and follow-up design with a prespecified pathway score as primary readout.
6. **Plan the sample size with the cautious numbers.** About 45 men for a paired within-arm OXPHOS change (13 if the two outliers are excluded), and roughly 340 per arm to detect an exercise effect that offsets half of the decline. A trial of 20-30 per arm is informative only for large effects on a few prespecified scores.
7. **Bedrest proteomes add weak protein-level support.** In single-fibre muscle proteomics (PXD028435) 10 days of bedrest lowers OXPHOS by -0.49 log2 in type 1 fibres (5 men, CI -1.34 to +0.37) and -0.33 after fibre-type adjustment (9 men), about the size seen in ADT on matched proteins, but nothing is corrected-significant and 11 filenames conflict with the annotation. Bedrest plasma (PXD032969) shows no general rise in the blood proteins that rose in ADT muscle (six-marker panel -0.03, p = 0.64), so the "blood content" explanation is neither supported nor excluded.
8. **Plasma responds cleanly to androgen suppression.** In PXD024448 all 31 selected proteins reverse after testosterone replacement, but the panel was selected on those same visits and only 4 of 9 proteins shared with ADT muscle agree in direction.
9. **Exploratory:** ferritin light chain (FTL) rises in ADT muscle (+0.93 log2, up in 16 of 19 men; nominal p = 0.001, q = 0.58). Macrophage markers were not quantified, so the source is unresolved.
10. **Design lessons:** a single bad run (subject 79, first injection, 41% missing) can drive a 19-man cohort. Prespecify QC and exclusion rules, run pooled reference samples across batches, and record prep batches.

All numbers are from `analysis/REPORT.md`; the post hoc choices are labelled there.

Draft, not peer reviewed.
