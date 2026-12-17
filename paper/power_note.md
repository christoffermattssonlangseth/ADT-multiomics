# Sample-size note: muscle OXPHOS under ADT ± exercise

**Basis.** Participant-level change in the Hallmark OXPHOS protein score (6 months ADT minus baseline, log2), PXD061070, vastus lateralis, 19 men (`analysis/tables/pxd_subject_pathway_scores.tsv`). Two-sided α = 0.05, 80% power, normal approximation with a t-correction (checked for consistency, not exact t).

## Observed ADT effect

| Analysis | n | Mean change | SD of change | Standardised effect (dz) | Pairs for 80% power (within-arm) |
|---|---|---|---|---|---|
| All participants | 19 | −0.45 | 1.04 | 0.43 | 45 |
| Excluding two post hoc outliers (79, 58) | 17 | −0.30 | 0.36 | 0.84 | 13 |

The SD is dominated by two participants, so the two rows are the plausible range, not two estimates of equal standing. The exclusion is our own rule (the original authors' exclusions are not stated), so row 2 is optimistic. Use row 1 for planning.

## Exercise vs usual care (between-arm comparison of change scores)

Per-arm n for 80% (90%) power, if exercise offsets a fraction of the ADT-induced OXPHOS decline:

| Exercise offsets | All 19 SD | Outlier-excluded SD |
|---|---|---|
| 100% (full prevention) | 86 (115) | 23 (31) |
| 50% | 340 (455) | 90 (119) |
| 33% | 779 (1043) | 204 (272) |

## Reading it

- A trial with about 20–30 men per arm is adequately powered for a **large** effect only (full prevention) and only if the spread of change is as small as in the outlier-excluded data.
- With the full-sample spread, a single mitochondrial pathway score is underpowered for realistic partial effects. This is a reason to prespecify a small number of pathway-level scores and use the **paired within-person design** (baseline + follow-up in every man), not to rely on single proteins.
- Secondary programmes (extracellular matrix, coagulation) have smaller standardised effects (dz 0.20 and 0.30 in all 19). They are exploratory, and ECM also rises with training in public data (GSE267512), so it is a poor marker of exercise counteracting ADT.
- The estimates come from one 19-man study, with winner's-curse bias likely. Treat them as order-of-magnitude.

## Caveats

- Effect and SD come from a protein score in ADT without exercise. Exercise-arm variance and trial attrition are unknown.
- The fraction of the ADT effect that exercise offsets is an assumption. No public dataset estimates it.
- Not exact t-test power. The correction is small at these n.
