"""Draw the GSE186045 figures at their final print dimensions."""
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from figures import axis_grid, colorbar, finish, heatmap, legend, panel, signed_color
from io_data import TABLES
import kistyle as style

ARMS = ("Control", "Exercise")
VISITS = ("PRE", "POST")
VISIT_MARKERS = ("o", "D")
MODELS = ("control_change", "exercise_change", "exercise_minus_control")
SIZES_CM = {
    "11_gse186045_qc": (17.4, 11.6),
    "12_gse186045_pathway_changes": (17.4, 13.0),
    "13_gse186045_cross_study": (17.4, 6.7),
}
DISPLAY = {
    "Oxidative phosphorylation": "Oxidative phosphorylation",
    "TCA cycle": "TCA cycle",
    "Respiratory electron transport": "Respiratory electron transport",
    **{f"Complex {i} subunits": f"Complex {i}" for i in ("I", "II", "III", "IV", "V")},
    "ECM organization": "ECM organization",
    "Coagulation": "Coagulation",
    "Inflammatory response": "Inflammatory response",
    "TNFα via NF-κB": "TNFα via NF-κB",
    "Androgen response": "Androgen response",
}


def canvas(stem, *args, **kwargs):
    style.use()
    width, height = SIZES_CM[stem]
    return plt.subplots(*args, figsize=(width / 2.54, height / 2.54),
                        layout="constrained", **kwargs)


def biopsy_markers(ax, samples, x, y):
    for arm, color in zip(ARMS, style.KI_CAT):
        for visit, marker in zip(VISITS, VISIT_MARKERS):
            rows = samples.loc[samples.arm.eq(arm) & samples.visit.eq(visit)]
            ax.scatter(rows[x], rows[y], s=18, marker=marker, color=color,
                       edgecolor=style.PLUM_DARK, linewidth=.45, zorder=3)


def qc_figure(samples, pairs, cor):
    stem = "11_gse186045_qc"
    fig, axes = canvas(stem, 2, 2)
    order = samples.sort_values(["arm", "subject", "visit"], ascending=[True, True, False])
    keys = [(a, v) for a in ARMS for v in VISITS]
    legend(fig, [f"{a} {v.lower()}" for a, v in keys],
           colors=[style.KI_CAT[ARMS.index(a)] for a, _ in keys], markers=VISIT_MARKERS * 2)

    ax = axes[0, 0]
    depth = samples.assign(reads_millions=samples.genic_reads / 1e6)
    biopsy_markers(ax, depth, "reads_millions", "n_tpm_ge1")
    for sex, subgroup in depth.groupby("sex"):
        ax.annotate(sex.capitalize(), (subgroup.reads_millions.mean(), 0.95),
                    xycoords=("data", "axes fraction"), va="top", ha="center",
                    fontsize=6.5, color=style.MUTED)
    ax.margins(x=.08, y=.15)
    ax.set(xlabel="Published genic reads (millions)", ylabel="Genes with TPM ≥ 1")
    axis_grid(ax, "y")
    panel(ax, "a", "Read depth and gene detection")

    ax = axes[0, 1]
    for _, group in order.groupby("subject"):
        ax.plot(group.PC1, group.PC2, color=style.OTHER_GREYS[2], lw=.75)
    biopsy_markers(ax, samples, "PC1", "PC2")
    ax.set(xlabel=f"PC1 ({samples.PC1_variance_fraction.iloc[0]:.1%})",
           ylabel=f"PC2 ({samples.PC2_variance_fraction.iloc[0]:.1%})")
    axis_grid(ax, "both")
    panel(ax, "b", "Biopsy PCA")

    ax = axes[1, 0]
    for arm, color, marker in zip(ARMS, style.KI_CAT, VISIT_MARKERS):
        group = pairs.loc[pairs.arm.eq(arm)]
        ax.scatter(group.paired_r, group.rms_log2_change, s=21, marker=marker, color=color,
                   edgecolor=style.PLUM_DARK, linewidth=.45, zorder=3)
    for subject in pairs.paired_r.nsmallest(2).index:
        row = pairs.loc[subject]
        ax.annotate(subject, (row.paired_r, row.rms_log2_change), xytext=(4, -2),
                    textcoords="offset points", fontsize=6.5)
    ax.set(xlabel="Within-subject Pearson r", ylabel="RMS log₂(TPM + 1) change")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis_grid(ax, "both")
    panel(ax, "c", "Within-pair similarity")

    ax = axes[1, 1]
    matrix = cor.loc[order.index, order.index]
    vmin = np.floor(matrix.min().min() * 100) / 100
    mesh = heatmap(ax, matrix, style.SEQ, vmin, 1)
    ticks = np.arange(0, len(order), 2) + .5
    labels = order.subject.iloc[::2]
    ax.set_xticks(ticks, labels, rotation=90)
    ax.set_yticks(ticks, labels)
    cut = order.arm.eq("Control").sum() - .5
    ax.axhline(cut, color="white", lw=.65)
    ax.axvline(cut, color="white", lw=.65)
    colorbar(fig, ax, mesh, label="Pearson r", ticks=np.linspace(vmin, 1, 4), format="%.2f")
    panel(ax, "d", "Biopsy correlations")
    finish(fig, stem)


def draw_interval(ax, row, y, color, marker):
    effect = row.mean_log2FC
    ax.errorbar(effect, y, xerr=[[effect - row.CI95_low], [row.CI95_high - effect]],
                fmt=marker, color=color, markeredgecolor=style.PLUM_DARK, mew=.45,
                markersize=3.9, elinewidth=.9, capsize=1.6, zorder=3)


def pathway_figure(pathways, profiles):
    stem = "12_gse186045_pathway_changes"
    fig, axes = canvas(stem, 2, 2, gridspec_kw={"height_ratios": [3.6, 1.15],
                                              "width_ratios": [1.22, 1]})
    original = axes[1, 0].get_subplotspec().get_gridspec()
    for ax in axes[1]:
        ax.remove()
    ax_ox = fig.add_subplot(original[1, :])
    names = list(DISPLAY)
    focus = pathways.loc[pathways.scope.eq("standard")].set_index(["model", "pathway"])
    labels = ["Control (6 pairs)", "Exercise (7 pairs)"]
    legend(fig, labels, markers=VISIT_MARKERS)
    for ax in axes[0]:
        ax.axvline(0, color=style.MUTED, lw=.6)
        ax.set_ylim(len(names)-.5, -.5)
        ax.set_yticks(range(len(names)))
        ax.tick_params(axis="y", length=0)
        axis_grid(ax, "y")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    ax = axes[0, 0]
    panel(ax, "a", "Within-arm change", title_x=.13)
    for model, offset, color, marker in zip(MODELS[:2], [-.17, .17], style.KI_CAT, VISIT_MARKERS):
        for i, name in enumerate(names):
            draw_interval(ax, focus.loc[model, name], i + offset, color, marker)
    ax.set_yticks(range(len(names)), list(DISPLAY.values()))
    ax.set_xlabel("Mean change in log₂(TPM + 1)")

    ax = axes[0, 1]
    panel(ax, "b", "Exercise countermeasure interaction")
    ax.tick_params(labelleft=False)
    for i, name in enumerate(names):
        row = focus.loc[MODELS[2], name]
        draw_interval(ax, row, i, signed_color(row.mean_log2FC), "s")
    ax.set_xlabel("Exercise − Control change in log₂(TPM + 1)")

    ox = names[0]
    scores = profiles.loc[profiles.scope.eq("standard") & profiles.pathway.eq(ox)]
    pxd = pd.read_csv(TABLES / "pxd_subject_pathway_scores.tsv", sep="\t")
    ax_ox.axvline(0, color=style.MUTED, lw=.6)
    parts = [scores.loc[scores.arm.eq(arm), "log2_change"] for arm in ARMS] + [pxd[ox]]
    # Small deterministic offsets keep individual values visible. Black ticks
    # mark group means and can be compared on the shared display scale.
    for i, (values, color, marker) in enumerate(zip(parts, style.KI_CAT, (*VISIT_MARKERS, "s"))):
        values = np.sort(values)
        ax_ox.scatter(values, i + np.resize([-.12, .12, 0], len(values)), s=16,
                      color=color, edgecolor=style.PLUM_DARK, linewidth=.45, marker=marker, zorder=3)
        ax_ox.plot([values.mean()] * 2, [i-.26, i+.26], color=style.INK, lw=1.05, zorder=4)
    ax_ox.set_yticks(range(3), ["Bedrest only", "Bedrest + exercise", "ADT proteome"])
    ax_ox.set(ylim=(2.5, -.5), xlabel="Participant OXPHOS change (log₂ scale)")
    ax_ox.tick_params(axis="y", length=0)
    axis_grid(ax_ox, "y")
    panel(ax_ox, "c", "OXPHOS changes by participant", title_x=.055)
    finish(fig, stem)


def cross_figure(tests):
    stem = "13_gse186045_cross_study"
    fig, axes = canvas(stem, 1, 2)
    refs = ("PXD061070", "GSE267512", "GSE5106")
    comparisons = tests.loc[tests.target.eq("GSE186045")].set_index(
        ["test", "target_contrast", "reference"])
    for ax, metric, title, letter in zip(axes, ["Spearman log2FC", "Sign concordance fraction"],
                                        ["Spearman effect correlation", "Gene signs agreeing"], "ab"):
        rows = [[comparisons.loc[metric, model, ref] for ref in refs] for model in MODELS]
        values = np.array([[row.statistic for row in line] for line in rows])
        rho = letter == "a"
        center = 0 if rho else .5
        span = max(.15 if rho else .10, np.ceil(abs(values-center).max() * 20) / 20)
        mesh = heatmap(ax, values, style.DIV, center-span, center+span, square=False)
        ax.set_xticks(range(len(refs)), ["ADT", "Training", "Testosterone"])
        ax.set_yticks(range(len(MODELS)), ["Control", "Exercise", "Interaction"] if rho else [""] * 3)
        colorbar(fig, ax, mesh, ticks=[center-span, center, center+span],
                 format=FormatStrFormatter("%.2f") if rho else PercentFormatter(xmax=1, decimals=0))
        for i, line in enumerate(rows):
            for j, row in enumerate(line):
                txt = f"{row.statistic:+.2f}" if rho else f"{row.statistic:.1%}"
                face = style.DIV(mesh.norm(row.statistic))[:3]
                luminance = np.dot(face, [.213, .715, .072])
                ax.text(j, i, f"{txt}\nq {row.q:.2f}", ha="center", va="center",
                        color=style.INK if luminance > .48 else "white", fontsize=7)
        panel(ax, letter, title, title_x=.1)
    finish(fig, stem)


def bedrest_figures(samples, pairs, cor, pathways, profiles, cross):
    qc_figure(samples, pairs, cor)
    pathway_figure(pathways, profiles)
    cross_figure(cross)
