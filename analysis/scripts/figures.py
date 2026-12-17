"""ADT figures drawn at their final print dimensions."""
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullFormatter, PercentFormatter, ScalarFormatter
import numpy as np

from io_data import FIGURES
import kistyle as style

SIZES_CM = {
    "01_pxd_qc": (17.4, 12.5),
    "02_geo_qc": (8.5, 15.6),
    "03_differential": (17.4, 6.2),
    "04_pathway_scores": (17.4, 9.0),
    "05_subject_heterogeneity": (17.4, 8.9),
    "06_cross_dataset": (17.4, 8.2),
    "07_gse5106_qc": (8.5, 17.0),
    "08_gse267512_qc": (8.5, 10.8),
    "09_four_study_pathways": (17.4, 9.3),
    "10_four_study_concordance": (8.5, 14.0),
}

STUDIES = {
    "PXD061070": ("ADT", "19 pairs"),
    "GSE43437": ("Goserelin", "5 vs 4 after training"),
    "GSE5106": ("Testosterone", "10 vs 9 at day 14"),
    "GSE267512": ("Training", "24 pairs"),
}
MARKERS = ("o", "D", "s", "^")


def canvas(stem, *args, **kwargs):
    style.use()
    width, height = SIZES_CM[stem]
    return plt.subplots(*args, figsize=(width / 2.54, height / 2.54),
                        layout="constrained", **kwargs)


def finish(fig, stem):
    # The PDF MediaBox and PNG canvas must retain the specified size.
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    plt.close(fig)


def panel(ax, letter, title, *, title_x=.10):
    ax.set_title(title, loc="left", x=title_x, pad=5)
    letter_offset = 5 + 9.5 * title.count("\n")
    ax.annotate(letter, (0, 1), xycoords="axes fraction", xytext=(0, letter_offset),
                textcoords="offset points", ha="left", va="baseline",
                fontweight="bold", fontsize=8, annotation_clip=False)


def signed_color(value):
    return style.CORAL_INK if value < 0 else style.PLUM if value > 0 else style.MUTED


def axis_grid(ax, axis):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=style.GRID, lw=.5)


def legend(fig, labels, *, colors=None, markers=MARKERS):
    colors = style.KI_CAT if colors is None else colors
    handles = [
        Line2D([], [], marker=marker, linestyle="none", markersize=4, markerfacecolor=color,
               markeredgecolor=style.PLUM_DARK, markeredgewidth=.55, label=label)
        for label, color, marker in zip(labels, colors, markers)
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=len(handles))


def group_scatter(ax, frame, group, order, x="PC1", y="PC2", size=16):
    for category, color, marker in zip(order, style.KI_CAT, MARKERS):
        kept = frame.loc[frame[group].eq(category)]
        ax.scatter(kept[x], kept[y], s=size, marker=marker, facecolors=color,
                   edgecolors=style.PLUM_DARK, linewidths=.45, zorder=3)


def boxplots(ax, matrix, colors, labels, rotation=0):
    bp = ax.boxplot([matrix[name].dropna() for name in matrix], patch_artist=True,
                    showfliers=False, widths=.68, tick_labels=labels,
                    medianprops={"color": style.INK, "linewidth": .65},
                    boxprops={"edgecolor": style.PLUM_DARK, "linewidth": .55},
                    whiskerprops={"color": style.MUTED, "linewidth": .55},
                    capprops={"color": style.MUTED, "linewidth": .55})
    for box, color in zip(bp["boxes"], colors):
        box.set_facecolor(color)
    ax.tick_params(axis="x", labelrotation=rotation, pad=2, length=0)
    axis_grid(ax, "y")


def heatmap(ax, values, cmap, vmin, vmax, *, square=True):
    rows, cols = values.shape
    mesh = ax.pcolormesh(np.arange(cols + 1)-.5, np.arange(rows + 1)-.5,
                         values, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat",
                         linewidth=0, antialiased=False)
    ax.set_ylim(rows-.5, -.5)
    ax.set_xlim(-.5, cols-.5)
    if square:
        ax.set_aspect("equal")
    ax.tick_params(length=0, pad=2)
    return mesh


def colorbar(fig, ax, mesh, *, label=None, ticks=None, extend="neither", format=None):
    bar = fig.colorbar(mesh, ax=ax, shrink=.84, fraction=.045, pad=.03,
                       label=label, ticks=ticks, extend=extend, format=format)
    bar.outline.set_linewidth(.5)
    if bar.solids is not None:
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
    return bar


def pxd_qc(expression, qc, pairs, cor, fraction):
    stem = "01_pxd_qc"
    fig, axes = canvas(stem, 2, 2)
    legend(fig, ("Baseline", "Month 6"))
    order = qc.sort_values(["subject", "month"])
    colors = [style.KI_CAT[int(visit != 0)] for visit in order.month]
    chosen = pairs.index[pairs.excluded_in_sensitivity]
    labels = [str(x) if visit == 0 else "" for x, visit in zip(order.subject, order.month)]
    ax = axes[0, 0]
    boxplots(ax, expression[order.index], colors, labels, rotation=60)
    panel(ax, "a", "Observed intensity by run")
    ax.set(xlabel="Subject ID (baseline, month 6)", ylabel="log₂ DIA-NN intensity")

    ax = axes[0, 1]
    for subject, group in qc.groupby("subject"):
        xy = group.sort_values("month")[["PC1", "PC2"]].to_numpy()
        chosen_pair = subject in chosen
        ax.plot(*xy.T, color=style.MUTED if chosen_pair else style.GRID, lw=.8 if chosen_pair else .6)
        if chosen_pair:
            point = np.argmax(abs(xy[:, 0]))
            offset = (4, -7) if subject == 79 else (-9, 4)
            ax.annotate(str(subject), xy[point], xytext=offset, textcoords="offset points", fontsize=6.5)
    group_scatter(ax, qc, "month", [0, 6], size=15)
    panel(ax, "b", "PCA on 998 complete protein groups")
    ax.set(xlabel=f"PC1 ({fraction[0]:.1%})", ylabel=f"PC2 ({fraction[1]:.1%})")
    axis_grid(ax, "both")
    ax.margins(x=.08, y=.09)

    ax = axes[1, 0]
    for selected, color, marker in zip([False, True], style.KI_CAT, MARKERS):
        group = pairs[pairs.excluded_in_sensitivity.eq(selected)]
        ax.scatter(100 * group.worst_missing_fraction, group.paired_r, s=22, marker=marker,
                   facecolors=color, edgecolors=style.PLUM_DARK, linewidths=.55, zorder=3)
    panel(ax, "c", "Within-pair run quality")
    ax.set(xlabel="Worst run missingness within pair (%)", ylabel="Within-pair Pearson r", xscale="log")
    ax.xaxis.set_major_locator(FixedLocator([2, 4, 8, 16, 32]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    axis_grid(ax, "y")
    for subject in [*chosen, 51, 70]:
        row = pairs.loc[subject]
        offset = (-12, 8) if subject == 79 else (5, -6 if subject == 58 else 4)
        ax.annotate(str(subject), (100*row.worst_missing_fraction, row.paired_r),
                    xytext=offset, textcoords="offset points", fontsize=6.5)
    ax.legend(handles=[Line2D([], [], marker="D", linestyle="none", markersize=4,
                             markerfacecolor=style.CORAL, markeredgecolor=style.PLUM_DARK,
                             markeredgewidth=.55, label="Sensitivity exclusions")],
              loc="upper right", bbox_to_anchor=(1, -.21))

    ax = axes[1, 1]
    panel(ax, "d", "Run correlation")
    mesh = heatmap(ax, cor.loc[order.index, order.index], style.SEQ, .45, 1)
    ticks = np.arange(0, len(order), 2)
    ax.set_xticks(ticks, order.subject.iloc[ticks], rotation=90)
    ax.set_yticks(ticks, order.subject.iloc[ticks])
    ax.set_xlabel("Subject ID (two runs per subject)")
    colorbar(fig, ax, mesh, label="Pearson r", ticks=[.5, .7, .9, 1])
    finish(fig, stem)


def array_qc(stem, expr, qc, cor, fraction, *, treatment, label_column, intensity, title,
             vmin, vmax, height_ratios, annotate_all=False):
    fig, axes = canvas(stem, 3, 1, gridspec_kw={"height_ratios": height_ratios})
    order = ("Placebo", treatment)
    legend(fig, order)
    colors = [style.KI_CAT[int(group == treatment)] for group in qc.treatment]
    labels = qc[label_column]

    ax = axes[0]
    panel(ax, "a", title)
    boxplots(ax, expr, colors, labels, rotation=90 if len(qc) > 10 else 0)
    ax.set(ylabel=intensity, xlabel="Subject" if annotate_all else "Array")

    ax = axes[1]
    panel(ax, "b", "PCA on 5,000 highest-variance probes")
    group_scatter(ax, qc, "treatment", order, size=20)
    marked = qc if annotate_all else qc[qc.excluded_in_sensitivity | qc.median_sample_r_robust_z.lt(-3)]
    for row in marked.itertuples():
        offset = (-7, 4) if row.PC1 > qc.PC1.max()*.8 else (4, 4)
        ax.annotate(getattr(row, label_column), (row.PC1, row.PC2), xytext=offset,
                    textcoords="offset points", fontsize=6.5)
    ax.set(xlabel=f"PC1 ({fraction[0]:.1%})", ylabel=f"PC2 ({fraction[1]:.1%})")
    ax.margins(x=.13, y=.14)
    axis_grid(ax, "both")

    ax = axes[2]
    panel(ax, "c", "Array correlation")
    mesh = heatmap(ax, cor, style.SEQ, vmin, vmax)
    ax.set_xticks(np.arange(len(qc)), labels, rotation=90 if len(qc) > 10 else 0)
    ax.set_yticks(np.arange(len(qc)), labels)
    ticks = [.80, .85, .90, .94] if len(qc) > 10 else None
    colorbar(fig, ax, mesh, label="Pearson r", ticks=ticks, extend="max" if len(qc) > 10 else "neither",
             format="%.2f" if len(qc) > 10 else "%.3f")
    finish(fig, stem)


def geo_qc(expr, qc, cor, fraction):
    array_qc("02_geo_qc", expr, qc, cor, fraction, treatment="Goserelin", label_column="subject",
             intensity="log₂ RMA", title="Expression distribution", vmin=cor.to_numpy().min()-.002,
             vmax=1, height_ratios=[1, 1.05, 1.35], annotate_all=True)


def testosterone_qc(expr, qc, cor, fraction):
    array_qc("07_gse5106_qc", expr, qc, cor, fraction, treatment="Testosterone", label_column="array_label",
             intensity="log₂ intensity", title="Day 14 GCOS signals", vmin=.79, vmax=.94,
             height_ratios=[1, 1.05, 1.55])


def differential(variants, genes):
    stem = "03_differential"
    fig, axes = canvas(stem, 1, 3, sharey=True)
    titles = ["ADT · 19 pairs", "ADT · omit 79 and 58", "Goserelin · 5 vs 4"]
    frames = [variants["all19_observed"], variants["drop2_observed"], genes]
    for letter, ax, frame, title in zip("abc", axes, frames, titles):
        y = -np.log10(frame.p)
        ax.scatter(frame.log2FC, y, c=[signed_color(value) for value in frame.log2FC],
                   s=3, alpha=.30, linewidths=0)
        ax.axhline(-np.log10(.05), color=style.MUTED, lw=.6, ls="--")
        ax.axvline(0, color=style.GRID, lw=.65)
        top = frame.nsmallest(4, "p")
        names = top.gene if "gene" in frame else top.index
        for i, (x, yy, name) in enumerate(zip(top.log2FC, -np.log10(top.p), names)):
            ax.scatter(x, yy, c=signed_color(x), s=13, edgecolors=style.PLUM_DARK, linewidths=.4, zorder=3)
            offset = (5, 4) if i % 2 == 0 else (-5, -6)
            if letter == "b":
                offset = [(5, 5), (-6, 3), (6, 1), (-6, -8)][i]
            ax.annotate(name, (x, yy), xytext=offset, ha="left" if i % 2 == 0 else "right",
                        textcoords="offset points", fontsize=6.5)
        panel(ax, letter, title)
        ax.set_xlabel("log₂ fold change")
        ax.margins(x=.15, y=.12)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].set_ylabel("−log₁₀ nominal p")
    finish(fig, stem)


def focused_plot(table, scores, clusters):
    order = scores.index
    stem = "04_pathway_scores"
    fig, axes = canvas(stem, 1, 2, sharey=True)
    for letter, ax, models, caption, labels in zip(
            "ab", axes, [("all19_observed", "drop2_same_genes"), ("geo_primary", "geo_probe_average")],
            ["ADT · month 6 vs baseline", "Goserelin vs placebo after training"],
            [("19 pairs", "17 pairs, same proteins"), ("Representative probes", "Probe averages")]):
        for j, (model, col, label, marker) in enumerate(zip(models, style.KI_CAT, labels, MARKERS)):
            df = table[table.model.eq(model)].set_index("pathway").loc[order]
            interval = np.vstack([df.mean_log2FC-df.CI95_low, df.CI95_high-df.mean_log2FC])
            ax.errorbar(df.mean_log2FC, np.arange(len(df)) + (-.14 if j == 0 else .14),
                        xerr=interval, color=col, fmt=marker, ms=3.5, ecolor=col,
                        elinewidth=.9, capsize=1.5, capthick=.65, markeredgewidth=.5,
                        markeredgecolor=style.PLUM_DARK, label=label, zorder=3)
        ax.axvline(0, color=style.MUTED, lw=.7, ls="--")
        panel(ax, letter, caption)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2)
        ax.set_xlabel("Mean log₂ difference and 95% CI")
        ax.set_yticks(np.arange(len(order)), order)
        axis_grid(ax, "y")
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axes[0].invert_yaxis()
    finish(fig, stem)

    stem = "05_subject_heterogeneity"
    fig, ax = canvas(stem)
    selections = clusters.query("model == 'all19' and k == 3").sort_values("dendrogram_order")
    ids = selections.subject.to_list()
    values = scores.loc[:, ids].to_numpy()
    ceiling = np.quantile(abs(values), .97)
    mesh = heatmap(ax, values, style.DIV, -ceiling, ceiling, square=False)
    negative = np.argwhere(values < 0)
    strokes = [[(x-.19, y+.19), (x+.19, y-.19)] for y, x in negative]
    stroke_colors = [
        "white" if luminance(mesh.cmap(mesh.norm(values[y, x]))) < .52 else style.MUTED
        for y, x in negative
    ]
    ax.add_collection(LineCollection(strokes, colors=stroke_colors, linewidths=.55, alpha=.68))
    ax.set_xticks(np.arange(len(ids)), [f"{i}*" if i in (79, 58) else str(i) for i in ids])
    ax.set_yticks(np.arange(len(order)), order)
    for x in np.flatnonzero(np.diff(selections.cluster) != 0):
        ax.axvline(x + .5, color="white", lw=1.45)
    panel(ax, "a", "Individual pathway changes during ADT", title_x=.04)
    ax.set_xlabel("Subject ID in Ward dendrogram order (* sensitivity exclusions)\nDiagonal strokes mark decreases")
    colorbar(fig, ax, mesh, label="Mean within-subject log₂ change", extend="both")
    finish(fig, stem)


def cross_plot(overlap, tests, focus):
    stem = "06_cross_dataset"
    fig, axes = canvas(stem, 1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    view = tests[tests.model.eq("primary")].set_index("test")
    spearman = view.loc["Spearman log2FC"]
    ox = overlap.index.isin(focus["Oxidative phosphorylation"])

    ax = axes[0]
    ax.scatter(overlap.log2FC_protein[~ox], overlap.log2FC_rna[~ox],
               c=style.MUTED, alpha=.30, s=5, linewidths=0)
    ax.scatter(overlap.log2FC_protein[ox], overlap.log2FC_rna[ox],
               c=style.CORAL, s=11, linewidths=.4, edgecolors=style.PLUM_DARK,
               label="Hallmark OXPHOS", zorder=3)
    ax.axhline(0, color=style.GRID, lw=.7)
    ax.axvline(0, color=style.GRID, lw=.7)
    panel(ax, "a", "Protein and RNA fold changes")
    ax.set(xlabel="Protein log₂ fold change (month 6 vs baseline)",
           ylabel="RNA log₂ fold change (goserelin vs placebo)")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16))
    ax.annotate(f"{len(overlap):,} genes · Spearman ρ = {spearman.statistic:.3f}\n"
                f"Exact p = {spearman.p_exact:.3f}", (.04, .96), xycoords="axes fraction",
                ha="left", va="top", fontsize=6.5)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.margins(y=.16)

    ax = axes[1]
    sets = view[view.family.eq("focused_sets")].sort_values("statistic")
    colors = [signed_color(x) for x in sets.statistic]
    ax.barh(np.arange(len(sets)), sets.statistic, color=colors, height=.62)
    ax.set_yticks(np.arange(len(sets)), sets.index)
    ax.axvline(0, color=style.MUTED, lw=.65)
    panel(ax, "b", "RNA ranks on shared genes")
    ax.set_xlabel("Mean rank difference (set vs other genes)")
    ax.xaxis.set_major_locator(MaxNLocator(5))
    finish(fig, stem)


def make_figures(prot, p_qc, pairs, p_cor, p_fraction, rna, r_qc, r_cor, r_fraction,
                 variants, genes, scores, pathway_scores, overlap, cross, clusters, focus):
    pxd_qc(prot, p_qc, pairs, p_cor, p_fraction)
    geo_qc(rna, r_qc, r_cor, r_fraction)
    differential(variants, genes)
    focused_plot(pathway_scores, scores, clusters)
    cross_plot(overlap, cross, focus)


def training_qc(meta, fraction, pairs):
    stem = "08_gse267512_qc"
    kept = meta[meta.included]
    fig, axes = canvas(stem, 2, 1)
    legend(fig, ("Pre-training", "Post-training"))
    ax = axes[0]
    for i, (visit, color, marker) in enumerate(zip(["PRE", "POST"], style.KI_CAT, MARKERS)):
        group = meta[meta.treatment.eq(visit)]
        for j, include in enumerate([True, False]):
            depth = group.loc[group.included.eq(include), "raw_library_total"].sort_values()/1e6
            offset = np.linspace(-.11, .11, len(depth))
            colors = ({"facecolors": color, "edgecolors": style.PLUM_DARK, "linewidths": .45}
                      if include else {"color": style.CORAL_INK if visit == "POST" else style.PLUM,
                                       "linewidths": .85})
            ax.scatter(i + .24*j + offset, depth, s=16, marker=marker if include else "x", **colors)
    panel(ax, "a", "Library totals across 57 biopsies")
    ax.set_xticks([.12, 1.12], ["Before training", "After 12 weeks"])
    ax.set_ylabel("Submitted counts (millions)")
    axis_grid(ax, "y")
    ax.annotate("× Unpaired", (.99, 1), xytext=(0, 5), xycoords="axes fraction",
                textcoords="offset points", ha="right", fontsize=6.5)

    ax = axes[1]
    for row in pairs[pairs.included].itertuples():
        points = kept.loc[[row.PRE, row.POST], ["PC1", "PC2"]].to_numpy()
        ax.plot(*points.T, color=style.GRID, lw=.65, zorder=1)
    group_scatter(ax, kept, "treatment", ["PRE", "POST"], size=17)
    panel(ax, "b", "PCA of paired, TMM-normalized libraries")
    ax.set(xlabel=f"PC1 ({fraction[0]:.1%})", ylabel=f"PC2 ({fraction[1]:.1%})")
    axis_grid(ax, "both")
    finish(fig, stem)


def four_study_pathways(table):
    stem = "09_four_study_pathways"
    names = table.pathway.drop_duplicates().to_list()
    fig, axes = canvas(stem, 1, 4, sharey=True)
    limits = (table.CI95_low.min()-.08, table.CI95_high.max()+.08)
    for i, (ax, (study, (label, subtitle)), color, marker) in enumerate(
            zip(axes, STUDIES.items(), style.KI_CAT, MARKERS)):
        block = table[table.study.eq(study)].set_index("pathway").loc[names]
        ax.axvline(0, color=style.MUTED, ls="--", lw=.65)
        for j, row in enumerate(block.itertuples()):
            signed = signed_color(row.mean_log2FC)
            ax.plot([row.CI95_low, row.CI95_high], [j, j], color=signed, lw=.85)
            ax.scatter(row.mean_log2FC, j, marker=marker,
                       c=signed if row.q_four_studies < .05 else "white",
                       edgecolors=signed, s=15, linewidths=.75, zorder=3)
        panel(ax, "abcd"[i], f"{label}\n{subtitle}", title_x=.14)
        ax.set(xlim=limits, xlabel="Mean log₂ difference")
        ax.set_yticks(np.arange(len(names)), names)
        ax.set_xticks([-1, -.5, 0, .5])
        if i:
            ax.tick_params(left=False, labelleft=False)
        # Study identity is separate from signed effect color.
        ax.plot([0, 1], [1.012, 1.012], transform=ax.transAxes,
                color=style.PLUM_DARK, lw=2.2, clip_on=False, solid_capstyle="butt")
        ax.plot([0, 1], [1.012, 1.012], transform=ax.transAxes,
                color=color, lw=1.55, clip_on=False, solid_capstyle="butt")
        axis_grid(ax, "y")
    axes[0].invert_yaxis()
    fig.supxlabel("Filled markers indicate pooled q < 0.05 across 52 scores. Lines show 95% CIs.",
                  fontsize=6.5, color=style.MUTED)
    finish(fig, stem)


def luminance(rgba):
    return float(np.dot(rgba[:3], [.299, .587, .114]))


def concordance_plot(concordance):
    stem = "10_four_study_concordance"
    fig, axes = canvas(stem, 2, 1)
    studies = list(STUDIES)
    ticks = [STUDIES[g][0] for g in studies]
    for letter, ax, metric, center, limit, title in zip(
            "ab", axes, ["spearman_log2FC", "direction_agrees"], [0, .5], [.35, .18],
            ["Spearman ρ", "Same-direction fraction"]):
        scores = np.full((len(studies), len(studies)), np.nan)
        for row in concordance.itertuples():
            i, j = studies.index(row.reference), studies.index(row.target)
            scores[i, j] = scores[j, i] = getattr(row, metric)
        mesh = heatmap(ax, scores, style.DIV, center-limit, center+limit)
        for i in range(len(studies)):
            for j in range(len(studies)):
                if i != j:
                    value = scores[i, j]
                    number = f"{value:+.2f}" if center == 0 else f"{value:.1%}"
                    lightness = luminance(mesh.cmap(mesh.norm(value)))
                    ax.text(j, i, number, ha="center", va="center", fontsize=7,
                            weight="bold", color="white" if lightness < .48 else style.INK)
        ax.set_xticks(np.arange(len(studies)), ticks, rotation=25, ha="right")
        ax.set_yticks(np.arange(len(studies)), ticks)
        panel(ax, letter, title)
        values = [-.3, -.15, 0, .15, .3] if center == 0 else [.35, .40, .45, .50, .55, .60, .65]
        colorbar(fig, ax, mesh, ticks=values, extend="both",
                 format=None if center == 0 else PercentFormatter(1, decimals=0))
    finish(fig, stem)


def extension_figures(testosterone, training, panel, concordance):
    expression, info, cor, fraction, *_ = testosterone
    testosterone_qc(expression, info, cor, fraction)
    _, meta, _, fraction, pairs, *_ = training
    training_qc(meta, fraction, pairs)
    four_study_pathways(panel)
    concordance_plot(concordance)
