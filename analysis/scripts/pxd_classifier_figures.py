"""KI figures for the subject-held-out PXD061070 visit classifiers."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter, NullLocator, PercentFormatter
import numpy as np

from figures import axis_grid, finish, legend, panel
import kistyle as style

NAMES = {
    "oxphos": "OXPHOS logistic",
    "oxphos_rule": "OXPHOS pair rule",
    "elastic_net": "Full elastic net",
    "paired_elastic_net": "Paired elastic net",
    "sparse": "Sparse logistic",
    "elastic_net_run": "Full + run number",
}
COHORTS = ("all19", "drop79_58")
COHORT_LABELS = ("19 pairs", "17 pairs, excluding 79/58")
MARKERS = ("o", "D")


def canvas(width, height):
    style.use()
    return plt.figure(figsize=(width/2.54, height/2.54), layout="constrained")


def performance_figure(metrics, permutations, inferred):
    stem = "14_pxd_classifier_performance"
    fig = canvas(17.4, 10.6)
    spacing = fig.add_gridspec(2, 6, height_ratios=(1.15, 1))
    axes = [fig.add_subplot(spacing[0, i:i+2]) for i in range(0, 6, 2)]
    below = [fig.add_subplot(spacing[1, i:i+3]) for i in (0, 3)]
    legend(fig, COHORT_LABELS, markers=MARKERS)
    look = metrics.set_index(["metric", "cohort", "model"])
    keys = ("AUC", "balanced_accuracy", "pair_accuracy")
    for j, (ax, key, title) in enumerate(zip(axes, keys, ("ROC-AUC", "Balanced accuracy", "Pair accuracy"))):
        panel(ax, "abc"[j], title, title_x=.13)
        ax.axvline(.5, color=style.MUTED, lw=.6)
        for group, color, marker, offset in zip(COHORTS, style.KI_CAT, MARKERS, (-.17, .17)):
            for y, model in enumerate(NAMES):
                row = look.loc[key, group, model]
                ax.errorbar(row.estimate, y+offset,
                            xerr=[[row.estimate-row.CI95_low], [row.CI95_high-row.estimate]],
                            fmt=marker, markersize=3.8, markeredgecolor=style.PLUM_DARK, mew=.45,
                            color=color, capsize=1.6, elinewidth=.8, zorder=3)
        ax.set(ylim=(len(NAMES)-.5, -.5), xlim=(.20, 1.025))
        ax.set_yticks(range(len(NAMES)), list(NAMES.values()) if j == 0 else [""] * len(NAMES))
        ax.set_xticks([.25, .50, .75, 1])
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", length=0)
        axis_grid(ax, "y")

    primary = permutations.loc[permutations.model.eq("elastic_net")]
    report = inferred.loc[inferred.model.eq("elastic_net")].set_index(["cohort", "metric"])
    for ax, metric, tag, title in zip(below, ("AUC", "pair_accuracy"), "de",
                                      ("Full elastic-net ROC-AUC", "Full elastic-net pair accuracy")):
        for key, color, ls in zip(COHORTS, (style.PLUM, style.CORAL_INK), ("-", "--")):
            group = primary.loc[primary.cohort.eq(key)]
            values = np.sort(group.loc[group.permutation.ne(0), metric].to_numpy())
            ax.step(np.r_[0, values, 1], np.r_[0, np.arange(1, len(values)+1)/len(values), 1],
                    where="post", color=color, linestyle=ls, lw=1.05)
            row = report.loc[key, metric]
            marker = MARKERS[COHORTS.index(key)]
            ax.axvline(row.observed, color=color, linestyle=ls, lw=.8)
            ax.scatter(row.observed, 1, s=19, marker=marker, facecolor=color,
                       edgecolor=style.PLUM_DARK, lw=.45, zorder=5, clip_on=False)
        panel(ax, tag, title, title_x=.10)
        ax.set(xlabel="Permuted metric (markers show observed)", ylabel="Cumulative fraction",
               xlim=(-.015, 1.015), ylim=(0, 1.05))
        ax.set_yticks([0, .5, 1])
        axis_grid(ax, "y")
    finish(fig, stem)


def qc_figure(audits, predictions):
    stem = "15_pxd_classifier_acquisition"
    fig = canvas(17.4, 10.1)
    gs = fig.add_gridspec(2, 3)
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    data = audits.loc[audits.cohort.eq("all19")].copy().set_index("run")
    scores = predictions.loc[predictions.model.eq("elastic_net") & predictions.cohort.eq("all19")]
    data["score"] = scores.set_index("run").score
    legend(fig, ("Baseline", "Month 6"), markers=MARKERS)
    specifications = [
        ("run_number", "missing_fraction", "Missingness across runs", "Run number", "Proteins missing"),
        ("run_number", "PC1", "Run number and PC1", "Run number", "PC1 score"),
        ("run_number", "PC2", "Run number and PC2", "Run number", "PC2 score"),
        ("run_number", "score", "Run number and classifier", "Run number", "Held-out logit"),
        ("missing_fraction", "score", "Missingness and classifier", "Proteins missing", "Held-out logit"),
    ]
    for ax, tag, (x, y, title, xlabel, ylabel) in zip(axes, "abcde", specifications):
        for month, color, marker in zip((0, 6), style.KI_CAT, MARKERS):
            group = data.loc[data.month.eq(month)]
            ax.scatter(group[x], group[y], marker=marker, color=color,
                       edgecolor=style.PLUM_DARK, lw=.45, s=17, zorder=3)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        axis_grid(ax, "both")
        panel(ax, tag, title, title_x=.13)
        if x == "missing_fraction":
            ax.set_xscale("log")
            ax.set_xticks([.02, .10, .40], ["2%", "10%", "40%"])
            ax.xaxis.set_minor_locator(NullLocator())
        if y == "missing_fraction":
            ax.set_yscale("log")
            ax.set_yticks([.02, .10, .40])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_minor_locator(NullLocator())
        if tag in "ae":
            row = data.loc[data.run_number.eq(1)].iloc[0]
            text_offset = (5, -4) if tag == "a" else (-5, 5)
            ax.annotate("79", (row[x], row[y]), xytext=text_offset, textcoords="offset points",
                        fontsize=6.5, ha="left" if tag == "a" else "right")
        if y == "score":
            ax.axhline(0, color=style.MUTED, lw=.55)
    ax = axes[-1]
    run = data.pivot(index="subject", columns="month", values="run_number")
    score = data.pivot(index="subject", columns="month", values="score")
    x, y = run[6]-run[0], score[6]-score[0]
    ax.scatter(x, y, color=style.PLUM, edgecolor=style.PLUM_DARK, lw=.45, s=17, zorder=3)
    ax.axhline(0, color=style.MUTED, lw=.55)
    ax.axvline(0, color=style.MUTED, lw=.55)
    for subject in (58, 79):
        ax.annotate(str(subject), (x[subject], y[subject]), xytext=(4, 4), textcoords="offset points",
                    fontsize=6.5)
    ax.set(xlabel="Month 6 − baseline run", ylabel="Month 6 − baseline logit")
    axis_grid(ax, "both")
    panel(ax, "f", "Within-pair run and logit gaps", title_x=.11)
    finish(fig, stem)


def stability_figure(stable):
    stem = "16_pxd_classifier_stability"
    fig = canvas(17.4, 10.4)
    gs = fig.add_gridspec(1, 2, width_ratios=(1, 1))
    for j, (key, title) in enumerate(zip(COHORTS, COHORT_LABELS)):
        ax = fig.add_subplot(gs[j])
        top = stable.loc[stable.cohort.eq(key) & stable.model.eq("elastic_net")
                         & stable.stability_rank.le(15)].copy()
        top["label"] = top.gene.where(top.gene.ne(""), top.protein_group)
        # Disambiguate repeated gene symbols by retaining the group ID.
        top.loc[top.label.duplicated(keep=False), "label"] = top.protein_group
        labels = [label + ("*" if ox else "†" if mito else "")
                  for label, ox, mito in zip(top.label, top.hallmark_oxphos, top.mitocarta_complexes)]
        y = np.arange(len(top))
        weight = top.mean_coef_all_folds * 1000
        colors = np.where(weight < 0, style.CORAL_INK, style.PLUM)
        ax.barh(y, weight, color=colors, height=.67)
        for i, (_, row) in enumerate(top.iterrows()):
            ax.annotate(f"{row.selected_folds}/{row.n_folds}", (weight.iloc[i], y[i]),
                        xytext=(3 if weight.iloc[i] > 0 else -3, 0), textcoords="offset points",
                        ha="left" if weight.iloc[i] > 0 else "right", va="center", fontsize=6.5)
        ax.axvline(0, color=style.MUTED, lw=.55)
        ax.set(yticks=y, yticklabels=labels, xlim=(-7.4, 7.4), ylim=(len(y)-.5, -.5),
               xlabel="Mean standardized coefficient (×10⁻³)")
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.tick_params(axis="y", length=0)
        axis_grid(ax, "x")
        panel(ax, "ab"[j], title, title_x=.12)
    handles = [
        Line2D([], [], lw=3, color=style.CORAL_INK, label="Lower at month 6"),
        Line2D([], [], lw=3, color=style.PLUM, label="Higher at month 6"),
        Line2D([], [], linestyle="none", label="* Hallmark OXPHOS   † MitoCarta complexes"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncols=3)
    finish(fig, stem)


def classifier_figures(metrics, audits, predictions, stability, permutations, inferred):
    performance_figure(metrics, permutations, inferred)
    qc_figure(audits, predictions)
    stability_figure(stability)
