"""KI figures for the participant-level PXD032969 results."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from bedrest_plasma_data import PLASMA, RED_CELL
from figures import axis_grid, finish, legend, panel, signed_color
import kistyle as style

CONTRASTS = ("BR10-BR0", "R+2-BR10")
DAYS = ("BR10 − BR0", "R+2 − BR10")
SIZES = {
    "23_pxd032969_plasma_effects": (17.4, 7.6),
    "24_pxd032969_blood_panels": (17.4, 13.7),
    "25_pxd032969_androgen_concordance": (17.4, 12.8),
}


def page(stem):
    style.use()
    width, height = SIZES[stem]
    return plt.figure(figsize=(width/2.54, height/2.54), layout="constrained")


def differential_figure(diff, summary):
    stem = "23_pxd032969_plasma_effects"
    fig = page(stem)
    axs = fig.subplots(1, 2, sharex=True, sharey=True)
    stats = summary.loc[summary.branch.eq("observed")].set_index("contrast")
    for i, (ax, name, title) in enumerate(zip(axs, CONTRASTS, DAYS)):
        data = diff.loc[diff.branch.eq("observed") & diff.contrast.eq(name)].copy()
        data["logq"] = -np.log10(data.q)
        ax.axhline(-np.log10(.05), color=style.MUTED, lw=.58, ls="--")
        ax.axvline(0, color=style.MUTED, lw=.5)
        for significant in (False, True):
            this = data.loc[data.q.lt(.05).eq(significant)]
            if significant:
                colors = [signed_color(x) for x in this.log2FC]
            else:
                colors = style.OTHER_GREYS[0]
            ax.scatter(this.log2FC, this.logq, color=colors, s=12 if significant else 8,
                       edgecolor="none", alpha=.85 if significant else .53, zorder=3)
        # Label interpretable examples with separation on both axes.
        selected = ("PPBP", "FCGBP", "SPP2") if i == 0 else ("TENM4", "C3", "FN1", "VWF")
        top = data.loc[data.gene.isin(selected)].sort_values(
            ["n_pairs_observed", "mean_log2"], ascending=False, kind="stable").drop_duplicates("gene")
        for j, row in enumerate(top.itertuples()):
            to_right = row.log2FC < 0
            ax.annotate(row.gene, (row.log2FC, row.logq),
                        xytext=(4 if to_right else -4, 3+(j%2)*5), textcoords="offset points",
                        ha="left" if to_right else "right", fontsize=6.5, color=style.INK)
        n = stats.loc[name, "n_groups_tested"]
        m = stats.loc[name, "n_groups_FDR05"]
        panel(ax, "ab"[i], f"{title}  ({m}/{n} at q < 0.05)", title_x=.10)
        ax.set_xlabel("Relative log₂ change")
        if i == 0:
            ax.set_ylabel("−log₁₀ pooled protein q")
        ax.margins(x=.12, y=.18)
        axis_grid(ax, "both")
    finish(fig, stem)


def draw_interval(ax, x, bounds, y, marker, color):
    low, high = bounds
    ax.errorbar(x, y, xerr=[[x-low], [high-x]], color=color, fmt=marker,
                markersize=3.9, markeredgecolor=style.PLUM_DARK, mew=.42,
                elinewidth=.78, capsize=1.6, zorder=4)


def marker_figure(panels, markers):
    stem = "24_pxd032969_blood_panels"
    fig = page(stem)
    gs = fig.add_gridspec(2, 3, height_ratios=(1.03, 1.55))
    ax = fig.add_subplot(gs[0, :])
    detail = panels.loc[panels.branch.eq("observed")].set_index(["panel", "contrast"])
    names = detail.index.get_level_values("panel").unique()
    legend(fig, DAYS, markers=("o", "D"))
    ax.axvline(0, color=style.MUTED, lw=.6)
    for i, name in enumerate(names):
        for day, shift, mark, color in zip(CONTRASTS, (-.17, .17), ("o", "D"), style.KI_CAT):
            row = detail.loc[name, day]
            if np.isfinite(row.estimate):
                draw_interval(ax, row.estimate, (row.CI95_low, row.CI95_high), i+shift, mark, color)
        counts = [int(detail.loc[name, c].n_genes) for c in CONTRASTS]
        ax.text(.99, i, f"{counts[0]}/{counts[1]} proteins", transform=ax.get_yaxis_transform(),
                ha="right", va="center", color=style.MUTED, fontsize=6.5)
    lower = min(0, detail.CI95_low.min())
    upper = max(0, detail.CI95_high.max())
    span = upper-lower
    ax.set(xlim=(lower-.07*span, upper+.34*span), ylim=(len(names)-.5, -.5),
           xlabel="Panel mean log₂ change and 95% CI")
    ax.set_yticks(range(len(names)), names)
    ax.tick_params(axis="y", length=0)
    axis_grid(ax, "y")
    panel(ax, "a", "Complete-pair panel scores", title_x=.06)

    subset = markers.loc[markers.named_marker].set_index(["contrast", "gene"])
    named = PLASMA+RED_CELL
    max_ci = subset[["bedrest_CI95_low", "bedrest_CI95_high", "adt_CI95_low",
                     "adt_CI95_high"]].abs().max().max()
    lower = []
    for i, (key, title) in enumerate(zip((*CONTRASTS, CONTRASTS[0]), (*DAYS, "ADT muscle"))):
        ax = fig.add_subplot(gs[1, i], sharey=lower[0] if lower else None)
        lower.append(ax)
        prefix = "bedrest" if i < 2 else "adt"
        local = subset.loc[key].reindex(named)
        for y, row in enumerate(local.itertuples()):
            value = getattr(row, f"{prefix}_log2FC")
            if np.isfinite(value):
                bounds = (getattr(row, f"{prefix}_CI95_low"), getattr(row, f"{prefix}_CI95_high"))
                draw_interval(ax, value, bounds, y, "o", signed_color(value))
            else:
                ax.text(.97, y, "—", transform=ax.get_yaxis_transform(), va="center",
                        ha="right", color=style.MUTED, fontsize=7)
        ax.set(xlim=(-1.08*max_ci, 1.08*max_ci), ylim=(len(named)-.5, -.5),
               xlabel="Mean log₂ change")
        ax.set_yticks(range(len(named)), named)
        ax.tick_params(axis="y", length=0, labelleft=i == 0)
        ax.axvline(0, color=style.MUTED, lw=.6)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        axis_grid(ax, "y")
        panel(ax, "bcd"[i], title, title_x=.13)
    finish(fig, stem)


def hormone_figure(hormone, tests):
    stem = "25_pxd032969_androgen_concordance"
    fig = page(stem)
    axes = fig.subplots(2, 2, sharex=True, sharey=True)
    tests = tests.loc[tests.endpoint.eq("cross-study")].set_index(["contrast", "comparison", "metric"])
    for i, (name, title) in enumerate(zip(CONTRASTS, DAYS)):
        data = hormone.loc[hormone.contrast.eq(name) & hormone.tested_bedrest]
        for j, (reference, label) in enumerate([("B-A", "Suppression"), ("C-B", "Replacement")]):
            ax = axes[i, j]
            x = data[reference]
            y = data.bedrest_log2FC
            ax.axvline(0, lw=.53, color=style.MUTED)
            ax.axhline(0, lw=.53, color=style.MUTED)
            colors = np.where(x*y > 0, style.PLUM, style.CORAL_INK)
            ax.scatter(x, y, c=colors, s=21, edgecolors=style.PLUM_DARK, lw=.35, alpha=.77, zorder=3)
            key = (name, "PXD024448 "+reference)
            r = tests.loc[(*key, "Spearman")]
            concord = tests.loc[(*key, "Sign agreement")]
            ax.text(.025, .975, f"ρ = {r.estimate:+.2f}\n{int(concord.n_same_sign)}/{int(r.n_genes)} same sign",
                    transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                    bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=2))
            if j == 0:
                ax.set_ylabel(f"Bedrest {title} (log₂)")
            if i == 1:
                ax.set_xlabel(f"Giwercman et al. {reference.replace('-', ' − ')} (log₂)")
            panel(ax, "abcd"[2*i+j], f"{title} vs {label.lower()}", title_x=.10)
            ax.margins(x=.14, y=.22)
            axis_grid(ax, "both")
    fig.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=4, color=style.PLUM, label="Same direction"),
        Line2D([], [], linestyle="none", marker="o", markersize=4, color=style.CORAL_INK,
               label="Opposite directions"),
    ], loc="outside upper center", ncols=2)
    finish(fig, stem)


def bedrest_plasma_figures(diff, panels, markers, hormone, tests, summary):
    differential_figure(diff, summary)
    marker_figure(panels, markers)
    hormone_figure(hormone, tests)
