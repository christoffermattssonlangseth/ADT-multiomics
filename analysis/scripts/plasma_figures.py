"""KI figures for the selected PXD024448 plasma-proteomics panel."""
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator
import numpy as np

from figures import axis_grid, colorbar, finish, heatmap, panel, signed_color
import kistyle as style

SIZES = {
    "17_pxd024448_paired_trajectories": (17.4, 12.0),
    "18_pxd024448_paired_effects": (17.4, 16.4),
    "19_pxd024448_muscle_overlap": (17.4, 7.5),
}
MISSING = "#a9a9ad"


def canvas(stem, n, **kwargs):
    style.use()
    width, height = SIZES[stem]
    return plt.subplots(1, n, figsize=(width/2.54, height/2.54),
                        layout="constrained", **kwargs)


def trajectories(triplets, proteins, subjects, primary):
    stem = "17_pxd024448_paired_trajectories"
    fig, axes = canvas(stem, 2, sharey=True)
    order = primary.loc[primary.contrast.eq("B-A")].sort_values("log2FC").analyte
    indices = proteins.get_indexer(order)
    cmap = style.DIV.copy()
    cmap.set_bad(MISSING)
    for i, (ax, change, title) in enumerate(zip(
        axes, [triplets[:, 1] - triplets[:, 0], triplets[:, 2] - triplets[:, 1]],
        ("Suppression  B − A", "Testosterone  C − B"),
    )):
        mesh = heatmap(ax, (change[:, indices]).T, cmap, -2, 2, square=False)
        ax.set_xticks(np.arange(len(subjects)), [s[1:] for s in subjects], rotation=90)
        ax.set_yticks(np.arange(len(order)), order)
        ax.set_xlabel("Participant ID")
        panel(ax, "ab"[i], title, title_x=.11)
    colorbar(fig, axes, mesh, label="Within-man change (log₂)", ticks=[-2, -1, 0, 1, 2],
             extend="both")
    fig.legend(handles=[Patch(facecolor=MISSING, label="Missing complete protein triplet")],
               loc="outside upper center")
    finish(fig, stem)


def interval(ax, row, pos, *, effect="log2FC", low="CI95_low", high="CI95_high", marker="o"):
    estimate, lower, upper = [row[name] for name in (effect, low, high)]
    color = signed_color(estimate)
    ax.errorbar(estimate, pos, xerr=[[estimate-lower], [upper-estimate]], fmt=marker, color=color,
                markeredgecolor=style.PLUM_DARK, mew=.42, markersize=4.2, capsize=1.5,
                elinewidth=.8, zorder=4)


def forest(stem, primary):
    fig, axes = canvas(stem, 2, sharey=True)
    indexed = primary.set_index(["contrast", "analyte"])
    ba, cb = "B-A", "C-B"
    order = indexed.loc[ba].log2FC.sort_values().index
    ticks = np.arange(len(order))
    labels = [f"{name} ({int(indexed.loc[(ba, name), 'n'])})"
              if indexed.loc[(ba, name), 'n'] < 30 else name for name in order]
    for i, (ax, contrast, title) in enumerate(zip(
        axes, (ba, cb), ("Suppression  B − A", "Testosterone  C − B")
    )):
        for y, protein in enumerate(order):
            interval(ax, indexed.loc[contrast, protein], y)
        ax.axvline(0, color=style.MUTED, lw=.6)
        ax.set(ylim=(len(order)-.5, -.5), xlim=(-2.1, 2.1),
               xlabel="Paired mean log₂ change and 95% CI")
        ax.set_yticks(ticks, labels)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(FixedLocator([-2, -1, 0, 1, 2]))
        axis_grid(ax, "y")
        panel(ax, "ab"[i], title, title_x=.11)
    finish(fig, stem)


def muscle_figure(overlap):
    stem = "19_pxd024448_muscle_overlap"
    fig, axes = canvas(stem, 2, sharey=True)
    chunk = overlap.loc[overlap.muscle_model.eq("all19_observed") & overlap.muscle_group.notna()]
    chunk = chunk.sort_values("plasma_B_A")
    pairs = ("plasma_B_A", "muscle_log2FC")
    limits = [
        min(chunk.plasma_B_A_CI95_low.min(), chunk.muscle_CI95_low.min()),
        max(chunk.plasma_B_A_CI95_high.max(), chunk.muscle_CI95_high.max()),
    ]
    halfspan = max(abs(np.asarray(limits))) + .05
    labels = [gene+("*" if flag else "") for gene, flag in zip(chunk.gene, chunk.named_plasma_type)]
    for i, (ax, effect, title, low, high) in enumerate(zip(
        axes, pairs, ("Plasma  B − A", "Muscle  six months − baseline"),
        ("plasma_B_A_CI95_low", "muscle_CI95_low"), ("plasma_B_A_CI95_high", "muscle_CI95_high"),
    )):
        for pos, (_, row) in enumerate(chunk.iterrows()):
            interval(ax, row, pos, effect=effect, low=low, high=high,
                     marker="D" if row.named_plasma_type else "o")
        ax.axvline(0, color=style.MUTED, lw=.6)
        ax.set(ylim=(len(chunk)-.5, -.5), xlabel="Mean log₂ change and 95% CI",
               xlim=(-halfspan, halfspan))
        ax.set_yticks(range(len(labels)), labels)
        ax.tick_params(axis="y", length=0)
        axis_grid(ax, "y")
        panel(ax, "ab"[i], title, title_x=.11)
    fig.legend(handles=[Line2D([], [], linestyle="none", label="* Named circulating-protein candidates")],
               loc="outside upper center")
    finish(fig, stem)


def plasma_figures(triplets, proteins, subjects, fit, overlap):
    primary = fit.loc[fit["mode"].eq("complete_triplets")]
    trajectories(triplets, proteins, subjects, primary)
    forest("18_pxd024448_paired_effects", primary)
    if overlap.loc[overlap.muscle_model.eq("all19_observed"), "muscle_group"].notna().sum() >= 5:
        muscle_figure(overlap)
