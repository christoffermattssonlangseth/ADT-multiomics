"""Final-size KI figures for the single-fibre bedrest analyses."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from figures import axis_grid, finish, legend, panel
from fibre_bedrest_data import ADT_OX, ALL, FOCUS, OX, RELAXED, STRICT, SUBJECTS, VISITS
import kistyle as style

SIZES = {
    "20_pxd028435_oxphos_trajectories": (17.4, 7.5),
    "21_pxd028435_pathway_contrasts": (17.4, 10.1),
    "22_pxd028435_adt_concordance": (17.4, 7.7),
}
NAMES = {"1": "Type 1", "2A": "Type 2A", "2X": "Type 2X", ALL: "Composition adjusted"}
LABELS = {OX: "Hallmark OXPHOS", ADT_OX: "ADT OXPHOS overlap"}
MARKS = ("o", "D", "s")


def canvas(stem, n, **kwargs):
    style.use()
    width, height = SIZES[stem]
    return plt.subplots(1, n, figsize=(width/2.54, height/2.54),
                        layout="constrained", **kwargs)


def trajectory_figure(scores):
    stem = "20_pxd028435_oxphos_trajectories"
    fig, axes = canvas(stem, 3, sharey=True)
    for i, (ax, fibre, color, marker) in enumerate(zip(axes, ("1", "2A", "2X"), style.KI_CAT, MARKS)):
        selected = scores[scores.fibre_type.eq(fibre)]
        wide = selected.pivot(index="subject", columns="visit", values="score_log2").reindex(
            index=SUBJECTS, columns=VISITS)
        counts = wide.notna().sum(axis=0)
        for _, row in wide.iterrows():
            ax.plot(range(3), row, color=style.MUTED, lw=.65, alpha=.68, zorder=2)
            if row.notna().tolist() == [True, False, True]:
                ax.plot((0, 2), row.iloc[[0, 2]], color=style.MUTED, lw=.65,
                        ls=":", alpha=.68, zorder=2)
            ax.scatter(range(3), row, marker=marker, s=16, alpha=.77,
                       color=color, edgecolor=style.PLUM_DARK, linewidth=.4, zorder=3)
        ax.set_xticks(range(3), [f"{visit}\n{counts[visit]} men" for visit in VISITS])
        if i == 0:
            ax.set_ylabel("Hallmark OXPHOS score (median-centred log₂)")
        ax.text(.5, .99, f"{selected.n_genes.iloc[0]} fixed proteins", transform=ax.transAxes,
                ha="center", va="top", fontsize=6.5, color=style.MUTED)
        ax.margins(x=.11, y=.21)
        axis_grid(ax, "y")
        panel(ax, "abc"[i], NAMES[fibre], title_x=.13)
    finish(fig, stem)


def pathway_figure(paths):
    stem = "21_pxd028435_pathway_contrasts"
    fig, axes = canvas(stem, 2, sharey=True, gridspec_kw={"width_ratios": [1, 1]})
    data = paths.loc[paths.branch.eq(STRICT)]
    names = list(FOCUS)
    models = ("1", "2A", ALL)
    legend(fig, [NAMES[m] for m in models], markers=MARKS)
    # Keep mitochondrial changes legible and show longer intervals with arrows.
    limit = 2.2
    for i, (ax, day) in enumerate(zip(axes, ("BR5", "BR10"))):
        frame = data.loc[data.contrast.eq(day+"-BR0")].set_index(["stratum", "pathway"])
        ax.axvline(0, color=style.MUTED, lw=.6)
        for offset, model, color, mark in zip((-.23, 0, .23), models, style.KI_CAT, MARKS):
            for j, name in enumerate(names):
                row = frame.loc[model, name]
                if not np.isfinite(row.mean_log2FC):
                    continue
                y = j + offset
                x = row.mean_log2FC
                lower, upper = [np.clip(row[c], -limit, limit) for c in ("CI95_low", "CI95_high")]
                if np.isfinite(lower):
                    ax.errorbar(x, y, xerr=[[max(0, x-lower)], [max(0, upper-x)]],
                                fmt=mark, color=color, markeredgecolor=style.PLUM_DARK,
                                markersize=3.6, mew=.42, elinewidth=.78, capsize=1.5, zorder=3)
                    for raw, direction in [(row.CI95_low, "<"), (row.CI95_high, ">")]:
                        if abs(raw) > limit:
                            ax.scatter(np.clip(raw, -limit, limit), y, marker=direction, s=13,
                                       color=color, edgecolors="none", clip_on=False, zorder=5)
                else:
                    ax.scatter(x, y, marker=mark, s=13, color=color, zorder=3)
        counts = [int(frame.loc[model, OX].n_pairs) for model in models]
        ax.set(xlim=(-limit*1.04, limit*1.04), ylim=(len(names)-.5, -.5),
               xlabel="Paired mean log₂ change and 95% CI")
        ax.set_yticks(range(len(names)), [LABELS.get(n, n) for n in names])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        axis_grid(ax, "y")
        panel(ax, "ab"[i], f"{day} − BR0  ({'/'.join(map(str, counts))} pairs)", title_x=.10)
    finish(fig, stem)


def concordance_figure(cross, matched):
    stem = "22_pxd028435_adt_concordance"
    fig, axes = canvas(stem, 3, sharey=True, sharex=True)
    groups = [(STRICT, "1"), (STRICT, ALL), (RELAXED, "2A")]
    titles = ["Type 1", "Composition adjusted", "Type 2A (one-fibre sensitivity)"]
    for i, (ax, (branch, stratum), title) in enumerate(zip(axes, groups, titles)):
        data = matched[matched.branch.eq(branch) & matched.stratum.eq(stratum)]
        result = cross[cross.branch.eq(branch) & cross.stratum.eq(stratum)].set_index("test")
        ax.axhline(0, color=style.MUTED, lw=.50)
        ax.axvline(0, color=style.MUTED, lw=.50)
        for flag, color, size, alpha in [(False, style.OTHER_GREYS[0], 4, .44),
                                         (True, style.PLUM, 8, .82)]:
            dots = data.loc[data.hallmark_oxphos.eq(flag)]
            ax.scatter(dots.adt_log2FC, dots.bedrest_log2FC, color=color,
                       edgecolor="none", s=size, alpha=alpha, zorder=3)
        rho = result.loc["Spearman log2FC", "statistic"]
        agree = result.loc["Sign concordance fraction", "statistic"]
        ax.text(.03, .97, f"ρ = {rho:+.2f}\n{agree:.0%} same sign\nn = {len(data):,} genes",
                transform=ax.transAxes, ha="left", va="top", fontsize=6.5,
                bbox=dict(facecolor="white", alpha=.85, edgecolor="none", pad=2))
        if i == 0:
            ax.set_ylabel("Bedrest BR10 − BR0 (log₂)")
        ax.set_xlabel("ADT six months − baseline (log₂)")
        ax.xaxis.set_major_locator(MaxNLocator(5))
        axis_grid(ax, "both")
        panel(ax, "abc"[i], title, title_x=.12)
    fig.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=4, color=style.PLUM, label="Hallmark OXPHOS"),
        Line2D([], [], linestyle="none", marker="o", markersize=4, color=style.OTHER_GREYS[0], label="Other shared genes"),
    ], loc="outside upper center", ncols=2)
    finish(fig, stem)


def fibre_figures(trajectories, paths, cross, matched):
    trajectory_figure(trajectories)
    pathway_figure(paths)
    concordance_figure(cross, matched)
