"""Karolinska Institutet house style with locally vendored DM Sans."""
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

FONT_DIR = Path(__file__).resolve().parents[1] / "resources" / "fonts" / "DMSans"

PLUM, PLUM_DARK, PLUM_PALE = "#870052", "#4f0433", "#f2dbe8"
CORAL, CORAL_INK = "#ff876f", "#c4452f"
INK, MUTED, GRID = "#1a1a1a", "#5a5a5a", "#e6dce3"
COHORT = {"RR": PLUM, "chronic": CORAL_INK}
OTHER_GREYS = ["#7a7a7a", "#a8a8a8", "#cfcfcf", "#e4e4e4"]
KI = {
    "dark_plum": "#4f0433", "plum": "#870052", "light_plum": "#eddbe4",
    "dark_orange": "#b84145", "orange": "#ff876f", "light_orange": "#ffddd6",
    "dark_blue": "#002c34", "blue": "#4db5bc", "light_blue": "#ccebed",
    "grey": "#666666", "light_grey": "#dddee0", "pale_grey": "#f1f1f1",
    "dark_green": "#094334", "green": "#54b986", "light_green": "#c7ecdc",
    "dark_yellow": "#f59a00", "yellow": "#ffc66d", "light_yellow": "#ffe7c2",
}
KI_CAT = [PLUM, CORAL, PLUM_DARK, CORAL_INK, KI["blue"], KI["dark_blue"]]
KI_CHART_ORDER = [KI[k] for k in (
    "dark_plum", "orange", "plum", "light_orange", "blue", "light_blue", "grey",
    "light_grey", "green", "light_green", "yellow", "light_yellow",
)]
SEQ = LinearSegmentedColormap.from_list("ki_seq", [PLUM_PALE, "#d0679f", PLUM, "#3a0224"])
DIV = LinearSegmentedColormap.from_list("ki_div", [CORAL_INK, "#f3c2b6", "#eeeeee", "#e2a6c8", PLUM])


def use(base_size=7):
    fonts = sorted(FONT_DIR.glob("*.ttf"))
    if not fonts:
        raise FileNotFoundError(f"DM Sans font files missing from {FONT_DIR}")
    for path in fonts:
        font_manager.fontManager.addfont(str(path))
    matplotlib.rcParams.update({
        "font.family": ["DM Sans", "DejaVu Sans"],
        "font.size": base_size,
        "axes.titlesize": 8,
        "axes.labelsize": base_size,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.linewidth": .65,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.width": .65,
        "ytick.major.width": .65,
        "text.color": INK,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "legend.handlelength": 1.15,
        "legend.columnspacing": 1.05,
        "axes.prop_cycle": matplotlib.cycler(color=[PLUM, CORAL_INK, PLUM_DARK, CORAL, MUTED]),
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.facecolor": "white",
        "savefig.bbox": None,
    })
