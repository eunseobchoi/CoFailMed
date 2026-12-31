"""Draw Figure 6 from effective_size.csv and pool_selection.csv.

Usage: python3 reproducibility/plot_pools.py RESULTS results/pools.pdf
"""

import csv
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

PRIMARY = {
    "kvasir": "Kvasir",
    "acdc_lv": "ACDC LV",
    "brats_wt": "BraTS FG",
    "riga_cup": "RIGA Cup",
    "riga_disc": "RIGA Disc",
}
TASKS = {**PRIMARY, "isic2018": "ISIC-2018†", "msd_hippocampus": "MSD Hippocampus†"}
# Label offsets in points, relative to the data markers.
OFFSETS = [(12, 10), (-10, -12), (10, 14), (12, 7), (12, 6)]
INK, QUIET, GRID, BLUE = "#222222", "#686868", "#dedede", "#1f5a8c"


def read(path):
    with path.open(newline="") as f:
        return {r["task"]: r for r in csv.DictReader(f) if r.get("recipe", "frozen") == "frozen"}


def axes(fig, left, width, xlabel):
    # Physical dimensions in PDF points keep the two panels aligned.
    ax = fig.add_axes([left / 792, 48 / 280, width / 792, 174 / 280])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, labelsize=12, colors=QUIET)
    ax.set_xlabel(xlabel, labelpad=6, color=QUIET, fontsize=12.5)
    return ax


def supported_pools(fig, rows):
    ax = axes(fig, 26, 314, "mean failure correlation")
    ax.set(xlim=(0, 1), ylim=(1, 4), yticks=[1, 2, 3, 4])
    ax.set_xticks([0, .2, .4, .6, .8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.axhline(1, color="#a4acb3", lw=1.3, clip_on=False)
    grid = [i / 400 for i in range(401)]
    ax.plot(grid, [4 / (1 + 3 * x) for x in grid], lw=1.5, color="#a4acb3")
    for (task, name), offset in zip(PRIMARY.items(), OFFSETS):
        row = rows[task]
        x, y, lo, hi = (float(row[k]) for k in ("rho_fail", "M_eff", "M_eff_ci95_low", "M_eff_ci95_high"))
        assert lo <= y <= hi
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], color=BLUE, fmt="o", lw=1.5, ms=9, zorder=3)
        pieces = [TextArea(name), TextArea(f"{y:.2f}", textprops={"weight": "bold"})]
        label = HPacker(children=pieces, align="baseline", sep=6, pad=0)
        ax.add_artist(AnnotationBbox(
            label, (x, y), xybox=offset, boxcoords="offset points",
            box_alignment=(int(offset[0] < 0), .5), frameon=False,
        ))


def selected_pools(fig, rows):
    ax = axes(fig, 538, 114, r"splits with $M_{\mathrm{eff}} < 2$ (%)")
    ax.set(xlim=(0, 100), ylim=(6.5, -1.06), xticks=[0, 50, 100], yticks=[])
    for x in (0, 50, 100):
        ax.axvline(x, ymax=196/212, color=GRID, lw=.8)
    n = int(rows["kvasir"]["n_splits"])
    fig.text(1, 240/280, f"splits, out of {n}", ha="right", color=QUIET)
    fig.text(712/792, 221/280, r"$M_{\mathrm{eff}} < 2$", color=QUIET, ha="right")
    fig.text(1, 221/280, "unsupported", color=QUIET, ha="right")
    for i, (task, name) in enumerate(TASKS.items()):
        row = rows[task]
        k, u = (int(row[f]) for f in ("low_M_eff", "unsupported"))
        assert int(row["n_splits"]) == n and k + u <= n
        p, lo, hi = (100 * float(row[f]) for f in ("low_fraction_all", "ci95_low", "ci95_high"))
        assert lo <= p <= hi and abs(p - 100 * k / n) < 1e-9
        ax.errorbar(p, i, xerr=[[p - lo], [hi - p]], color=INK, fmt="o", lw=1.6, ms=9, clip_on=False)
        for x, value, align in [(392, name, "left"), (712, k, "right"), (792, u, "right")]:
            ax.text((x - 538) / 114, i, str(value), transform=ax.get_yaxis_transform(), ha=align, va="center")


def draw(data, output):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Carlito", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 12.5, "text.color": INK, "pdf.fonttype": 42,
    })
    if "DejaVu Sans" in font_manager.FontProperties().get_name():
        plt.rcParams["font.size"] = 11.25
    fig = plt.figure(figsize=(792 / 72, 280 / 72))
    fig.text(0, 261/280, "(a)  All supported four-model pools", weight="bold", fontsize=15.5)
    fig.text(0, 241/280, r"effective size $M_{\mathrm{eff}}$", color=QUIET)
    fig.text(392/792, 261/280, "(b)  Pools chosen on calibration cases", weight="bold", fontsize=15.5)
    supported_pools(fig, read(data / "effective_size.csv"))
    selected_pools(fig, read(data / "pool_selection.csv"))
    fig.savefig(output, metadata={"CreationDate": None, "Title": "Failure dependence in four-model pools"})
    plt.close(fig)


if __name__ == "__main__":
    draw(*map(Path, sys.argv[1:]))
