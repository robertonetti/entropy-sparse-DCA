#!/usr/bin/env python3
"""
Alternative Figure 2: entropy trajectory, model characteristics, functional fraction.

Figures
-------
figures/main/fig02_entropy_vs_parameter_density_extended.{pdf,png}

Inputs
------
results/table1_model_comparison.csv   written by coupling_strength.py
../data/experiment/                   through classification.py

Panels
------
A   Entropy along the decimation trajectory, against the fraction of active
    parameters. This is the published Fig. 2, redrawn here on its own axis.
B   The characteristics of the four final models, one small bar chart per quantity:
    parameter density, correlation of connected pairwise frequencies, coupling
    strength and entropy.
C   The fraction of designed variants scored functional, per model and divergence bin,
    with the natural Chorismate Mutase sequences as the benchmark.

The published single-panel Fig. 2 is not touched: this is written under its own name,
so the two can be compared.

The manuscript classification is the package default:

    CM_CLASSIFICATION=natural-gmm-renorm python figure02_extended.py

Runtime
-------
Seconds. Unlike entropy_and_energy_landscape.py, which builds the published Fig. 2
among many others, this script reads no large sample and can be iterated on quickly.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from paths import FIGURES_MAIN, RESULTS_ROOT
import classification
from classification import BINS, MODELS

print(classification.describe())

plt.rcParams.update({
    "text.usetex": True,
    "font.weight": "normal",
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
})

palette = sns.color_palette("deep", 4)
COLORS = {"meDCA": palette[0], "edDCA": palette[1],
          "bmDCA": palette[2], "eaDCA": palette[3]}
NATURAL_GREY = "#6E6E6E"

LABEL_SIZE = 32
TICK_SIZE = 24
LEGEND_SIZE = 24
B_LABEL_SIZE = 24
B_TICK_SIZE = 18

# ---------------------------------------------------------------------------
# Panel A: the decimation trajectory
# ---------------------------------------------------------------------------
# Copied from entropy_and_energy_landscape.py, where the published Fig. 2 is built;
# the two must stay in step if the trajectory is ever recomputed.
COMPLEXITIES = np.array([1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15,
                         0.125, 0.1, 0.075, 0.05, 0.03, 0.02])
TRAJECTORY_ENTROPIES = np.array([139.41, 137.49, 138.62, 138.19, 139.17, 140.61,
                                 141.19, 142.15, 142.24, 146.43, 148.80, 150.13,
                                 148.89, 145.96, 142.48, 137.71, 128.82])
X_TICKS = np.arange(0, 101, 20)


def plot_entropy_vs_density(ax):
    x_percent = COMPLEXITIES * 100
    peak = x_percent[TRAJECTORY_ENTROPIES.argmax()]
    ax.axvline(peak, color="0.65", linestyle=":", linewidth=1.5,
               zorder=1)
    ax.plot(x_percent, TRAJECTORY_ENTROPIES, marker="o", linewidth=1.8,
            markersize=8, markeredgewidth=0.8, color="0.3", zorder=3)
    ax.plot(peak, TRAJECTORY_ENTROPIES.max(), marker="o", markersize=12,
            markeredgewidth=2, color=COLORS["meDCA"], zorder=4)

    ax.annotate("", xy=(0.50, 0.80), xytext=(0.95, 0.80), xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": "0.35", "lw": 1.8,
                            "mutation_scale": 19, "shrinkA": 0, "shrinkB": 0})
    ax.text(0.725, 0.82, "Decimation", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=TICK_SIZE, color="0.35")

    ax.set_xlabel("Parameter density (\\%)", fontsize=LABEL_SIZE, labelpad=8)
    ax.set_ylabel("Entropy", fontsize=LABEL_SIZE, labelpad=8)
    ax.set_xticks(X_TICKS)
    ax.set_xlim(-4, 105)
    ax.tick_params(axis="x", labelsize=TICK_SIZE)
    ax.tick_params(axis="y", labelsize=TICK_SIZE, which="major")

    ax.text(peak + 1.8, TRAJECTORY_ENTROPIES.max() + 0.9, "meDCA",
            fontsize=TICK_SIZE, color=COLORS["meDCA"], va="bottom", ha="left")
    ax.annotate("Fully Connected\nModel", xy=(x_percent[0], TRAJECTORY_ENTROPIES[0]),
                xytext=(0, 10), textcoords="offset points", fontsize=TICK_SIZE,
                va="bottom", ha="right", multialignment="right", linespacing=1)

    ax.grid(True, axis="y", which="major", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(TRAJECTORY_ENTROPIES.min() - 2, TRAJECTORY_ENTROPIES.max() + 3)


# ---------------------------------------------------------------------------
# Panel B: the characteristics of the four final models (Table 1)
# ---------------------------------------------------------------------------
# (row of table1_model_comparison.csv, y label, log scale, y limits or None)
B_ROWS = [
    ("Parameter density (%)", "Parameter\ndensity (\\%)", True, (1, 500)),
    ("rho_Cij", r"$\rho_{C_{ij}}$", False, (0, 1.3)),
    ("Coupling strength ||J||_F", r"$\|J\|_F$", False, None),
    ("Entropy", r"Entropy", False, (100, 170)),
]


def format_b_value(row, model, value):
    """Keep two decimals for correlations and report full density as 100%.

    The released bmDCA parameter file measures 99.93%: a few couplings happen to come
    out exactly zero. Table 1 of the paper prints 100 for the same reason.
    """
    if row.startswith("Parameter density") and model == "bmDCA":
        return "100"
    if row == "rho_Cij":
        return f"{value:.2f}"
    return f"{value:.1f}"


def plot_model_characteristics(axes):
    # Table 1 does not depend on the classification scheme, so it always lives in
    # the results root, never in a scheme subtree.
    table = pd.read_csv(RESULTS_ROOT / "table1_model_comparison.csv", index_col=0)

    for ax, (row, label, log_scale, limits) in zip(axes, B_ROWS):
        values = [float(table.loc[row, model]) for model in MODELS]
        ax.bar(np.arange(len(MODELS)), values,
               color=[COLORS[model] for model in MODELS],
               edgecolor="white", linewidth=0.8, zorder=3)

        if log_scale:
            ax.set_yscale("log")
        if limits is not None:
            ax.set_ylim(*limits)
        else:
            ax.set_ylim(0, max(values) * 1.35)

        ax.set_ylabel(label, fontsize=B_LABEL_SIZE, labelpad=6)
        ax.set_xticks(np.arange(len(MODELS)))
        if ax is axes[-1]:
            ax.set_xticklabels(MODELS, fontsize=B_TICK_SIZE + 2)
        else:
            ax.set_xticklabels([])
        ax.tick_params(axis="y", labelsize=B_TICK_SIZE, which="major")
        ax.tick_params(axis="y", labelsize=B_TICK_SIZE, which="minor")
        ax.grid(True, axis="y", which="major", linestyle=":", linewidth=0.6)
        ax.set_axisbelow(True)

        for index, (model, value) in enumerate(zip(MODELS, values)):
            ax.annotate(format_b_value(row, model, value), xy=(index, value),
                        xytext=(0, 4), textcoords="offset points", ha="center",
                        va="bottom", fontsize=B_TICK_SIZE - 1, color="0.25", zorder=5)


# ---------------------------------------------------------------------------
# Panel C: the experimental functional fraction
# ---------------------------------------------------------------------------
BAR_WIDTH = 0.19
GROUP_GAP = 0.08


def plot_functional_fraction(ax):
    pooled = classification.natural_rate_table()
    pooled = pooled[pooled["experiment"].eq("pooled")].iloc[0]
    rates = classification.functional_rate_table()

    natural_centre = 0.0
    bin_centres = np.arange(len(BINS)) + 1.0 + GROUP_GAP

    # No interval on the natural bar: it is the benchmark, not one of the measurements
    # being compared, and 2205 sequences make its interval too narrow to read.
    ax.bar([natural_centre], [pooled["rate"]], BAR_WIDTH * 2.2, color=NATURAL_GREY,
           edgecolor="white", linewidth=0.8, zorder=3, label="natural CM")
    ax.axvline((natural_centre + bin_centres[0]) / 2, color="0.75", lw=1.2, ls=":",
               zorder=2)

    offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * BAR_WIDTH
    for model, offset in zip(MODELS, offsets):
        subset = rates[rates["model"].eq(model)].set_index("bin").loc[BINS]
        centres = bin_centres + offset
        heights = subset["rate"].to_numpy()
        errors = np.vstack([heights - subset["ci_low"].to_numpy(),
                            subset["ci_high"].to_numpy() - heights])
        ax.bar(centres, heights, BAR_WIDTH, color=COLORS[model], edgecolor="white",
               linewidth=0.8, zorder=3, label=model)
        ax.errorbar(centres, heights, yerr=errors, fmt="none", ecolor="0.2",
                    elinewidth=1.6, capsize=4, capthick=1.6, zorder=4)

    ax.set_xlabel("Sequence Divergence from Closest Natural Sequence",
                  fontsize=LABEL_SIZE, labelpad=8)
    ax.set_ylabel("Functional Fraction", fontsize=LABEL_SIZE, labelpad=8)
    ax.set_xticks([natural_centre] + list(bin_centres))
    ax.set_xticklabels(["natural"]
                       + [label.replace("-", "--").replace("%", r"\%")
                          for label in BINS], fontsize=TICK_SIZE)
    ax.tick_params(axis="y", labelsize=TICK_SIZE, which="major")
    ax.set_xlim(natural_centre - 0.62, bin_centres[-1] + 0.55)
    ax.set_ylim(0, max(pooled["rate"], rates["ci_high"].max()) * 1.07)
    ax.grid(True, axis="y", which="major", linestyle=":", linewidth=0.7)
    ax.set_axisbelow(True)

    # The natural bar is named on the x axis, so it needs no legend entry.
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(model) for model in MODELS]
    ax.legend([handles[index] for index in order], [labels[index] for index in order],
              frameon=False, fontsize=LEGEND_SIZE, loc="upper right")


# ---------------------------------------------------------------------------
# Assembly: A and B share the top row, C spans both columns
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(19, 16))
grid = GridSpec(2, 2, figure=fig, width_ratios=[1.32, 1], height_ratios=[1.15, 1.10],
                wspace=0.24, hspace=0.26)

ax_a = fig.add_subplot(grid[0, 0])
plot_entropy_vs_density(ax_a)

inner = GridSpecFromSubplotSpec(len(B_ROWS), 1, subplot_spec=grid[0, 1], hspace=0.25)
axes_b = [fig.add_subplot(inner[row]) for row in range(len(B_ROWS))]
plot_model_characteristics(axes_b)
fig.align_ylabels(axes_b)

ax_c = fig.add_subplot(grid[1, :])
plot_functional_fraction(ax_c)

fig.canvas.draw()
for ax, letter, dx in ((ax_a, "A", 0.048), (axes_b[0], "B", 0.072), (ax_c, "C", 0.048)):
    box = ax.get_position()
    fig.text(box.x0 - dx, box.y1 + 0.045, letter, fontsize=40, fontweight="bold",
             va="top", ha="left")

target = FIGURES_MAIN / "fig02_entropy_vs_parameter_density_extended"
fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.2)
fig.savefig(target.with_suffix(".png"), bbox_inches="tight", pad_inches=0.2, dpi=300)
plt.close(fig)
print(f"Figure written to {target}.pdf and .png")
