#!/usr/bin/env python3
"""
In vivo experimental results of the artificial designs: Fig. S1 and Table 2.

Figures
-------
Fig. S1   figures/supplementary/figS1_experimental_functional_rates.{pdf,png}

Results
-------
Tab. 2    results/table2_functional_rates.csv   functional rate per model and
          divergence bin, with Wilson 95% confidence intervals

Inputs
------
../data/experiment/*.csv   the released relative-enrichment tables, read through
                           classification.py, which applies the active scheme

Runtime
-------
Seconds, CPU only.

# Experimental Validation Analysis

Each panel shows the distribution of the normalized relative enrichment of one model in
one divergence bin, with a two-component Gaussian mixture fitted to it, the number of
tested designs n, and the fraction p classified as functional.

Converted from the notebook data_analysis/experiment.ipynb. The plotting code is
unchanged; the measured vectors, which the notebook carried inline, are now read from
the released CSVs. The two are identical for the published scheme, value by value and
in the same order, and reading them makes the figure follow the active classification.
Cell boundaries are kept as `# %%`, so the script can also be run cell by cell.
"""

# %% [markdown]
# ## Imports and Plot Configuration
#
# Load numerical, plotting, and Gaussian mixture model dependencies. The shared color palette is defined here so all panels use the same model-to-color mapping.

# %%
import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture

# Define color palette for the four DCA model variants
palette = sns.color_palette("deep", 4)
colors = {
    'highS': palette[0],    # High entropy model - Cool blue
    'bmDCA': palette[1],    # Boltzmann machine DCA - Purple-pink
    'dense': palette[2],    # Dense DCA - Pink-orange
    'eaDCA': palette[3]     # Extreme attributes DCA - Warm red
}

# Configure LaTeX-style plotting aesthetics for publication quality
plt.rcParams.update({
    "text.usetex": True,
})

print("Setup complete!")

from paths import CLASSIFICATION_SCHEME, FIGURES_SUPPLEMENTARY, PUBLISHED_SCHEME, RESULTS_DIR
import classification
from classification import BINS, decision_thresholds, functional_rate_table, load_designs

print(classification.describe())

# Which vertical guide the panels carry, set with CM_FIGS1_THRESHOLD:
#   "paper"  the line at 0.42 of the published figure. It is a visual guide between the
#            two modes, not the classifier's threshold, and it is the same in all twelve
#            panels, whereas the two experiments do not share a threshold.
#   "actual" the decision boundary of the active scheme, per panel.
# The published figure is reproduced exactly by default; for any other scheme the 0.42
# guide would belong to a classification that is not the one being plotted, so the
# actual boundary is drawn instead.
THRESHOLD_MODE = os.environ.get(
    "CM_FIGS1_THRESHOLD",
    "paper" if CLASSIFICATION_SCHEME == PUBLISHED_SCHEME else "actual").strip()
if THRESHOLD_MODE not in ("paper", "actual"):
    raise ValueError(f"CM_FIGS1_THRESHOLD={THRESHOLD_MODE!r} is not 'paper' or 'actual'")

PAPER_GUIDE = 0.42
ACTUAL_THRESHOLDS = decision_thresholds()
print(f"Vertical guide: {THRESHOLD_MODE}"
      + ("" if THRESHOLD_MODE == "paper"
         else "  " + str({m: round(v, 4) for m, v in ACTUAL_THRESHOLDS.items()})))

# %% [markdown]
# ## Experimental Measurements
#
# The normalized relative enrichment and the functional label of every tested design,
# under the active classification scheme. Natural sequences and the standard curve are
# not part of the panels.

# %%
designs = load_designs()

# Batches 1..3 are the three divergence bins, in increasing order.
BATCH_OF_BIN = {bin_label: index for index, bin_label in enumerate(BINS, start=1)}

measurements = {}
for model in ["bmDCA", "eaDCA", "edDCA", "meDCA"]:
    measurements[model] = {}
    for bin_label, batch in BATCH_OF_BIN.items():
        subset = designs[designs["model"].eq(model) & designs["bin"].eq(bin_label)]
        measurements[model][batch] = (subset["re"].to_numpy(dtype=float),
                                      subset["functional"].to_numpy(dtype=int))
        print(f"{model} {bin_label}: n={len(subset)}, "
              f"functional={int(subset['functional'].sum())}")

# %% [markdown]
# ## Table 2 — functional rate per model and divergence bin

# %%
rate_table = functional_rate_table()
rate_table["summary"] = rate_table.apply(
    lambda row: f"{100 * row['rate']:.1f}% "
                f"[{100 * row['ci_low']:.1f}%-{100 * row['ci_high']:.1f}%]", axis=1)
print(rate_table.pivot(index="model", columns="bin", values="summary").to_string())

table2_path = RESULTS_DIR / "table2_functional_rates.csv"
rate_table.to_csv(table2_path, index=False)
print("Saved:", table2_path)

models_cell7 = measurements  # built above from the released CSVs

xmin_hist, xmax_hist = -0.5, 1.15
n_bins = 32
bin_edges = np.linspace(xmin_hist, xmax_hist, n_bins + 1)

xmin_plot, xmax_plot = -0.55, 1.2

batch_labels = {
    1: r"20--25\% seq. divergence",
    2: r"40--45\% seq. divergence",
    3: r"60--65\% seq. divergence",
}

fig, axes = plt.subplots(4, 3, figsize=(22, 18), sharey=True)

# Keep explicit spacing knobs for manual tuning.
SUBPLOT_WSPACE = 0.02
SUBPLOT_HSPACE = 0.02

for row, (model, batches) in enumerate(models_cell7.items()):
    for col, (batch_id, (norm_re, func)) in enumerate(batches.items()):
        ax = axes[row, col]

        ax.hist(
            norm_re,
            bins=bin_edges,
            alpha=0.7,
            color=palette[0],
            edgecolor="white",
            label="Data",
            density=True,
        )

        X = norm_re.reshape(-1, 1)
        gmm = GaussianMixture(n_components=2, random_state=0)
        gmm.fit(X)

        x = np.linspace(xmin_plot, xmax_plot, 500).reshape(-1, 1)
        pdf = np.exp(gmm.score_samples(x))
        ax.plot(x, pdf, color="#1F4E79", lw=3)

        ax.set_xlim(xmin_plot, xmax_plot)
        ax.set_xticks([-0.5, 0.0, 0.5, 1.0])
        ax.tick_params(axis="x", labelsize=30)
        ax.tick_params(axis="y", labelsize=30)

        if row == 0:
            ax.set_title(batch_labels[batch_id], fontsize=36, fontweight="bold", pad=15)

        if col == 0:
            ax.text(
                -0.065,
                0.5,
                model,
                transform=ax.transAxes,
                fontsize=40,
                fontweight="bold",
                ha="right",
                va="center",
                rotation=90,
            )

        if row == len(models_cell7) - 1:
            ax.set_xlabel("normalized relative enrichment", fontsize=30, fontweight="bold")
        else:
            ax.set_xticklabels([])

        ax.text(
            0.02,
            0.95,
            f"n={len(norm_re)}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=30,
            color="black",
            fontweight="bold",
        )

        frac_func = func.mean()
        ax.text(
            0.95,
            0.5,
            f"p={frac_func:.3f}",
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=30,
            color="black",
            fontweight="bold",
        )

        ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
        guide = PAPER_GUIDE if THRESHOLD_MODE == "paper" else ACTUAL_THRESHOLDS[model]
        ax.axvline(x=guide, color="#1F4E79", linestyle="--", lw=2.5)

plt.tight_layout()
fig.subplots_adjust(wspace=SUBPLOT_WSPACE, hspace=SUBPLOT_HSPACE)

plt.savefig(FIGURES_SUPPLEMENTARY / "figS1_experimental_functional_rates.pdf")
plt.savefig(FIGURES_SUPPLEMENTARY / "figS1_experimental_functional_rates.png", dpi=300)
plt.show()
