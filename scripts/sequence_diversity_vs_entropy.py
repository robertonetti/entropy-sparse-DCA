#!/usr/bin/env python3
"""
Hamming diversity does not track the size of the accessible sequence space: Fig. S9.

Figures
-------
Fig. S9   figures/supplementary/figS9_hamming_vs_entropy.{pdf,png}

Results
-------
results/hamming_diversity_by_bin.csv   mean and standard deviation of the pairwise
                                       Hamming distance, per model and divergence bin

Inputs
------
../data/experiment/*.csv   the aligned sequences of the experimentally tested designs,
                           read through classification.py

Runtime
-------
Seconds, CPU only.

What the figure shows
---------------------
Left: the mean pairwise Hamming distance between the designs of one model inside one
divergence bin, for the four models ordered by increasing entropy; the error bars are
one standard deviation over the pairs. Right: the model entropy S, which increases
monotonically over the same models.

The point of the figure is the contrast between the two panels. The mean pairwise
Hamming distance between sequences drawn from a model depends only on its one-site
frequencies (Method S1, Eq. S28), which every model reproduces by construction. It is
therefore nearly the same for all four models, and it even runs the wrong way at close
divergence, while the effective number of accessible sequences Omega = e^S differs by
tens of orders of magnitude.

All tested designs enter the distances, functional and non-functional alike, so the
figure is the same under every classification scheme.
"""

# %%
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # Save figures without needing a display
import matplotlib.pyplot as plt
import seaborn as sns

from classification import BINS, MODELS, load_designs
from paths import FIGURES_SUPPLEMENTARY, RESULTS_DIR

# Total entropies of the four models, as in Table 1.
S_TOT = {"eaDCA": 113.35, "bmDCA": 121.82, "edDCA": 136.05, "meDCA": 150.13}

# Models ordered by increasing entropy, as on the x axis of the figure.
ORDERED_MODELS = sorted(MODELS, key=lambda model: S_TOT[model])

BIN_LABELS = {"20-25%": "20-25% divergence",
              "40-45%": "40-45% divergence",
              "60-65%": "60-65% divergence"}


# %%
def pairwise_hamming(sequences):
    """Mean and standard deviation of the Hamming distance over all distinct pairs.

    `sequences` is a list of aligned strings of equal length; the distances are the
    number of differing positions, out of L = 96, as plotted in the figure.
    """
    residues = np.array([list(sequence) for sequence in sequences])
    if len(residues) < 2:
        return np.nan, np.nan, 0

    distances = [(residues[index + 1:] != residues[index]).sum(axis=1)
                 for index in range(len(residues) - 1)]
    distances = np.concatenate(distances)
    return float(distances.mean()), float(distances.std()), len(residues)


# %%
designs = load_designs()
sequence_length = designs["seq"].str.len().unique()
if len(sequence_length) != 1:
    raise RuntimeError(f"the tested designs are not aligned: lengths {sequence_length}")
print(f"{len(designs)} tested designs of length {sequence_length[0]}")

records = []
for divergence_bin in BINS:
    for model in ORDERED_MODELS:
        subset = designs[designs["model"].eq(model) & designs["bin"].eq(divergence_bin)]
        mean, std, count = pairwise_hamming(subset["seq"].tolist())
        records.append({"model": model, "bin": divergence_bin, "n_designs": count,
                        "mean_hamming": mean, "std_hamming": std})
        print(f"{model:6s} {divergence_bin:7s} n={count:4d}  <d> = {mean:6.2f} +/- {std:5.2f}")

diversity = pd.DataFrame(records)
output_csv = RESULTS_DIR / "hamming_diversity_by_bin.csv"
diversity.to_csv(output_csv, index=False)
print(f"\nSaved: {output_csv}")

# %%
# ==============================================================================
# FIGURE S9
# ==============================================================================

plt.rcParams.update({"font.size": 11})

fig, (ax_hamming, ax_entropy) = plt.subplots(1, 2, figsize=(13, 4.6),
                                             gridspec_kw={"width_ratios": [1.6, 1]})

palette = sns.color_palette("tab10")
x = np.arange(len(ORDERED_MODELS))

for index, divergence_bin in enumerate(BINS):
    subset = (diversity[diversity["bin"].eq(divergence_bin)]
              .set_index("model").loc[ORDERED_MODELS])
    ax_hamming.errorbar(x, subset["mean_hamming"], yerr=subset["std_hamming"],
                        marker="o", markersize=7, capsize=4, lw=1.8,
                        color=palette[index], label=BIN_LABELS[divergence_bin])

ax_hamming.set_title("Diversity by Hamming distance")
ax_hamming.set_ylabel("mean pairwise Hamming distance\namong generated sequences")
ax_hamming.set_xlabel(r"model (increasing entropy $\rightarrow$)")
ax_hamming.set_xticks(x)
ax_hamming.set_xticklabels([f"{model}\nS={S_TOT[model]:.0f}" for model in ORDERED_MODELS])
ax_hamming.legend(loc="lower left", frameon=False)
ax_hamming.grid(alpha=0.3, linestyle="--")

ax_entropy.bar(x, [S_TOT[model] for model in ORDERED_MODELS], color=palette[0],
               width=0.6, zorder=3)
for position, model in zip(x, ORDERED_MODELS):
    ax_entropy.annotate(f"{S_TOT[model]:.0f}", (position, S_TOT[model]),
                        textcoords="offset points", xytext=(0, 4),
                        ha="center", fontsize=10)
ax_entropy.set_title("Diversity by entropy")
ax_entropy.set_ylabel(r"model entropy $S$   $(\Omega = e^{S})$")
ax_entropy.set_xticks(x)
ax_entropy.set_xticklabels(ORDERED_MODELS)
ax_entropy.set_ylim(105, 155)
ax_entropy.grid(axis="y", alpha=0.3, linestyle="--")

fig.suptitle("Hamming distance does not track the size of the accessible sequence "
             "space; entropy does", y=1.02)
fig.tight_layout()

for extension in ("pdf", "png"):
    path = FIGURES_SUPPLEMENTARY / f"figS9_hamming_vs_entropy.{extension}"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    print("Saved:", path)
