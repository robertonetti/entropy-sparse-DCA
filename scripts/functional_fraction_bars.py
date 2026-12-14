#!/usr/bin/env python3
"""
Functional fraction of each model per divergence bin, against the natural benchmark.

Figures
-------
figures/<scheme>/intermediate/functional_fraction_bars.{pdf,png}

Results
-------
results/<scheme>/functional_fraction_bars.csv

Inputs
------
../data/experiment/   the two released RE tables, through classification.py

What it shows
-------------
A grouped bar chart of the fraction of designed variants that the assay scores as
functional. The natural Chorismate Mutase sequences tested alongside the designs come
first, as the benchmark: they fix what fraction of real enzymes this assay calls
functional at all. The four models then follow in the three divergence bins, with
Wilson score intervals. The natural bar carries no interval, being the reference
rather than one of the measurements compared; its interval is in the CSV, and at
2205 sequences it spans only 0.409 to 0.450.

The counts and the rates behind every bar are in the CSV.

The classification scheme is the one `CM_CLASSIFICATION` selects, so the figure lands
in that scheme's own output tree and the published figures can never be overwritten:

    CM_CLASSIFICATION=natural-gmm-renorm python functional_fraction_bars.py

Runtime
-------
Seconds.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from paths import CLASSIFICATION_SCHEME, FIGURES_INTERMEDIATE, RESULTS_DIR
import classification
from classification import BINS, MODELS, functional_rate_table, natural_rate_table

print(classification.describe())

# The style of the other figures of the package (see entropy_and_energy_landscape.py).
plt.rcParams.update({
    "text.usetex": True,
    "font.weight": "normal",
    "axes.labelweight": "normal",
    "axes.titleweight": "normal",
})

LABEL_SIZE = 32          # axis labels
TICK_SIZE = 26           # tick labels
LEGEND_SIZE = 26         # legend entries

# The palette of the main figures, so a model keeps its colour across the package.
palette = sns.color_palette("deep", 4)
COLORS = {"meDCA": palette[0], "edDCA": palette[1],
          "bmDCA": palette[2], "eaDCA": palette[3]}
NATURAL_COLOR = "#6E6E6E"

BAR_WIDTH = 0.19
GROUP_GAP = 0.08         # extra space between the natural bar and the binned groups

rates = functional_rate_table()
naturals = natural_rate_table()
pooled = naturals[naturals["experiment"].eq("pooled")].iloc[0]

# Natural sequences first, then the three divergence bins.
natural_centre = 0.0
bin_centres = np.arange(len(BINS)) + 1.0 + GROUP_GAP

fig, ax = plt.subplots(figsize=(12, 7))

# ---------------------------------------------------------------------------
# The natural benchmark, on its own
# ---------------------------------------------------------------------------
ax.bar([natural_centre], [pooled["rate"]], BAR_WIDTH * 2.2,
       color=NATURAL_COLOR, edgecolor="white", linewidth=0.8, zorder=3,
       label="natural CM")
ax.axvline((natural_centre + bin_centres[0]) / 2, color="0.75", lw=1.2, ls=":", zorder=2)

# ---------------------------------------------------------------------------
# Four models x three divergence bins
# ---------------------------------------------------------------------------
offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * BAR_WIDTH

for model, offset in zip(MODELS, offsets):
    subset = rates[rates["model"].eq(model)].set_index("bin").loc[BINS]
    centres = bin_centres + offset
    heights = subset["rate"].to_numpy()
    errors = np.vstack([heights - subset["ci_low"].to_numpy(),
                        subset["ci_high"].to_numpy() - heights])

    ax.bar(centres, heights, BAR_WIDTH, label=model, color=COLORS[model],
           edgecolor="white", linewidth=0.8, zorder=3)
    ax.errorbar(centres, heights, yerr=errors, fmt="none", ecolor="0.2",
                elinewidth=1.6, capsize=4, capthick=1.6, zorder=4)


# ---------------------------------------------------------------------------
# Axes
# ---------------------------------------------------------------------------
ax.set_xticks([natural_centre] + list(bin_centres))
ax.set_xticklabels(["natural"]
                   + [label.replace("-", "--").replace("%", r"\%") for label in BINS],
                   fontsize=TICK_SIZE)
ax.set_xlabel("Sequence Divergence from Closest Natural Sequence",
              fontsize=LABEL_SIZE, labelpad=10)
ax.set_ylabel("Functional Fraction", fontsize=LABEL_SIZE, labelpad=10)
ax.set_xlim(natural_centre - 0.62, bin_centres[-1] + 0.55)
ax.set_ylim(0, max(pooled["rate"], rates["ci_high"].max()) * 1.07)

ax.grid(True, axis="y", alpha=0.25, linestyle="--", linewidth=1)
ax.set_axisbelow(True)
ax.tick_params(axis="both", which="major", labelsize=TICK_SIZE,
               direction="in", length=8, width=1.5)
ax.tick_params(axis="both", which="minor", direction="in", length=4, width=1)
plt.setp(ax.get_xticklabels(), fontsize=TICK_SIZE)
plt.setp(ax.get_yticklabels(), fontsize=TICK_SIZE)
for spine in ax.spines.values():
    spine.set_linewidth(1.5)
    spine.set_color("#2F2F2F")

handles, labels = ax.get_legend_handles_labels()
order = [labels.index(model) for model in MODELS] + [labels.index("natural CM")]
ax.legend([handles[index] for index in order], [labels[index] for index in order],
          prop={"size": LEGEND_SIZE, "weight": "normal"}, frameon=False, ncol=5,
          loc="upper center", bbox_to_anchor=(0.5, 1.16), handlelength=1.6,
          columnspacing=1.1, handletextpad=0.5)

fig.tight_layout()

target = FIGURES_INTERMEDIATE / "functional_fraction_bars"
fig.savefig(target.with_suffix(".pdf"), bbox_inches="tight")
fig.savefig(target.with_suffix(".png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"Figure written to {target}.pdf and .png")

# ---------------------------------------------------------------------------
# The numbers behind the bars
# ---------------------------------------------------------------------------
export = rates.copy()
export.insert(0, "group", export["model"].astype(str))
export = export.drop(columns=["model"])
natural_rows = naturals.rename(columns={"experiment": "bin"})
natural_rows.insert(0, "group", "natural CM")
columns = ["group", "bin", "tested", "functional", "rate", "ci_low", "ci_high"]

table = pd.concat([natural_rows[columns], export[columns]], ignore_index=True)
csv_target = RESULTS_DIR / "functional_fraction_bars.csv"
table.to_csv(csv_target, index=False)
print(f"Numbers written to {csv_target}\n")
print(table.to_string(index=False))
