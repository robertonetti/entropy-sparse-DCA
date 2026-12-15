#!/usr/bin/env python3
"""
Is the functional space ACCESSIBLE to meDCA strictly larger than that of the other models?

The question is not "which model scores the functional designs best" but "which functional
designs could each model ever have PRODUCED as a design campaign".

Operational definition (selection stringency = budget / shortlist)
------------------------------------------------------------------
A design campaign with model S draws N sequences, keeps those in a divergence bin, and
shortlists the k most probable ones.  A sequence A is therefore ACCESSIBLE to S at
stringency q0 = k/N when A would make that shortlist, i.e. when

    q_S(A) = Pr_{B ~ S} [ E_S(B) <= E_S(A) ]        (restricted to A's divergence bin)

satisfies q_S(A) <= q0.  q_S(A) is simply the rank of A inside S's own 2,000,000-sequence
sample in that bin, so it needs no partition function and no new sampling: at fixed S the
ranking by energy is the ranking by probability.

Two criteria are run side by side:
  "decile"            : q0 = 0.10, the TRUE decile of S's 2M sample inside the bin.
  "decile_or_maxtested": the threshold used by the published analysis,
                        T(S,b) = max{ q10 , max E_S over S's own ~250 tested designs in b }.
                        It is more permissive and forces the diagonal to 1 by construction.
Because accessibility only depends on the rank q_S(A), the second criterion is simply a
different OPERATING POINT on the same curve: its effective stringency q_eff(S,b) = q_S(T)
differs from model to model, and is marked on fig1.

q0 = 0.10 reproduces the stringency actually used to build the tested library (the designs
were drawn from the lowest-energy decile of their generator inside the bin), so the default
is calibrated on the real experiment rather than chosen by us.

Honest reading: q_S(A) is the probability of reaching A's LEVEL of probability, not of
hitting the sequence A itself.  The supported claim is "a campaign run with S would never
have shortlisted A", which is the strongest statement the energies alone can support.

Three things are established separately
---------------------------------------
1. ASYMMETRY (containment).  R[G][S] = fraction of G's functional designs accessible to S.
   The diagonal is ~1 by construction, only the off-diagonal counts.  If meDCA's functional
   space contains the others', R[G][meDCA] is high for every G while R[meDCA][S] is low.
   Tested pairwise with an exact McNemar test on the designs of the two models that are
   NEITHER of the two being compared, so neither model has home advantage.
2. NO FREE THRESHOLD.  The coverage curve sweeps the whole stringency range instead of
   fixing q0.
3. FUNCTIONAL SPECIFICITY.  Everything is repeated on the NON-functional tested designs.
   A higher-entropy model covers more sequence space whatever the phenotype; only an excess
   of coverage on functional designs over non-functional ones says something about
   FUNCTIONAL space.

Outputs go to results/functional_space_coverage/.  Nothing existing is modified.

Run with:  conda run -n DCA_env python scripts/functional_space_coverage.py
Use --panel-a-only to export the first two ranking panels from the saved design ranks.
Use --ranking-and-coverage to combine those panels with the coverage curves for the same bins.
Use --ranking-and-coverage-shared-x to display both panels on the same linear rank scale.
Use --ranking-and-coverage-with-own to add each ranking model's own functional designs.
Use --classification natural-gmm with any of those to relabel the designs with the Gaussian
mixture model fitted on the natural CM sequences instead of the published null-mode 3-sigma
criterion; the figure files then carry a _natural_gmm suffix.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import binomtest

from adabmDCA.fasta import get_tokens, encode_sequence
from adabmDCA.functional import one_hot
from adabmDCA.io import load_params
from adabmDCA.statmech import compute_energy

from paths import CACHE_DIR, CLASSIFICATION_SCHEME, EXPERIMENT_DIR, FIGURES_INTERMEDIATE, MODEL_FILES, RESULTS_DIR

ORDER = ["eaDCA", "bmDCA", "edDCA", "meDCA"]          # increasing entropy
BINS = {"20-25%": (0.20, 0.25), "40-45%": (0.40, 0.45), "60-65%": (0.60, 0.65)}
Q0 = 0.10                   # default stringency: the decile actually used by the experiment
OUT = RESULTS_DIR / "functional_space_coverage"
OUT.mkdir(parents=True, exist_ok=True)
PLOTS = FIGURES_INTERMEDIATE / "functional_space_coverage"
PLOTS.mkdir(parents=True, exist_ok=True)

tokens = get_tokens("protein")
COLORS = dict(zip(["meDCA", "edDCA", "bmDCA", "eaDCA"], sns.color_palette("deep", 4).as_hex()))
plt.rcParams.update({"font.size": 13, "axes.labelsize": 15, "axes.titlesize": 15})


def plot_functional_ranks(ax, designs, divergence_bin, rng, *, include_own=False, marker_size=22):
    for row, scorer in enumerate(ORDER):
        foreign_models = [model for model in ORDER if model != scorer]
        generators = [scorer, *foreign_models] if include_own else foreign_models
        offsets = (-0.33, -0.11, 0.11, 0.33) if include_own else (-0.24, 0.0, 0.24)
        median_half_height = 0.085 if include_own else 0.11
        for generator, offset in zip(generators, offsets):
            mask = designs.bin.eq(divergence_bin) & designs.functional & designs.model.eq(generator)
            ranks = 100 * designs.loc[mask, f"q_{scorer}"].to_numpy()
            if not ranks.size:
                continue
            lane = row + offset
            jitter = rng.uniform(-0.055, 0.055, ranks.size)
            if generator == scorer:
                ax.scatter(ranks, lane + jitter, s=27, facecolor="none", edgecolor=COLORS[generator],
                           linewidth=0.9, alpha=0.85, zorder=2)
            else:
                ax.scatter(ranks, lane + jitter, s=marker_size, color=COLORS[generator],
                           alpha=0.65, edgecolor="none", zorder=2)
            ax.plot([np.median(ranks)] * 2, [lane - median_half_height, lane + median_half_height],
                    color="k", lw=2.8, zorder=3)
    ax.set_title(f"divergence {divergence_bin}", fontsize=21)


def plot_first_two_ranking_panels(axes, designs, *, include_own=False, marker_size=22):
    rng = np.random.default_rng(0)
    for ax, divergence_bin in zip(axes, list(BINS)[:2]):
        plot_functional_ranks(ax, designs, divergence_bin, rng, include_own=include_own,
                              marker_size=marker_size)
        ax.set_title(f"{divergence_bin.replace('-', '–')} divergence", fontsize=16, fontweight="bold")
        ax.set(xlim=(-2, 102), ylim=(3.6, -0.6), xticks=[0, 25, 50, 75, 100])
        ax.tick_params(labelsize=13)
        for row in range(len(ORDER) - 1):
            ax.axhline(row + 0.5, color="0.85", lw=0.9)
    axes[0].set_yticks(range(len(ORDER)), ORDER, fontsize=14, fontweight="bold")
    for label, scorer in zip(axes[0].get_yticklabels(), ORDER):
        label.set_color(COLORS[scorer])
    axes[0].set_ylabel("Ranking model", fontsize=14)


def ranking_legend():
    handles = [plt.Line2D([], [], ls="", marker="o", ms=8, color=COLORS[model],
                          label=f"Designed by {model}") for model in ORDER]
    handles.append(plt.Line2D([], [], color="k", lw=2.8, label="Median"))
    return handles


def save_first_two_ranking_panels(designs):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.16, right=0.985, top=0.74, bottom=0.23, wspace=0.10)
    plot_first_two_ranking_panels(axes, designs)
    fig.suptitle("How each model ranks functional sequences designed by the others", fontsize=19, fontweight="bold")
    fig.legend(handles=ranking_legend(), loc="upper center", bbox_to_anchor=(0.55, 0.90), ncol=5, frameon=False, fontsize=12)
    fig.supxlabel("Energy rank within the ranking model’s samples in the same divergence bin (%)", y=0.115, fontsize=14)
    fig.text(0.55, 0.055, "Each dot is one functional sequence. Lower ranks indicate higher model probability.",
             ha="center", fontsize=12)
    for extension in ("png", "pdf"):
        fig.savefig(PLOTS / f"fig4_panel_a_first_two.{extension}", dpi=200)
    plt.close(fig)


def plot_coverage_curves(ax, coverage, divergence_bin, *, log_x=True, include_nonfunctional=True):
    styles = [("functional", "-", 3.4, 1.0)]
    if include_nonfunctional:
        styles.append(("non-functional", ":", 2.2, 0.6))
    for model in ORDER:
        for phenotype, style, width, alpha in styles:
            subset = coverage.loc[coverage.pheno.eq(phenotype) & coverage.bin.eq(divergence_bin)
                                  & coverage.scorer.eq(model)]
            ax.plot(100 * subset.q0, subset.coverage, style, color=COLORS[model], lw=width, alpha=alpha)
    if log_x:
        ax.set_xscale("log")
        ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"])
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)


def pooled_functional_coverage(designs, coverage):
    pooled = coverage.loc[coverage.pheno.eq("functional")].copy()
    functional_by_bin = designs.loc[designs.functional].groupby("bin", sort=False)
    for (divergence_bin, model), curve in pooled.groupby(["bin", "scorer"], sort=False):
        functional = functional_by_bin.get_group(divergence_bin)
        ranks = np.sort(functional[f"q_{model}"].to_numpy())
        pooled.loc[curve.index, "coverage"] = np.searchsorted(ranks, curve.q0, side="right") / ranks.size
        pooled.loc[curve.index, "n_test"] = ranks.size
    return pooled


CLASSIFICATION_COLUMNS = {"null-3sigma": "Null Mode 3Sigma Classification",
                          "natural-gmm": "Natural Gaussian Mixture Model Classification",
                          # the renormalization moves the zero of the RE axis, not any label
                          "natural-gmm-renorm": "Natural Gaussian Mixture Model Classification"}


def experimental_labels(column):
    """Functional labels of every tested design under one of the two classifications of the RE data."""
    frames = []
    for path in [EXPERIMENT_DIR / "bmDCA_edDCA_eaDCA_CM_REdata.csv", EXPERIMENT_DIR / "meDCA_CM_REdata.csv"]:
        raw = pd.read_csv(path, keep_default_na=False, dtype=str)
        group = raw["Group"].str.split()
        frames.append(pd.DataFrame({
            "sid": raw["Name"].str.split(r"\s*\|\s*DCAenergy", regex=True).str[0].str.strip(),
            "model": group.str[0], "bin": group.str[1],
            "functional": raw[column].str.strip().eq("Functional")}))
    return pd.concat(frames, ignore_index=True).drop_duplicates(["sid", "model", "bin"])


def relabel_designs(designs, coverage, classification):
    """Swap the functional labels and rebuild the leave-one-out coverage curves on the same q0 grid."""
    labels = experimental_labels(CLASSIFICATION_COLUMNS[classification])
    designs = designs.drop(columns="functional").merge(labels, on=["sid", "model", "bin"], how="left",
                                                       validate="one_to_one")
    assert designs.functional.notna().all(), "some designs have no label in the experimental data"
    designs["functional"] = designs.functional.astype(bool)
    rows = []
    for (divergence_bin, scorer), curve in coverage.loc[coverage.pheno.eq("functional")].groupby(
            ["bin", "scorer"], sort=False):
        test = designs.loc[designs.bin.eq(divergence_bin) & designs.functional & designs.model.ne(scorer)]
        ranks = np.sort(test[f"q_{scorer}"].to_numpy())
        for q0 in curve.q0:
            rows.append({"pheno": "functional", "bin": divergence_bin, "scorer": scorer, "q0": q0,
                         "coverage": np.searchsorted(ranks, q0, side="right") / ranks.size,
                         "n_test": ranks.size})
    return designs, pd.DataFrame(rows)


def save_ranking_and_coverage(designs, coverage, *, shared_linear_x=False, include_own=False, suffix="",
                              classification_note=""):
    fig = plt.figure(figsize=(13, 9.6))
    bottom = (0.19 if classification_note else 0.155) if shared_linear_x else 0.13
    grid = fig.add_gridspec(2, 2, left=0.145 if shared_linear_x else 0.125, right=0.98,
                           top=0.835, bottom=bottom, hspace=0.42 if shared_linear_x else 0.71, wspace=0.10)
    ranking_axes, coverage_axes = grid.subplots(sharex=True if shared_linear_x else "row", sharey="row")
    plot_first_two_ranking_panels(ranking_axes, designs, include_own=include_own)
    if shared_linear_x:
        for ax in ranking_axes:
            ax.tick_params(axis="x", labelbottom=True)
            ax.tick_params(labelsize=17)
            ax.title.set_fontsize(19)
        ranking_axes[0].yaxis.label.set_fontsize(17)
    if include_own:
        coverage = pooled_functional_coverage(designs, coverage)
    for ax, divergence_bin in zip(coverage_axes, list(BINS)[:2]):
        plot_coverage_curves(ax, coverage, divergence_bin, log_x=not shared_linear_x,
                             include_nonfunctional=not (shared_linear_x or include_own))
        if not shared_linear_x:
            ax.set_title(f"{divergence_bin.replace('-', '–')} divergence", fontsize=16, fontweight="bold")
        ax.tick_params(labelsize=17 if shared_linear_x else 13)
    coverage_axes[0].set_ylabel("Fraction of designs" if shared_linear_x else "Sequences included",
                                fontsize=17 if shared_linear_x else 14)
    coverage_axes[0].set_yticks(np.linspace(0, 1, 5), ["0%", "25%", "50%", "75%", "100%"])

    coverage_box = coverage_axes[0].get_position()
    stem = "fig_ranking_and_cumulative_coverage"
    if shared_linear_x:
        stem += "_shared_x"
        if include_own:
            stem += "_with_own"
        for ax in [*ranking_axes, *coverage_axes]:
            ax.axvline(100 * Q0, color="0.25", ls="--", lw=1.6, zorder=1)
        title_a = ("Functional designs ranked by each model" if include_own
                   else "Functional designs of other models, ranked by each model")
        fig.text(0.04, 0.956, f"A   {title_a}", fontsize=23, fontweight="bold")
        handles = [plt.Line2D([], [], ls="", label="Generated by:")]
        handles += [plt.Line2D([], [], ls="", marker="o", ms=9, color=COLORS[model], alpha=0.8, label=model)
                    for model in ORDER]
        if include_own:
            handles.append(plt.Line2D([], [], ls="", marker="o", ms=9, mfc="none", mec="0.3", mew=1.2,
                                      label="own design"))
        handles.append(plt.Line2D([], [], color="k", ls="", marker="|", ms=16, mew=2.4, label="median"))
        handles.append(plt.Line2D([], [], color="0.25", ls="--", lw=1.6, label="experimental selection (top 10%)"))
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.928),
                   ncol=len(handles), frameon=False, fontsize=12.5 if include_own else 14, handletextpad=0.25,
                   columnspacing=0.6 if include_own else 1.0,
                   handlelength=1.2)
        title_b = ("Cumulative distribution of the ranks in A" if include_own
                   else "Cumulative distribution of the same ranks")
        fig.text(0.04, coverage_box.y1 + 0.027, f"B   {title_b}",
                 fontsize=23, fontweight="bold")
        coverage_axes[0].legend(handles=[plt.Line2D([], [], color=COLORS[model], lw=3.4, label=model)
                                         for model in ORDER],
                                title="Ranking model", loc="lower right", fontsize=13, title_fontsize=13,
                                frameon=True, framealpha=0.95, edgecolor="0.8")
        fig.text(0.562, bottom - 0.072, "Energy rank within the ranking model (%)", ha="center", fontsize=18)
        caption = ("Dots: functional designs, ranked by the model of their row. "
                   "Curves: cumulative distribution of the dots of the same row.\n"
                   "Dashed line: top-10% energy cutoff used to select the experimentally tested designs.")
        if classification_note:
            caption += "\n" + classification_note
        fig.text(0.562, 0.012, caption, ha="center", va="bottom", fontsize=12, linespacing=1.4)
        fig.align_ylabels([ranking_axes[0], coverage_axes[0]])
    else:
        rank_box = ranking_axes[0].get_position()
        fig.text(0.04, 0.956, "A   Cross-model ranks of functional sequences", fontsize=19, fontweight="bold")
        fig.legend(handles=ranking_legend(), loc="upper center", bbox_to_anchor=(0.55, 0.928),
                   ncol=5, frameon=False, fontsize=12)
        fig.text(0.552, rank_box.y0 - 0.050, "Energy rank in the scoring model’s bin (%)", ha="center", fontsize=14)
        fig.text(0.04, coverage_box.y1 + 0.099, "B   Cumulative coverage of sequences from other models",
                 fontsize=19, fontweight="bold")
        handles = [plt.Line2D([], [], color=COLORS[model], lw=3, label=model) for model in ORDER]
        handles.extend([plt.Line2D([], [], color="0.35", lw=3, label="Functional"),
                        plt.Line2D([], [], color="0.35", lw=2.2, ls=":", label="Non-functional")])
        fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, coverage_box.y1 + 0.072),
                   ncol=len(handles), frameon=False, fontsize=12)
        fig.text(0.552, 0.067, "Top fraction of the scoring model’s ranking retained (log scale)",
                 ha="center", fontsize=14)
    for extension in ("png", "pdf"):
        fig.savefig(PLOTS / f"{stem}{suffix}.{extension}", dpi=200)
    plt.close(fig)


def save_figure04_extended(designs, coverage, *, scheme, classification_note="", suffix=""):
    """Fig. 4 with four panels: the cross-model energy penalties and histograms of
    cross_model_scoring.py, plus the ranking and cumulative-coverage panels of this script.

    The heatmaps and histograms are redrawn from the cache that cross_model_scoring.py
    wrote under the same classification `scheme`, so the energies and the median
    penalties are exactly those of its own figure; the ranking and coverage panels use
    that same scheme.

    Style: that of the published figures (LaTeX sans-serif text, inward ticks, no bold).
    Layout: one column per divergence bin, named once at the top, and two bands of rows
    separated by white space. The first band holds A (median penalty heatmaps, scoring
    model on the rows) and B (energy histograms of the two cells of A outlined in black);
    the second holds C (cross-model ranks of the functional designs) and D (their
    cumulative distribution), stacked on the same x axis. `classification_note` is
    accepted for symmetry with the other figures but no caption is drawn.
    """
    import shutil

    from paths import FIGURES_MAIN

    cache_path = CACHE_DIR / f"fig04_panels_ab_{scheme}.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"{cache_path} is missing: run cross_model_scoring.py under the same "
            f"classification first (CM_CLASSIFICATION={scheme}), it writes the energies "
            "and penalty matrices of the heatmaps and histograms.")
    cache = np.load(cache_path, allow_pickle=False)
    models = [str(m) for m in cache["models"]]
    assert models == ORDER, f"model order of the cache {models} differs from {ORDER}"
    plot_bins = [str(b) for b in cache["plot_bins"]]
    assert plot_bins == list(BINS)[:2], f"bins of the cache {plot_bins} differ from {list(BINS)[:2]}"

    # Same style as cross_model_scoring.py and the other figures of the paper.
    use_tex = all(shutil.which(program) for program in ("latex", "dvipng", "kpsewhich"))
    percent = r"\%" if use_tex else "%"
    dash = "--" if use_tex else "–"
    arrows = ((r"$\leftarrow$ more probable", r"less probable $\rightarrow$") if use_tex
              else ("← more probable", "less probable →"))
    tick, label, legend, annotation, letter = 29, 35, 31, 31, 47
    style = {
        "text.usetex": use_tex, "font.family": "sans-serif", "font.weight": "normal",
        "font.size": tick, "axes.labelweight": "normal", "axes.titleweight": "normal",
        "axes.labelsize": label, "axes.linewidth": 1.5, "axes.edgecolor": "#2F2F2F",
        "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
        "ytick.color": "black", "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.size": 8, "ytick.major.size": 8, "xtick.major.width": 1.5,
        "ytick.major.width": 1.5, "xtick.labelsize": tick, "ytick.labelsize": tick,
        "legend.fontsize": legend, "legend.title_fontsize": legend, "legend.frameon": False,
        "axes.grid": False, "axes.axisbelow": True, "figure.facecolor": "white",
        "axes.facecolor": "white",
    }

    # ---- geometry, in inches ----------------------------------------------------
    # Two blocks side by side, A+B on the left and C+D on the right, each with one column
    # per divergence bin; the columns of A+B are narrower than those of C+D. Both blocks
    # share the same top (header and keys) and the same bottom edge of their plots.
    right_w = 6.8
    left_w = 6.5 * 2 / 3 - 0.3
    left_x0 = 1.95
    left_x1 = left_x0 + 2 * left_w + 1.1                  # right edge of the plots of A and B
    colorbar_x = left_x1 + 0.25                           # vertical colorbar right of the heatmaps
    right_x0 = colorbar_x + 0.22 + 1.45 + 0.5 + 2.45      # ticks and label, gap, margin of C and D
    column_w = {"left": left_w, "right": right_w}
    column_x = {"left": [left_x0, left_x0 + left_w + 1.1], "right": [right_x0, right_x0 + right_w + 1.1]}
    width = right_x0 + 2 * right_w + 1.1 + 0.3
    stacks = {
        "left": [("top", 0.2), ("header", 0.75), ("gapHA", 0.35), ("rowA", 4.65), ("gapAB", 1.75),
                 ("keyB", 1.1), ("rowB", 3.85), ("bottom", 1.75)],
        "right": [("top", 0.2), ("header", 0.75), ("keyC", 1.35), ("rowC", 4.90), ("gapCD", 0.55),
                  ("keyD", 1.2), ("rowD", 3.70), ("bottom", 1.75)],
    }
    height = sum(h for _, h in stacks["left"])
    assert abs(height - sum(h for _, h in stacks["right"])) < 1e-9
    sizes, bottom_of = {}, {}
    for stack in stacks.values():
        y = height
        for name, h in stack:
            y -= h
            sizes[name], bottom_of[name] = h, y
    top_of = {name: bottom_of[name] + sizes[name] for name in sizes}
    block_of = {"A": "left", "B": "left", "C": "right", "D": "right"}

    def fx(inches):
        return inches / width

    def fy(inches):
        return inches / height

    with plt.rc_context(style):
        fig = plt.figure(figsize=(width, height))

        def axes_at(column, row, **kwargs):
            block = block_of[row[-1]]
            return fig.add_axes([fx(column_x[block][column]), fy(bottom_of[row]), fx(column_w[block]),
                                 fy(sizes[row])], **kwargs)

        heatmap_axes = [axes_at(0, "rowA")]
        heatmap_axes.append(axes_at(1, "rowA", sharey=heatmap_axes[0]))
        histogram_axes = [axes_at(0, "rowB"), axes_at(1, "rowB")]
        ranking_axes = [axes_at(0, "rowC")]
        ranking_axes.append(axes_at(1, "rowC", sharex=ranking_axes[0], sharey=ranking_axes[0]))
        coverage_axes = [axes_at(0, "rowD", sharex=ranking_axes[0])]
        coverage_axes.append(axes_at(1, "rowD", sharex=ranking_axes[0], sharey=coverage_axes[0]))

        def centre_x(key):
            block = block_of[key[-1]]
            return fx((column_x[block][0] + column_x[block][1] + column_w[block]) / 2)

        # ---- divergence of each column, once, at the top of each block --------------
        for block in ("left", "right"):
            for column, divergence_bin in enumerate(plot_bins):
                x0, w = column_x[block][column], column_w[block]
                fig.text(fx(x0 + w / 2), fy(bottom_of["header"] + 0.3),
                         f"{divergence_bin.replace('-', dash).replace('%', percent)} divergence",
                         ha="center", va="bottom", fontsize=label)
                fig.add_artist(plt.Line2D([fx(x0), fx(x0 + w)], [fy(bottom_of["header"] + 0.18)] * 2,
                                          color="#2F2F2F", lw=1.5, transform=fig.transFigure))

        # ---- A: median energy penalty, scoring model on the rows -----------------
        for ax, divergence_bin in zip(heatmap_axes, plot_bins):
            penalty = cache[f"penalty__{divergence_bin}"].T          # [scorer, generator]
            image = ax.imshow(penalty, cmap="RdBu_r", vmin=-35, vmax=35, aspect="equal")
            for si in range(len(models)):
                for gi in range(len(models)):
                    value = penalty[si, gi]
                    ax.text(gi, si, f"{value:+.0f}", ha="center", va="center", fontsize=annotation,
                            color="white" if abs(value) > 18 else "black")
            ax.set_xticks(range(len(models)), models, rotation=30,
                          ha="right", rotation_mode="anchor")
            ax.set_yticks(range(len(models)), models)
            ax.tick_params(length=0, pad=8)
            for label_text, model in zip(ax.get_xticklabels(), models):
                label_text.set_color(COLORS[model])
            for label_text, model in zip(ax.get_yticklabels(), models):
                label_text.set_color(COLORS[model])
        heatmap_axes[1].tick_params(axis="y", labelleft=False)
        heatmap_axes[0].set_ylabel("Scoring model", labelpad=12)
        heatmap_box = heatmap_axes[0].get_position()
        fig.text(centre_x("A"), heatmap_box.y0 - fy(0.98), "Generating model", ha="center", va="top",
                 fontsize=label)
        # Every key above its panel: a centred title, then its content centred below it.
        def key_title(key, text):
            fig.text(centre_x(key), fy(top_of[key] - 0.05), text, ha="center", va="top", fontsize=legend)

        colorbar_ax = fig.add_axes([fx(colorbar_x), heatmap_box.y0, fx(0.22), heatmap_box.height])
        colorbar = fig.colorbar(image, cax=colorbar_ax, ticks=[-30, -15, 0, 15, 30])
        colorbar_ax.tick_params(direction="out", length=5, labelsize=tick)
        colorbar.set_label("Median energy penalty", labelpad=12)

        # ---- B: energies of the functional designs under the other model ---------
        for ax, divergence_bin in zip(histogram_axes, plot_bins):
            # Keys are energies__<generator>__<scorer>__<bin>. Each series is centred on
            # the median that the same scorer assigns to its own functional designs.
            scored_by_eaDCA = (cache[f"energies__meDCA__eaDCA__{divergence_bin}"]
                               - np.median(cache[f"energies__eaDCA__eaDCA__{divergence_bin}"]))
            scored_by_meDCA = (cache[f"energies__eaDCA__meDCA__{divergence_bin}"]
                               - np.median(cache[f"energies__meDCA__meDCA__{divergence_bin}"]))
            edges = np.linspace(min(scored_by_eaDCA.min(), scored_by_meDCA.min()) - 3,
                                max(scored_by_eaDCA.max(), scored_by_meDCA.max()) + 3, 32)
            for values, scorer, generator in [(scored_by_meDCA, "meDCA", "eaDCA"),
                                              (scored_by_eaDCA, "eaDCA", "meDCA")]:
                ax.hist(values, bins=edges, density=True, histtype="stepfilled",
                        color=COLORS[generator], alpha=0.78, edgecolor="none")
                ax.hist(values, bins=edges, density=True, histtype="step",
                        color=COLORS[generator], linewidth=2.4, zorder=3)
            ax.axvline(0, color="black", linestyle="--", linewidth=1.5)
            ax.grid(True, alpha=0.25, linestyle="--", linewidth=1)
            ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(6, steps=[1, 2, 5, 10]))
            ax.tick_params(axis="x", pad=10)
        histogram_axes[0].set_ylabel("Density", labelpad=12)
        fig.text(centre_x("B"), fy(bottom_of["rowB"] - 0.65),
                 "Energy under the scoring model,\nrelative to its own functional designs",
                 ha="center", va="top", fontsize=label)
        histogram_key = [
            matplotlib.patches.Patch(facecolor=COLORS[generator],
                                     label=f"{generator} functional designs, scored by {scorer}")
            for generator, scorer in (("eaDCA", "meDCA"), ("meDCA", "eaDCA"))
        ]
        fig.legend(handles=histogram_key, loc="center",
                   bbox_to_anchor=(centre_x("B"), fy(bottom_of["keyB"] + sizes["keyB"] / 2)),
                   borderaxespad=0, borderpad=0,
                   ncol=1, handlelength=1.4, handletextpad=0.5, labelspacing=0.25)

        # ---- C: ranks of the functional designs of the other models -------------
        plot_first_two_ranking_panels(ranking_axes, designs, marker_size=38)
        for ax in ranking_axes:
            ax.set_title("")
            ax.tick_params(axis="x", labelbottom=False)
        ranking_axes[1].tick_params(axis="y", labelleft=False, length=0)
        ranking_axes[0].set_ylabel("Scoring model", labelpad=12, fontsize=label)
        for label_text, model in zip(ranking_axes[0].get_yticklabels(), ORDER):
            label_text.set_color(COLORS[model])
            label_text.set_fontweight("normal")
        ranking_axes[0].tick_params(axis="y", length=0, pad=8)
        generators = [plt.Line2D([], [], ls="", marker="o", ms=14, color=COLORS[model], alpha=0.8,
                                 label=model) for model in ORDER]
        generators.append(plt.Line2D([], [], color="k", ls="", marker="|", ms=22, mew=3.0,
                                     label="median of each row"))
        key_title("keyC", "Functional designs generated by")
        fig.legend(handles=generators, loc="center", borderaxespad=0, borderpad=0,
                   bbox_to_anchor=(centre_x("C"), fy(top_of["keyC"] - 0.82)),
                   ncol=len(generators), handletextpad=0.3, columnspacing=1.6, handlelength=1.2)

        # ---- D: cumulative distribution of the same ranks, on the same x axis ----
        for ax, divergence_bin in zip(coverage_axes, plot_bins):
            plot_coverage_curves(ax, coverage, divergence_bin, log_x=False, include_nonfunctional=False)
            ax.grid(True, alpha=0.25, linestyle="--", linewidth=1)
            for x, text, align in [(0, arrows[0], "left"), (1, arrows[1], "right")]:
                ax.annotate(text, xy=(x, 0), xycoords="axes fraction", xytext=(0, -42),
                            textcoords="offset points", ha=align, va="top", fontsize=tick)
        coverage_axes[0].set_yticks(np.linspace(0, 1, 5), [f"{v}{percent}" for v in (0, 25, 50, 75, 100)])
        coverage_axes[1].tick_params(axis="y", labelleft=False)
        coverage_axes[0].set_xlim(-2, 102)
        coverage_axes[0].set_ylabel("Cumulative fraction\nof other models'\nfunctional designs",
                                    labelpad=12, linespacing=1.15)
        key_title("keyD", "Scoring model")
        scorers = [plt.Line2D([], [], color=COLORS[model], lw=3.4, label=model) for model in ORDER]
        fig.legend(handles=scorers, loc="center", borderaxespad=0, borderpad=0,
                   bbox_to_anchor=(centre_x("D"), fy(top_of["keyD"] - 0.82)),
                   ncol=len(scorers), handlelength=1.4, handletextpad=0.4, columnspacing=1.6)
        fig.text(centre_x("D"), fy(bottom_of["rowD"] - 1.05),
                 f"Energy rank among the scoring model's own samples ({percent})",
                 ha="center", va="top", fontsize=label)

        for ax in [*heatmap_axes, *histogram_axes, *ranking_axes, *coverage_axes]:
            ax.tick_params(labelsize=tick)
        ranking_axes[0].tick_params(axis="y", labelsize=tick + 3)
        fig.align_ylabels([heatmap_axes[0], histogram_axes[0]])
        fig.align_ylabels([ranking_axes[0], coverage_axes[0]])

        # ---- panel letters -----------------------------------------------------------
        letters = {"A": top_of["header"], "B": top_of["keyB"], "C": top_of["header"], "D": top_of["keyD"]}
        letter_x = {"left": 0.1, "right": right_x0 - 2.35}
        for text_label, y in letters.items():
            fig.text(fx(letter_x[block_of[text_label]]), fy(y), text_label, fontsize=letter,
                     fontweight="bold", ha="left", va="top")

        for extension in ("pdf", "png"):
            path = FIGURES_MAIN / f"fig04_cross_model_energy_penalty_extended{suffix}.{extension}"
            fig.savefig(path, dpi=300)
            print("Saved:", path)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot cross-model functional sequence ranks.")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--panel-a-only", action="store_true", help="Plot the first two panels using the saved design ranks.")
    subset.add_argument("--ranking-and-coverage", action="store_true", help="Combine the saved rank and coverage panels.")
    subset.add_argument("--ranking-and-coverage-shared-x", action="store_true", help="Use the same linear rank axis in both panels.")
    subset.add_argument("--ranking-and-coverage-with-own", action="store_true", help="Add own functional sequences to the shared-axis figure.")
    subset.add_argument("--figure04-extended", action="store_true",
                        help="Four-panel Fig. 4: panels A and B from cross_model_scoring.py, "
                             "plus the ranking and coverage panels as C and D.")
    parser.add_argument("--ab-scheme", choices=list(CLASSIFICATION_COLUMNS), default=None,
                        help="Classification of panels A and B of --figure04-extended "
                             "(default: the same as --classification). Use null-3sigma "
                             "with --classification natural-gmm to keep the published "
                             "panels A and B while C and D use the natural mixture.")
    parser.add_argument("--classification", choices=list(CLASSIFICATION_COLUMNS),
                        default=CLASSIFICATION_SCHEME,
                        help="Functional labels used by the ranking/coverage figures "
                             "(default: the scheme named by CM_CLASSIFICATION, "
                             "i.e. the published one unless it is set).")
    args = parser.parse_args()
    if args.panel_a_only:
        save_first_two_ranking_panels(pd.read_csv(OUT / "designs_accessibility.csv"))
        raise SystemExit
    if args.ranking_and_coverage or args.ranking_and_coverage_shared_x or args.ranking_and_coverage_with_own or args.figure04_extended:
        designs = pd.read_csv(OUT / "designs_accessibility.csv")
        coverage = pd.read_csv(OUT / "coverage_curves.csv")
        suffix, note = "", ""
        if args.classification != CLASSIFICATION_SCHEME:
            designs, coverage = relabel_designs(designs, coverage, args.classification)
        if args.classification != "null-3sigma":
            suffix = "_" + args.classification.replace("-", "_")
            note = ("Functional labels: Gaussian mixture model fitted on the natural CM sequences "
                    "(alternative to the null-mode 3\u03c3 criterion of the paper).")
            print("fraction functional per model / bin:")
            print(designs.groupby(["model", "bin"]).functional.mean().unstack().round(3).to_string())
        if args.figure04_extended:
            ab_scheme = args.ab_scheme or args.classification
            if ab_scheme != args.classification:
                note = (note + "\n" if note else "") + (
                    f"Panels A and B use the {ab_scheme} classification, "
                    f"panels C and D the {args.classification} one.")
            save_figure04_extended(designs, coverage, scheme=ab_scheme,
                                   classification_note=note, suffix=suffix)
        else:
            save_ranking_and_coverage(designs, coverage,
                                      shared_linear_x=args.ranking_and_coverage_shared_x or args.ranking_and_coverage_with_own,
                                      include_own=args.ranking_and_coverage_with_own, suffix=suffix,
                                      classification_note=note)
        raise SystemExit

# ====================================================== tested designs (functional + not)
three = next(EXPERIMENT_DIR / n for n in ["Sep2024_bmDCA_edDCA_eaDCA_CM_REdata.csv",
                                          "bmDCA_edDCA_eaDCA_CM_REdata.csv"]
             if (EXPERIMENT_DIR / n).is_file())
frames = []
for path, accepted in [(three, ["eaDCA", "bmDCA", "edDCA"]),
                       (EXPERIMENT_DIR / "meDCA_CM_REdata.csv", ["meDCA"])]:
    raw = pd.read_csv(path, keep_default_na=False, dtype=str)
    g = raw["Group"].str.split()
    f = pd.DataFrame({
        "sid": raw["Name"].str.split(r"\s*\|\s*DCAenergy", regex=True).str[0].str.strip(),
        "seq": raw["Sequence"], "model": g.str[0], "bin": g.str[1],
        "functional": raw[CLASSIFICATION_COLUMNS[CLASSIFICATION_SCHEME]].str.strip().eq("Functional")})
    frames.append(f[f["model"].isin(accepted)])
des = pd.concat(frames, ignore_index=True)
des = des[des["bin"].isin(BINS)].reset_index(drop=True)

X = one_hot(torch.as_tensor(encode_sequence(des["seq"].tolist(), tokens=tokens)),
            num_classes=len(tokens), dtype=torch.float64)
with torch.no_grad():
    for m in ORDER:
        p = load_params(str(MODEL_FILES[m]), tokens=tokens, device=torch.device("cpu"),
                        dtype=torch.float64)
        des[f"E_{m}"] = compute_energy(X, p).numpy()
print("tested designs per model / phenotype:")
print(des.groupby(["model", "functional"]).size().unstack(fill_value=0).to_string())

# ====================================================== q_S(A): rank inside S's own sample
cache = np.load(CACHE_DIR / "sample_energy_distance_cache.npz")
sample_sorted, n_bin = {}, {}
for m in ORDER:
    d = cache[f"div_{m}"]
    for b, (lo, hi) in BINS.items():
        sample_sorted[(m, b)] = np.sort(cache[f"E_{m}"][(d > lo) & (d <= hi)])
        n_bin[(m, b)] = len(sample_sorted[(m, b)])
print("\nbin-restricted sample sizes (out of 2,000,000 per model):")
print(pd.Series(n_bin).unstack().to_string())

for S in ORDER:
    q = np.empty(len(des))
    for b in BINS:
        msk = (des["bin"] == b).to_numpy()
        es = sample_sorted[(S, b)]
        q[msk] = np.searchsorted(es, des.loc[msk, f"E_{S}"].to_numpy(), "right") / len(es)
    des[f"q_{S}"] = q
des.drop(columns=["seq"]).to_csv(OUT / "designs_accessibility.csv", index=False)

QMIN = {b: 1.0 / min(n_bin[(m, b)] for m in ORDER) for b in BINS}   # finest resolvable q

# effective stringency of the published threshold max{q10, max tested design of S in b}
QEFF = {}
for S in ORDER:
    for b in BINS:
        es = sample_sorted[(S, b)]
        q10 = float(np.quantile(es, 0.10))
        mx = float(des[(des.model == S) & (des["bin"] == b)][f"E_{S}"].max())
        T = max(q10, mx)
        QEFF[(S, b)] = float(np.searchsorted(es, T, "right") / len(es))
print("\neffective stringency q_eff of  T = max{q10, max tested}  (decile = 0.10):")
print(pd.Series(QEFF).unstack().round(3).to_string())
pd.Series(QEFF).rename("q_eff").rename_axis(["scorer", "bin"]).reset_index().to_csv(
    OUT / "effective_stringency_maxtested.csv", index=False)

CRITERIA = {"decile": lambda S, b: Q0,
            "decile_or_maxtested": lambda S, b: QEFF[(S, b)]}


def acc(df, S, q0):
    return df[f"q_{S}"].to_numpy() <= q0


def acc_c(df, S, b, crit):
    return acc(df, S, CRITERIA[crit](S, b))


# ====================================================== 1. coverage curves (no free threshold)
def coverage_rows(pheno_mask, label):
    rows = []
    for b in BINS:
        sub = des[(des["bin"] == b) & pheno_mask]
        for S in ORDER:
            test = sub[sub.model != S]                 # leave-one-out: never its own designs
            if not len(test):
                continue
            for q0 in np.logspace(np.log10(QMIN[b]), 0, 80):
                rows.append({"pheno": label, "bin": b, "scorer": S, "q0": q0,
                             "coverage": float(np.mean(acc(test, S, q0))), "n_test": len(test)})
    return rows


cov = pd.DataFrame(coverage_rows(des.functional, "functional")
                   + coverage_rows(~des.functional, "non-functional"))
cov.to_csv(OUT / "coverage_curves.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(18.5, 7), sharey=True)
for ax, b in zip(axes, BINS):
    plot_coverage_curves(ax, cov, b)
    ax.set_title(f"divergence {b}", fontsize=22)
    ax.tick_params(labelsize=18)
axes[0].set_ylabel("fraction of those sequences\nthat fall inside the slice", fontsize=20)
axes[1].set_xlabel("top slice of its own 2,000,000 sequences that the model keeps, "
                   "in the same divergence bin", fontsize=20, labelpad=12)
h = [plt.Line2D([], [], color=COLORS[S], lw=3.4, label=S) for S in ORDER]
h += [plt.Line2D([], [], color="0.35", lw=3.4, label="functional"),
      plt.Line2D([], [], color="0.35", lw=2.2, ls=":", label="not functional")]
fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=6,
           frameon=False, fontsize=19)
fig.suptitle("How much of its own ranking each model must keep to include the sequences "
             "designed by the other three", fontsize=21, weight="bold", y=1.15)
fig.tight_layout(rect=(0, 0, 1, 0.99))
fig.savefig(PLOTS / "fig1_coverage_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ====================================================== 2. accessibility matrix R[G][S]
mat_rows = []
for crit in CRITERIA:
    for ph, m_ph in [("functional", des.functional), ("non-functional", ~des.functional)]:
        for b in BINS:
            sub = des[(des["bin"] == b) & m_ph]
            for G in ORDER:
                g = sub[sub.model == G]
                for S in ORDER:
                    mat_rows.append({"criterion": crit, "pheno": ph, "bin": b, "generating": G,
                                     "scoring": S, "n": len(g), "q0": CRITERIA[crit](S, b),
                                     "frac_accessible": float(np.mean(acc_c(g, S, b, crit)))
                                     if len(g) else np.nan})
mat = pd.DataFrame(mat_rows)
mat.to_csv(OUT / "accessibility_matrix.csv", index=False)

for crit in CRITERIA:
  mc_ = mat[mat.criterion == crit]
  fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.5))
  for r, ph in enumerate(["functional", "non-functional"]):
    for c, b in enumerate(BINS):
        M = (mc_[(mc_.pheno == ph) & (mc_.bin == b)]
             .pivot(index="generating", columns="scoring", values="frac_accessible")
             .reindex(index=ORDER, columns=ORDER))
        sns.heatmap(M, ax=axes[r, c], vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f",
                    cbar=(c == 2), annot_kws={"fontsize": 13},
                    cbar_kws={"label": "fraction accessible"} if c == 2 else None)
        axes[r, c].set_title(f"{ph} · {b}")
        axes[r, c].set_xlabel("model S: could it have produced them?")
        axes[r, c].set_ylabel("model G: whose designs")
  lab = (f"q$_0$ = {Q0} (true decile of the 2M sample)" if crit == "decile"
         else r"T = max{q$_{10}$, max tested design}, stringency differs per model")
  fig.suptitle(f"Fraction of G's designs that a campaign with S would shortlist  ·  {lab}",
               fontsize=17, weight="bold")
  fig.tight_layout(rect=(0, 0, 1, 0.96))
  fig.savefig(PLOTS / f"fig2_accessibility_matrix_{crit}.png", dpi=200)
  plt.close(fig)

# ====================================================== 3. pairwise asymmetry (McNemar)
mc = []
for crit in CRITERIA:
  for ph, m_ph in [("functional", des.functional), ("non-functional", ~des.functional)]:
    for b in BINS:
        sub = des[(des["bin"] == b) & m_ph]
        for i, A in enumerate(ORDER):
            for B in ORDER[i + 1:]:
                t = sub[~sub.model.isin([A, B])]   # neutral: designs of the other two models
                ra, rb = acc_c(t, A, b, crit), acc_c(t, B, b, crit)
                n10, n01 = int((ra & ~rb).sum()), int((~ra & rb).sum())
                pv = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan
                mc.append({"criterion": crit, "pheno": ph, "bin": b, "model_A": A, "model_B": B, "n_test": len(t),
                           "acc_A": int(ra.sum()), "acc_B": int(rb.sum()),
                           "only_A": n10, "only_B": n01, "p_mcnemar": pv})
mcn = pd.DataFrame(mc)
mcn.to_csv(OUT / "mcnemar_asymmetry.csv", index=False)

# ====================================================== 4. designs exclusive to one model
exc_rows, excl_designs = [], []
for crit in CRITERIA:
  for ph, m_ph in [("functional", des.functional), ("non-functional", ~des.functional)]:
    for b in BINS:
        sub = des[(des["bin"] == b) & m_ph]
        for G in ORDER:
            g = sub[sub.model == G]
            if not len(g):
                continue
            others = [S for S in ORDER if S != G]
            only = g[acc_c(g, G, b, crit)
                     & np.all([~acc_c(g, S, b, crit) for S in others], axis=0)]
            exc_rows.append({"criterion": crit, "pheno": ph, "bin": b, "generating": G,
                             "n": len(g), "n_exclusive": len(only),
                             "frac_exclusive": len(only) / len(g)})
            if ph == "functional" and len(only):
                excl_designs.append(only.assign(exclusive_to=G, criterion=crit))
exc = pd.DataFrame(exc_rows)
exc.to_csv(OUT / "exclusivity_summary.csv", index=False)
if excl_designs:
    excl = pd.concat(excl_designs, ignore_index=True)
    cols = (["criterion", "sid", "model", "bin", "exclusive_to"] + [f"E_{m}" for m in ORDER]
            + [f"q_{m}" for m in ORDER] + ["seq"])
    excl[cols].to_csv(OUT / "exclusive_functional_designs.csv", index=False)
    print("\nfunctional designs accessible ONLY to the model that made them:")
    print(excl.groupby(["criterion", "exclusive_to"]).size().to_string())

for crit in CRITERIA:
  fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4), sharey=True)
  w = 0.38
  for ax, b in zip(axes, BINS):
    e = exc[(exc.bin == b) & (exc.criterion == crit)]
    x = np.arange(4)
    for k, (ph, al) in enumerate([("functional", 1.0), ("non-functional", 0.45)]):
        sel = {g: float(v) for g, v in
               e[e.pheno == ph].set_index("generating")["frac_exclusive"].items()}
        ax.bar(x + (k - 0.5) * w, [sel.get(G, np.nan) for G in ORDER], w,
               color=[COLORS[G] for G in ORDER], alpha=al,
               edgecolor="k" if k == 0 else "none", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(ORDER)
    ax.set_title(f"divergence {b}"); ax.grid(axis="y", alpha=0.25)
  axes[0].set_ylabel("fraction of its own designs\nNO other model could shortlist")
  fig.suptitle(f"Designs exclusive to the model that made them  ·  {crit}  "
               "(solid = functional, pale = non-functional control)",
               fontsize=16, weight="bold")
  fig.tight_layout(rect=(0, 0, 1, 0.93))
  fig.savefig(PLOTS / f"fig3_exclusive_designs_{crit}.png", dpi=200)
  plt.close(fig)

# ============================== 4b. simplified ranking view: where do the OTHER models'
# functional designs land in the ranking of each scoring model?
PHENO = [("functional", des.functional, 1.0), ("non-functional", ~des.functional, 0.38)]
rng_j = np.random.default_rng(0)

fig = plt.figure(figsize=(18, 13.5))
outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.45,
                         left=0.11, right=0.985, top=0.855, bottom=0.115)
gA = outer[0].subgridspec(1, 3, wspace=0.07)
gB = outer[1].subgridspec(1, 3, wspace=0.07)
axes = np.empty((2, 3), dtype=object)
for c in range(3):
    axes[0, c] = fig.add_subplot(gA[0, c])
    axes[1, c] = fig.add_subplot(gB[0, c], sharex=axes[0, 0])
    if c:
        axes[0, c].sharey(axes[0, 0]); axes[1, c].sharey(axes[1, 0])
    axes[0, c].sharex(axes[0, 0])

for c, b in enumerate(BINS):
    # ---- A: one lane per foreign model, functional designs only
    plot_functional_ranks(axes[0, c], des, b, rng_j)

    # ---- B: the three foreign models pooled; mean, median and IQR
    ax = axes[1, c]
    for i, S in enumerate(ORDER):
        for k, (ph, m_ph, al) in enumerate(PHENO):
            d = des[(des["bin"] == b) & m_ph & (des.model != S)]
            v = 100 * d[f"q_{S}"].to_numpy()
            if len(v) < 5:
                continue
            y = i + (-0.17 if k == 0 else 0.17)
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [y, y], color=COLORS[S], lw=15, alpha=al, zorder=2,
                    solid_capstyle="butt")
            ax.plot([med] * 2, [y - 0.125, y + 0.125], color="k", lw=3.2, zorder=4)
            ax.plot([v.mean()], [y], "o", ms=11, mfc="w", mec="k", mew=2.2, zorder=5)

for ax in axes.flat:
    ax.set_xlim(-2, 102)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_ylim(3.6, -0.6)
    ax.tick_params(labelsize=17)
    for i in range(3):
        ax.axhline(i + 0.5, color="0.85", lw=0.9)
for r in (0, 1):
    for c in (1, 2):
        axes[r, c].tick_params(labelleft=False)
    axes[r, 0].set_yticks(range(4))
    axes[r, 0].set_yticklabels(ORDER, fontsize=20, weight="bold")
    for t, S in zip(axes[r, 0].get_yticklabels(), ORDER):
        t.set_color(COLORS[S])
    axes[r, 0].annotate("A" if r == 0 else "B", xy=(-0.33, 1.02), xycoords="axes fraction",
                        fontsize=34, weight="bold", va="bottom", ha="left")
for c in range(3):
    axes[0, c].tick_params(labelbottom=False)
axes[0, 0].set_ylabel("model doing the ranking", fontsize=20)
axes[1, 0].set_ylabel("model doing the ranking", fontsize=20)
axes[0, 1].set_xlabel("one dot = one functional sequence, coloured by the model that designed it",
                      fontsize=18, labelpad=14)
axes[1, 1].set_xlabel("the three foreign models pooled", fontsize=18, labelpad=14)
fig.supxlabel("rank of the sequence among the 2,000,000 sequences sampled from the ranking "
              "model, in the same divergence bin  (%)\n"
              "0% = the most probable for that model,   100% = the least probable",
              fontsize=19, y=0.004)
# legend of panel A, just under the title
hA = [plt.Line2D([], [], ls="", marker="o", ms=13, color=COLORS[G],
                 label=f"designed by {G}") for G in ORDER]
hA += [plt.Line2D([], [], color="k", lw=2.8, label="median")]
fig.legend(handles=hA, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=5,
           frameon=False, fontsize=18)

# legend of panel B, immediately above panel B
hB = [matplotlib.patches.Patch(facecolor="0.45", label="functional"),
      matplotlib.patches.Patch(facecolor="0.45", alpha=0.38, label="not functional"),
      matplotlib.patches.Patch(facecolor="0.45", label="bar = 25-75%"),
      plt.Line2D([], [], color="k", lw=3.2, label="median"),
      plt.Line2D([], [], ls="", marker="o", ms=11, mfc="w", mec="k", mew=2.2, label="mean")]
fig.legend(handles=hB, loc="lower center",
           bbox_to_anchor=(0.5, axes[1, 0].get_position().y1 + 0.015), ncol=5,
           frameon=False, fontsize=18)
fig.suptitle("Where the sequences designed by one model fall in the ranking of another",
             fontsize=25, weight="bold", y=0.995)
fig.savefig(PLOTS / "fig4_ranking_of_other_models.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ============================== 4c. natural sequences, own designs, everything together
from matplotlib.colors import to_rgba

# --- natural sequences tested in the same experiment ---------------------------------
nat_frames = []
for path in [three, EXPERIMENT_DIR / "meDCA_CM_REdata.csv"]:
    raw = pd.read_csv(path, keep_default_na=False, dtype=str)
    r = raw[raw["Group"].str.startswith("Natural")]
    nat_frames.append(pd.DataFrame({
        "seq": r["Sequence"],
        "functional": r[CLASSIFICATION_COLUMNS[CLASSIFICATION_SCHEME]].str.strip().eq("Functional")}))
nat = pd.concat(nat_frames, ignore_index=True)
agree = nat.groupby("seq").functional.nunique()
dropped = set(agree[agree > 1].index)
nat = nat[~nat.seq.isin(dropped)].drop_duplicates("seq").reset_index(drop=True)
print(f"\nnatural sequences: {len(nat)} kept "
      f"({int(nat.functional.sum())} functional), {len(dropped)} dropped for disagreeing "
      "between the two experiments")

Xn = one_hot(torch.as_tensor(encode_sequence(nat["seq"].tolist(), tokens=tokens)),
             num_classes=len(tokens), dtype=torch.float64)
with torch.no_grad():
    for m in ORDER:
        p = load_params(str(MODEL_FILES[m]), tokens=tokens, device=torch.device("cpu"),
                        dtype=torch.float64)
        nat[f"E_{m}"] = compute_energy(Xn, p).numpy()
# natural sequences sit at divergence 0, which no model sample reaches (the closest sample
# sequence is at 7-16%), so they are ranked against the WHOLE 2M sample of each model.
for m in ORDER:
    es = np.sort(cache[f"E_{m}"])
    nat[f"q_{m}"] = np.searchsorted(es, nat[f"E_{m}"].to_numpy(), "right") / len(es)
nat.drop(columns=["seq"]).to_csv(OUT / "natural_sequences_ranking.csv", index=False)


def _lighten(c, f=0.55):
    r, g, b = matplotlib.colors.to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def _dots(ax, y0, v, color, filled, rng):
    y = y0 + rng.uniform(-0.05, 0.05, len(v))
    if filled:
        ax.scatter(v, y, s=22, color=color, alpha=0.65, edgecolor="none", zorder=2)
    else:
        ax.scatter(v, y, s=22, facecolor="none", edgecolor=color, linewidths=1.2,
                   alpha=0.85, zorder=2)
    ax.plot([np.median(v)] * 2, [y0 - 0.10, y0 + 0.10], color="k", lw=2.6, zorder=3)


def _stick(ax, y, v, color, al, own, h=0.14):
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.barh(y, q3 - q1, left=q1, height=h, color=to_rgba(color, al),
            edgecolor="k" if own else "none", linewidth=1.6, zorder=2)
    ax.plot([med] * 2, [y - h * 0.9, y + h * 0.9], color="k", lw=3.0, zorder=4)
    ax.plot([v.mean()], [y], "o", ms=10, mfc="w", mec="k", mew=2.0, zorder=5)


def ranking_figure(fname, title, cols, with_own, with_nat, shade_own=False):
    """cols: list of (kind, label); kind is a divergence bin or 'natural'."""
    rng = np.random.default_rng(0)
    nc = len(cols)
    fig = plt.figure(figsize=(5.6 * nc + 1.4, 13.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1], hspace=0.50,
                             left=0.085 if nc > 1 else 0.24, right=0.995,
                             top=0.845, bottom=0.145 if with_nat and nc > 1 else 0.135)
    gA = outer[0].subgridspec(1, nc, wspace=0.07)
    gB = outer[1].subgridspec(1, nc, wspace=0.07)
    ax = np.empty((2, nc), dtype=object)
    for c in range(nc):
        ax[0, c] = fig.add_subplot(gA[0, c])
        ax[1, c] = fig.add_subplot(gB[0, c], sharex=ax[0, 0])
        ax[0, c].sharex(ax[0, 0])
        if c:
            ax[0, c].sharey(ax[0, 0]); ax[1, c].sharey(ax[1, 0])

    for c, (kind, lab) in enumerate(cols):
        for i, S in enumerate(ORDER):
            if shade_own and kind != "natural" and i == 0:
                # the designs were picked from the top 10% of their own model's ranking
                for r in (0, 1):
                    ax[r, c].axvspan(-5, 100 * Q0, facecolor="0.90", edgecolor="none",
                                     zorder=0)
                    ax[r, c].axvline(100 * Q0, color="0.45", ls="--", lw=1.8, zorder=1)
            if kind == "natural":
                dark, light = (("0.15", "0.68") if nc > 1
                               else (COLORS[S], _lighten(COLORS[S])))
                for k, (fl, col) in enumerate([(True, dark), (False, light)]):
                    v = 100 * nat.loc[nat.functional == fl, f"q_{S}"].to_numpy()
                    _dots(ax[0, c], i + (-0.16 if k == 0 else 0.16), v, col, True, rng)
                    _stick(ax[1, c], i + (-0.17 if k == 0 else 0.17), v, col, 1.0, False)
                continue
            # --- designs
            lanes = [g for g in ORDER if g != S]
            if with_own:
                lanes = [S] + lanes
            off = np.linspace(-0.30, 0.30, len(lanes))
            for k, G in enumerate(lanes):
                d = des[(des["bin"] == kind) & des.functional & (des.model == G)]
                if len(d):
                    _dots(ax[0, c], i + off[k], 100 * d[f"q_{S}"].to_numpy(), COLORS[G],
                          True, rng)
            groups = ([("own", des.model == S)] if with_own else []) + \
                     [("foreign", des.model != S)]
            ys = np.linspace(-0.27, 0.27, 2 * len(groups))
            for gi, (gname, gmask) in enumerate(groups):
                for k, (ph, m_ph, al) in enumerate(PHENO):
                    d = des[(des["bin"] == kind) & m_ph & gmask]
                    v = 100 * d[f"q_{S}"].to_numpy()
                    if len(v) >= 5:
                        _stick(ax[1, c], i + ys[2 * gi + k], v, COLORS[S], al,
                               gname == "own")
        ax[0, c].set_title(lab, fontsize=21)

    for a in ax.flat:
        a.set_xlim(-2, 102)
        a.set_xticks([0, 25, 50, 75, 100])
        a.set_ylim(3.6, -0.6)
        a.tick_params(labelsize=17)
        for i in range(3):
            a.axhline(i + 0.5, color="0.85", lw=0.9)
    for r in (0, 1):
        for c in range(1, nc):
            ax[r, c].tick_params(labelleft=False)
        ax[r, 0].set_yticks(range(4))
        ax[r, 0].set_yticklabels(ORDER, fontsize=20, weight="bold")
        for t, S in zip(ax[r, 0].get_yticklabels(), ORDER):
            t.set_color(COLORS[S])
        ax[r, 0].set_ylabel("model doing the ranking", fontsize=19)
        ax[r, 0].annotate("A" if r == 0 else "B", xy=(-0.33 if nc > 1 else -0.52, 1.02),
                          xycoords="axes fraction", fontsize=34, weight="bold",
                          va="bottom", ha="left")
    for c in range(nc):
        ax[0, c].tick_params(labelbottom=False)
    mid = nc // 2
    a_desc = ("one dot = one sequence, functional or not" if with_nat and nc == 1 else
              "one dot = one sequence; designs: functional only, natural: both"
              if with_nat else "one dot = one FUNCTIONAL sequence")
    b_desc = "sequences pooled, functional AND not functional"
    for r, what in [(0, a_desc), (1, b_desc)]:
        ax[r, mid].set_xlabel(f"rank of the sequence  (%)       {what}", fontsize=19,
                              labelpad=12)
    scope = ("designs are ranked inside their own divergence bin, natural sequences against "
             "the whole sample" if with_nat and nc > 1 else
             "ranked against the whole sample" if with_nat else
             "ranked inside the same divergence bin")
    fig.text(0.5, 0.008, "Rank among the 2,000,000 sequences sampled from the ranking model; "
             + scope + ".\n0% = the most probable sequence for that model,   "
             "100% = the least probable.",
             ha="center", va="bottom", fontsize=16, color="0.3")

    hA = [plt.Line2D([], [], ls="", marker="o", ms=13, color=COLORS[G],
                     label=f"designed by {G}") for G in ORDER] if not with_nat or nc > 1 else []
    if with_nat and nc == 1:
        hA = [plt.Line2D([], [], ls="", marker="o", ms=13, color="0.25", label="functional"),
              plt.Line2D([], [], ls="", marker="o", ms=13, color="0.72",
                         label="not functional")]
    if with_nat and nc > 1:
        hA += [plt.Line2D([], [], ls="", marker="o", ms=13, color="0.15",
                          label="natural, functional"),
               plt.Line2D([], [], ls="", marker="o", ms=13, color="0.68",
                          label="natural, not functional")]
    hA += [plt.Line2D([], [], color="k", lw=2.8, label="median")]
    if shade_own:
        hA += [matplotlib.patches.Patch(facecolor="0.90", edgecolor="0.45", ls="--", lw=1.8,
                                        label="top 10%: the region the tested designs "
                                              "were picked from")]
    fig.legend(handles=hA, loc="upper center", bbox_to_anchor=(0.5, 0.955),
               ncol=(len(hA) + 1) // 2, frameon=False, fontsize=18)

    hB = [matplotlib.patches.Patch(facecolor="0.45", label="functional"),
          matplotlib.patches.Patch(facecolor=to_rgba("0.45", 0.38), label="not functional"),
          matplotlib.patches.Patch(facecolor="0.45", label="bar = 25-75%"),
          plt.Line2D([], [], color="k", lw=3.0, label="median"),
          plt.Line2D([], [], ls="", marker="o", ms=10, mfc="w", mec="k", mew=2.0,
                     label="mean")]
    if with_own:
        hB = [matplotlib.patches.Patch(facecolor="0.45", edgecolor="k", lw=1.6,
                                       label="its own designs"),
              matplotlib.patches.Patch(facecolor="0.45", label="the other models")] + hB[:1] + hB[1:]
    if shade_own:
        hB += [matplotlib.patches.Patch(facecolor="0.90", edgecolor="0.45", ls="--", lw=1.8,
                                        label="top 10%: the region the tested designs "
                                              "were picked from")]
    fig.legend(handles=hB, loc="lower center",
               bbox_to_anchor=(0.5, ax[1, 0].get_position().y1 + 0.012),
               ncol=(len(hB) + 1) // 2, frameon=False, fontsize=18)
    fig.suptitle(title, fontsize=25, weight="bold", y=0.995)
    fig.savefig(PLOTS / fname, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("saved", PLOTS / fname)


ranking_figure("fig5_ranking_of_natural_sequences.png",
               "Where the natural sequences tested in the experiment fall in each ranking",
               [("natural", "natural sequences\n(whole sample, no divergence bin)")],
               with_own=False, with_nat=True)
ranking_figure("fig6_ranking_including_own.png",
               "Where the designed sequences fall in each ranking, own designs included",
               [(b, f"divergence {b}") for b in BINS], with_own=True, with_nat=False)
ranking_figure("fig8_ranking_with_tested_region.png",
               "Where the sequences designed by the other three fall in each ranking",
               [(b, f"divergence {b}") for b in BINS], with_own=False, with_nat=False,
               shade_own=True)
ranking_figure("fig7_ranking_everything.png",
               "Where every tested sequence falls in each ranking",
               [(b, f"divergence {b}") for b in BINS]
               + [("natural", "natural\n(whole sample)")], with_own=True, with_nat=True)

# ============================== 5. is the EXTRA space meDCA reaches still functional?
# For every model: split its own tested designs into those only it could shortlist and
# those another model could shortlist too, and compare the measured functional rate.
rate_rows = []
for crit in CRITERIA:
  for b in BINS:
    sub = des[des["bin"] == b]
    for G in ORDER:
        g = sub[sub.model == G]
        if not len(g):
            continue
        others = [S for S in ORDER if S != G]
        is_exc = (acc_c(g, G, b, crit)
                  & np.all([~acc_c(g, S, b, crit) for S in others], axis=0))
        for lab, m in [("exclusive to it", is_exc), ("shared with others", ~is_exc)]:
            sel = g[m]
            rate_rows.append({"criterion": crit, "bin": b, "model": G, "group": lab,
                              "n_tested": len(sel),
                              "n_functional": int(sel.functional.sum()),
                              "functional_rate": float(sel.functional.mean()) if len(sel) else np.nan})
rates = pd.DataFrame(rate_rows)
rates.to_csv(OUT / "functional_rate_exclusive_vs_shared.csv", index=False)

# ====================================================== console summary
for crit in CRITERIA:
  print(f"\n=== fraction of G's FUNCTIONAL designs accessible to S  ·  criterion: {crit} ===")
  for b in BINS:
    M = (mat[(mat.criterion == crit) & (mat.pheno == "functional") & (mat.bin == b)]
         .pivot(index="generating", columns="scoring", values="frac_accessible")
         .reindex(index=ORDER, columns=ORDER))
    print(f"\n{b}   (rows = whose designs, columns = which model could produce them)")
    print(M.round(2).to_string())
print("\n=== designs exclusive to their own model (fraction) ===")
print(exc.pivot_table(index=["bin", "generating"], columns=["criterion", "pheno"],
                      values="frac_exclusive").round(3).to_string())
print("\n=== pairwise asymmetry, FUNCTIONAL designs of the two uninvolved models ===")
print(mcn[mcn.pheno == "functional"][["criterion", "bin", "model_A", "model_B", "n_test",
                                      "acc_A", "acc_B", "only_A", "only_B",
                                      "p_mcnemar"]].round(4).to_string(index=False))
print("\n=== measured functional rate: designs only this model could shortlist, vs the rest ===")
print(rates.pivot_table(index=["bin", "model"], columns=["criterion", "group"],
                        values="functional_rate").round(3).to_string())
print("\n=== overall functional rate of the tested library, per model ===")
print(des.groupby("model").functional.agg(["size", "sum", "mean"]).round(3).to_string())
print(f"\nwrote everything to {OUT}")
