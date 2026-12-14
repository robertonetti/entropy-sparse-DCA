#!/usr/bin/env python3
"""
Functional classification of the experimentally tested variants.

Every analysis of the paper that counts functional designs goes through this module,
so that the classification can be changed in one place and the whole package follows.
Which scheme is active is decided by the environment variable CM_CLASSIFICATION; the
default is the published one. paths.py reads the same variable and redirects the
figures and the results of a variant run into their own subtree.

The three schemes
-----------------
The in vivo relative enrichment (RE) of every variant is measured once; what changes
between schemes is where the zero of the normalization sits and which variants are
called functional.

null-3sigma (published)
    Normalization: RE = 0 at the mean of the low-RE mode of the whole experimental
    ensemble (all libraries tested alongside this one), RE = 1 at the E. coli wild
    type. Classification: functional if RE > mu_0 + 3 sigma_0, with mu_0 and sigma_0
    the mean and the standard deviation of that same global low-RE mode.
    This is the column "Null Mode 3Sigma Classification" of the released CSVs.

natural-gmm
    Normalization: unchanged, still the global low-RE mode.
    Classification: a two-component Gaussian mixture is fitted to the RE values of the
    natural CM sequences alone, which are present in every experiment; a variant is
    functional when its posterior probability of belonging to the high-RE mode exceeds
    that of the low-RE mode. This is the column "Natural Gaussian Mixture Model
    Classification" of the released CSVs, and this module recomputes it from the raw
    RE values rather than reading it: the two agree on every row of both files.

natural-gmm-renorm
    Classification: identical to natural-gmm, by construction.
    Normalization: RE = 0 at the mean of the low-RE mode *of the natural sequences*,
    the same mode the classifier uses, instead of the ensemble-wide mode. This is the
    most self-contained scheme, since it depends on nothing but the sequences released
    with this paper. It shifts the normalized RE values slightly, so it changes the x
    axis of Fig. S1, but no functional label.

Why the schemes exist
---------------------
The published normalization and classification were determined together with other CM
libraries tested in the same experimental ensemble, so reproducing them requires data
that is not part of this paper. The two natural-GMM schemes depend only on the natural
CM sequences included in every experiment. None of them changes any conclusion of the
paper; they change the functional counts by a few variants.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from paths import ARTICLE_SCHEME, CLASSIFICATION_SCHEME, EXPERIMENT_DIR, PUBLISHED_SCHEME

SCHEMES = ("null-3sigma", "natural-gmm", "natural-gmm-renorm")

SCHEME_LABELS = {
    "null-3sigma": "Null-mode 3-sigma classification (published)",
    "natural-gmm": "Natural Gaussian mixture classification",
    "natural-gmm-renorm": "Natural Gaussian mixture normalization and classification",
}

if CLASSIFICATION_SCHEME not in SCHEMES:
    raise ValueError(f"CM_CLASSIFICATION={CLASSIFICATION_SCHEME!r} is not one of {SCHEMES}")

MODELS = ["eaDCA", "bmDCA", "edDCA", "meDCA"]
BINS = ["20-25%", "40-45%", "60-65%"]

# The released RE tables. The first holds the three models tested together, the second
# the meDCA library; each also contains the natural CM sequences and a standard curve.
THREE_MODEL_CSV = next((EXPERIMENT_DIR / name for name in
                        ("Sep2024_bmDCA_edDCA_eaDCA_CM_REdata.csv",
                         "bmDCA_edDCA_eaDCA_CM_REdata.csv")
                        if (EXPERIMENT_DIR / name).is_file()), None)
MEDCA_CSV = EXPERIMENT_DIR / "meDCA_CM_REdata.csv"

RAW_RE_COLUMN = "M9c R.E."
NORM_RE_COLUMN = "M9c Norm R.E."
PUBLISHED_LABEL_COLUMN = "Null Mode 3Sigma Classification"
NATURAL_GMM_LABEL_COLUMN = "Natural Gaussian Mixture Model Classification"

# Seed of the Gaussian mixture. With this seed the refitted natural mixture reproduces
# the released "Natural Gaussian Mixture Model Classification" column exactly; the fit
# is checked against that column every time, so a change of library version is caught.
GMM_SEED = 0


def _published_zero_point(table):
    """The RE value that the published normalization maps to zero.

    The released columns satisfy Norm RE = 1 + RE / scale exactly, so the zero point
    (the mean of the ensemble-wide low-RE mode) is -scale, and it is recovered here
    from the two columns rather than hard-coded.
    """
    raw = pd.to_numeric(table[RAW_RE_COLUMN], errors="coerce")
    norm = pd.to_numeric(table[NORM_RE_COLUMN], errors="coerce")
    usable = raw.notna() & norm.notna()
    slope, intercept = np.polyfit(raw[usable], norm[usable], 1)
    residual = np.abs(np.polyval([slope, intercept], raw[usable]) - norm[usable]).max()
    if residual > 1e-9:
        raise RuntimeError("the published normalization is not affine in the raw RE "
                           f"(residual {residual:.2e})")
    return -intercept / slope


def _natural_low_mode(table):
    """Fit the two-component mixture on the natural CM sequences of one experiment.

    Returns the fitted mixture, the index of its low-RE component and the mean of that
    component, which is the zero point of the natural-GMM normalization.
    """
    raw = pd.to_numeric(table[RAW_RE_COLUMN], errors="coerce")
    natural = table["Group"].astype(str).str.strip().eq("Natural CM") & raw.notna()
    mixture = GaussianMixture(n_components=2, random_state=GMM_SEED)
    mixture.fit(raw[natural].to_numpy().reshape(-1, 1))
    low = int(np.argmin(mixture.means_.ravel()))
    return mixture, low, float(mixture.means_.ravel()[low])


def _natural_gmm_labels(table):
    """Functional labels under the natural Gaussian mixture, checked against the CSV."""
    raw = pd.to_numeric(table[RAW_RE_COLUMN], errors="coerce")
    mixture, low, _ = _natural_low_mode(table)

    posterior = mixture.predict_proba(raw.fillna(0.0).to_numpy().reshape(-1, 1))
    functional = pd.Series(posterior[:, 1 - low] > posterior[:, low], index=table.index)
    functional[raw.isna()] = False

    released = table[NATURAL_GMM_LABEL_COLUMN].astype(str).str.strip().eq("Functional")
    measured = raw.notna()
    mismatches = int((functional[measured] != released[measured]).sum())
    if mismatches:
        raise RuntimeError(f"the refitted natural mixture disagrees with "
                           f"{NATURAL_GMM_LABEL_COLUMN} on {mismatches} variants")
    return functional


def _apply_scheme(table, scheme):
    """Add the normalized RE and the functional label of one scheme to a RE table."""
    raw = pd.to_numeric(table[RAW_RE_COLUMN], errors="coerce")

    if scheme == "null-3sigma":
        normalized = pd.to_numeric(table[NORM_RE_COLUMN], errors="coerce")
        functional = table[PUBLISHED_LABEL_COLUMN].astype(str).str.strip().eq("Functional")
    elif scheme == "natural-gmm":
        normalized = pd.to_numeric(table[NORM_RE_COLUMN], errors="coerce")
        functional = _natural_gmm_labels(table)
    elif scheme == "natural-gmm-renorm":
        # Same wild-type reference (raw RE = 0 maps to 1), new zero point.
        _, _, zero_point = _natural_low_mode(table)
        normalized = (raw - zero_point) / (0.0 - zero_point)
        functional = _natural_gmm_labels(table)
    else:                                            # pragma: no cover - guarded above
        raise ValueError(scheme)

    return normalized, functional


@lru_cache(maxsize=None)
def load_designs(scheme=None):
    """The tested artificial designs, with the normalized RE and label of one scheme.

    Natural sequences and the standard curve are dropped: only the designed variants
    of the four models, in the three divergence bins, are returned. The row order of
    the released CSVs is preserved, so the result can be joined with energies computed
    elsewhere in the package.
    """
    scheme = scheme or CLASSIFICATION_SCHEME
    if THREE_MODEL_CSV is None or not MEDCA_CSV.is_file():
        raise FileNotFoundError(f"missing experimental CSVs in {EXPERIMENT_DIR}")

    frames = []
    for path, accepted in ((THREE_MODEL_CSV, MODELS[:3]), (MEDCA_CSV, ["meDCA"])):
        table = pd.read_csv(path)
        normalized, functional = _apply_scheme(table, scheme)

        group = table["Group"].astype(str).str.strip()
        model = group.str.split().str[0]
        bin_label = group.str.split().str[-1]
        keep = model.isin(accepted) & bin_label.isin(BINS)

        frames.append(pd.DataFrame({
            "name": table["Name"],
            "seq": table["Sequence"],
            "model": model,
            "bin": bin_label,
            "raw_re": pd.to_numeric(table[RAW_RE_COLUMN], errors="coerce"),
            "re": normalized,
            "functional": functional,
        })[keep])

    designs = pd.concat(frames, ignore_index=True)
    designs["model"] = pd.Categorical(designs["model"], categories=MODELS, ordered=True)
    designs["bin"] = pd.Categorical(designs["bin"], categories=BINS, ordered=True)
    return designs


def decision_thresholds(scheme=None):
    """The normalized RE at which each experiment's classifier switches, per model.

    Every scheme separates the tested designs cleanly, so the boundary is bracketed by
    the highest non-functional and the lowest functional value of the experiment a
    model was tested in; the midpoint of that bracket is returned. The two experiments
    do not share a threshold, which is why one guide line cannot be right for all four
    models of Fig. S1.
    """
    scheme = scheme or CLASSIFICATION_SCHEME
    thresholds = {}
    for path, accepted in ((THREE_MODEL_CSV, MODELS[:3]), (MEDCA_CSV, ["meDCA"])):
        table = pd.read_csv(path)
        normalized, functional = _apply_scheme(table, scheme)
        measured = normalized.notna()

        highest_nonfunctional = normalized[measured & ~functional].max()
        lowest_functional = normalized[measured & functional].min()
        if not lowest_functional > highest_nonfunctional:
            raise RuntimeError(f"{path.name}: the labels of {scheme} are not separable "
                               "in the normalized RE")
        for model in accepted:
            thresholds[model] = float((highest_nonfunctional + lowest_functional) / 2)
    return thresholds


def wilson_interval(successes, total, z=1.959963984540054):
    """Wilson score interval for a binomial proportion, as used in Table 2."""
    if total == 0:
        return float("nan"), float("nan")
    proportion = successes / total
    denominator = 1 + z ** 2 / total
    centre = (proportion + z ** 2 / (2 * total)) / denominator
    half_width = (z / denominator) * np.sqrt(
        proportion * (1 - proportion) / total + z ** 2 / (4 * total ** 2))
    return max(0.0, centre - half_width), min(1.0, centre + half_width)


def functional_rate_table(scheme=None):
    """Table 2: functional rate per model and divergence bin, with Wilson intervals."""
    designs = load_designs(scheme)
    rows = []
    for model in MODELS:
        for bin_label in BINS:
            subset = designs[designs["model"].eq(model) & designs["bin"].eq(bin_label)]
            successes = int(subset["functional"].sum())
            total = int(len(subset))
            low, high = wilson_interval(successes, total)
            rows.append({"model": model, "bin": bin_label, "tested": total,
                         "functional": successes,
                         "rate": successes / total if total else float("nan"),
                         "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def natural_rate_table(scheme=None):
    """Functional rate of the natural Chorismate Mutase sequences, per experiment.

    The two experiments carried their own panel of natural sequences, 1057 in the one
    that tested eaDCA, bmDCA and edDCA and 1148 in the one that tested meDCA. They are
    the benchmark the designed variants are measured against: whatever fraction of
    natural enzymes the assay scores as functional is the ceiling a generative model
    could hope to reach.

    Each experiment is classified on its own, as everywhere else in this module, and a
    pooled row is appended. Under the natural-GMM schemes the mixture is fitted on
    exactly these sequences, so the per-experiment rates are close by construction.
    """
    rows = []
    sources = ((THREE_MODEL_CSV, "eaDCA / bmDCA / edDCA"), (MEDCA_CSV, "meDCA"))
    successes_total = tested_total = 0

    for path, experiment in sources:
        table = pd.read_csv(path)
        _, functional = _apply_scheme(table, scheme or CLASSIFICATION_SCHEME)
        raw = pd.to_numeric(table[RAW_RE_COLUMN], errors="coerce")
        natural = table["Group"].astype(str).str.strip().eq("Natural CM") & raw.notna()

        successes = int(functional[natural].sum())
        total = int(natural.sum())
        successes_total += successes
        tested_total += total
        low, high = wilson_interval(successes, total)
        rows.append({"experiment": experiment, "tested": total, "functional": successes,
                     "rate": successes / total if total else float("nan"),
                     "ci_low": low, "ci_high": high})

    low, high = wilson_interval(successes_total, tested_total)
    rows.append({"experiment": "pooled", "tested": tested_total,
                 "functional": successes_total,
                 "rate": successes_total / tested_total if tested_total else float("nan"),
                 "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def functional_rates(scheme=None):
    """Functional rate per model in the three tested bins, as {model: [r1, r2, r3]}.

    This is what the entropy figure multiplies the effective number of sequences by,
    to place the stars of Fig. 3B.
    """
    table = functional_rate_table(scheme)
    return {model: [float(table.loc[table["model"].eq(model) & table["bin"].eq(b),
                                    "rate"].iloc[0]) for b in BINS]
            for model in MODELS}


def describe(scheme=None):
    """One line naming the active scheme, for the log of every script."""
    scheme = scheme or CLASSIFICATION_SCHEME
    suffix = "" if scheme == ARTICLE_SCHEME else "   [outputs go to alternate_classification/]"
    return f"Functional classification: {scheme} - {SCHEME_LABELS[scheme]}{suffix}"


if __name__ == "__main__":
    print(describe())
    print()
    table = functional_rate_table()
    formatted = table.assign(
        summary=lambda d: d.apply(
            lambda r: f"{100 * r['rate']:.1f}% [{100 * r['ci_low']:.1f}%-{100 * r['ci_high']:.1f}%]",
            axis=1))
    print(formatted.pivot(index="model", columns="bin", values="summary").to_string())
