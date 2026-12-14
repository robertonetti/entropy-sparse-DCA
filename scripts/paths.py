#!/usr/bin/env python3
"""
Shared paths of the reproducibility package.

Every script imports its input and output locations from here, so no path is
hard-coded twice and the package can be moved or renamed without editing any
analysis code. All paths are derived from the location of this file, so the
scripts can be run from any working directory.

Layout
------
    data/natural_msa/        natural Chorismate Mutase MSA and sequence weights
    data/entropy_arrays/     pre-computed entropies, energies and divergences
    data/leave_one_out/      leave-one-group-out MSAs and retrained models
    data/generated_samples/  large equilibrium samples (2M sequences per model)
    data/transformer/        FASTA files and GPT checkpoints used by the GPT scripts
    data/cache/              cached energies/divergences of the large samples
    data/archives/           zip archives of all of the above
    figures/main/            figures of the main text
    figures/supplementary/   figures of the Supplemental Material
    figures/intermediate/    exploratory panels, not used in the paper
    results/                 numerical results (CSV, JSON, logs)
"""

import os
from pathlib import Path

# Root of the package (the parent of scripts/)
ROOT = Path(__file__).resolve().parent.parent

# Root of the git repository, which holds the released models and the
# experimental data shared with the rest of the project
REPO_ROOT = ROOT

# ---------------------------------------------------------------------------
# Input data
# ---------------------------------------------------------------------------
DATA_DIR = ROOT / "data"
NATURAL_MSA_DIR = DATA_DIR / "natural_msa"
NATURAL_MSA = NATURAL_MSA_DIR / "CM_130530_MC.fasta"
NATURAL_WEIGHTS = NATURAL_MSA_DIR / "weights.dat"

ENTROPY_ARRAYS_DIR = DATA_DIR / "entropy_arrays"
LEAVE_ONE_OUT_DIR = DATA_DIR / "leave_one_out"
FILTERED_MSA_DIR = LEAVE_ONE_OUT_DIR / "filtered_msa"
TAKE_1OUT_MODELS_DIR = LEAVE_ONE_OUT_DIR / "take_1out_models"
GENERATED_SAMPLES_DIR = DATA_DIR / "generated_samples"
TRANSFORMER_DATA_DIR = DATA_DIR / "transformer"
# The six GPT checkpoints of Table S1, under their original training directory names,
# together with the training logs of all nine runs (the three validation runs select
# the stopping epoch but are not themselves reported).
TRANSFORMER_CHECKPOINTS_DIR = TRANSFORMER_DATA_DIR / "checkpoints"
CACHE_DIR = DATA_DIR / "cache"
ARCHIVES_DIR = DATA_DIR / "archives"

# Released parameters and in vivo measurements, shared with the rest of the repository
RELEASED_MODELS_DIR = DATA_DIR / "models"
EXPERIMENT_DIR = DATA_DIR / "experiment"

# The four final models, by name. These are the released parameter files: the copies
# that used to live in this package under their development names
# (Parameters_edDCA_density=0.125_high_entropy, Parameters_conv_dec_new,
# Parameters_EAALG0.8_new, Parameters_conv_dense_new) were byte-identical to them.
MODEL_FILES = {name: RELEASED_MODELS_DIR / f"{name}_params.dat"
               for name in ("meDCA", "edDCA", "eaDCA", "bmDCA")}

# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
# The revised article uses the natural-sequence classification and normalization.
PUBLISHED_SCHEME = "null-3sigma"
ARTICLE_SCHEME = "natural-gmm-renorm"
CLASSIFICATION_SCHEME = os.environ.get("CM_CLASSIFICATION", ARTICLE_SCHEME).strip()

FIGURES_DIR = ROOT / "figures"
RESULTS_ROOT = ROOT / "results"

if CLASSIFICATION_SCHEME == ARTICLE_SCHEME:
    _FIGURES_BASE = FIGURES_DIR
    RESULTS_DIR = RESULTS_ROOT
else:
    _FIGURES_BASE = FIGURES_DIR / "alternate_classification" / CLASSIFICATION_SCHEME
    RESULTS_DIR = RESULTS_ROOT / "alternate_classification" / CLASSIFICATION_SCHEME

FIGURES_MAIN = _FIGURES_BASE / "main"
FIGURES_SUPPLEMENTARY = _FIGURES_BASE / "supplementary"
FIGURES_INTERMEDIATE = _FIGURES_BASE / "intermediate"

for _directory in (FIGURES_MAIN, FIGURES_SUPPLEMENTARY, FIGURES_INTERMEDIATE,
                   RESULTS_DIR, CACHE_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
