#!/usr/bin/env python3
"""
Coupling strength and parameter density of the four models: Table 1.

Results
-------
Tab. 1    results/table1_model_comparison.csv   (and printed to stdout)

Inputs
------
../models/tested_models/{eaDCA,bmDCA,edDCA,meDCA}_params.dat

Runtime
-------
A couple of minutes on CPU: the parameter files are read line by line.

Why the zero-sum gauge
----------------------
A Potts model is invariant under the gauge transformation

    J_ij(a,b) -> J_ij(a,b) + f_ij(a) + g_ij(b),
    h_i(a)    -> h_i(a)    - sum_j f_ij(a) - ...,

so the raw couplings of two models fitted by different algorithms are not
comparable: the same distribution can be written with arbitrarily large J.
The zero-sum (Ising) gauge removes that freedom by subtracting the row, column
and global means of every coupling block,

    J~_ij(a,b) = J_ij(a,b) - <J_ij(.,b)>_a - <J_ij(a,.)>_b + <J_ij(.,.)>_{a,b},

which is the unique gauge in which every block sums to zero along both indices.
The coupling strength reported in Table 1 is the Frobenius norm of the whole
coupling tensor in that gauge, each pair counted once:

    ||J||_F = sqrt( sum_{i<j} sum_{a,b} J~_ij(a,b)^2 ).

The parameter density is computed by adabmDCA's own `compute_density`, the same
function used by cross_model_scoring.py, so the two scripts cannot disagree.
"""

# %%
import numpy as np
import pandas as pd
import torch

from adabmDCA.fasta import get_tokens
from adabmDCA.graph import compute_density
from adabmDCA.io import load_params

from paths import MODEL_FILES, RESULTS_DIR

# Models ordered by increasing entropy, as in Table 1.
MODELS = ["eaDCA", "bmDCA", "edDCA", "meDCA"]

# Total entropies of the four models (thermodynamic integration; not recomputed here).
# The same values are used by entropy_decile_correction.py and cross_model_scoring.py.
S_TOT = {"eaDCA": 113.35, "bmDCA": 121.82, "edDCA": 136.05, "meDCA": 150.13}

# Pearson correlation of the connected two-site statistics, measured a posteriori on
# independent equilibrium samples of the final models (Table 1 of the paper).
RHO_CIJ = {"eaDCA": 0.94, "bmDCA": 0.94, "edDCA": 0.93, "meDCA": 0.94}

TOKENS = get_tokens("protein")
L, Q = 96, len(TOKENS)
TOKEN_INDEX = {token: index for index, token in enumerate(TOKENS)}


# %%
def read_couplings(path):
    """Read a .dat parameter file into the dense coupling tensor J[i, j, a, b].

    The file lists each pair once, as `J i j a b value`. The tensor is filled
    symmetrically, J[j, i, b, a] = J[i, j, a, b], so that the two orderings of a
    pair carry the same coupling block.
    """
    couplings = np.zeros((L, L, Q, Q), dtype=np.float64)
    with open(path) as handle:
        for line in handle:
            if not line.startswith("J"):
                continue
            _, i, j, a, b, value = line.split()
            i, j = int(i), int(j)
            a, b = TOKEN_INDEX[a], TOKEN_INDEX[b]
            value = float(value)
            couplings[i, j, a, b] = value
            couplings[j, i, b, a] = value
    return couplings


def zero_sum_gauge(couplings):
    """Project the couplings onto the zero-sum (Ising) gauge."""
    return (couplings
            - couplings.mean(axis=2, keepdims=True)
            - couplings.mean(axis=3, keepdims=True)
            + couplings.mean(axis=(2, 3), keepdims=True))


def frobenius_norm(couplings_zero_sum):
    """Frobenius norm of the coupling tensor, counting every pair i < j once."""
    upper = np.triu_indices(L, k=1)
    return float(np.sqrt((couplings_zero_sum[upper] ** 2).sum()))


# %%
rows = []
for model in MODELS:
    path = MODEL_FILES[model]
    print(f"{model}: reading {path}")

    couplings = read_couplings(path)
    norm = frobenius_norm(zero_sum_gauge(couplings))

    # Parameter density, as adabmDCA defines it: the fraction of nonzero coupling
    # coefficients, not of connected position pairs. compute_density expects the mask
    # of the active coefficients, which is how cross_model_scoring.py calls it too.
    params = load_params(str(path), tokens=TOKENS, device=torch.device("cpu"),
                         dtype=torch.float32)
    density = float(compute_density(params["coupling_matrix"] != 0))

    rows.append({"Model": model,
                 "rho_Cij": RHO_CIJ[model],
                 "Parameter density (%)": round(100 * density, 2),
                 "Coupling strength ||J||_F": round(norm, 1),
                 "Entropy": S_TOT[model]})
    print(f"   density = {100 * density:.2f} %   ||J||_F = {norm:.1f}")

table = pd.DataFrame(rows).set_index("Model").T
print()
print(table.to_string())

output = RESULTS_DIR / "table1_model_comparison.csv"
table.to_csv(output)
print(f"\nSaved: {output}")
