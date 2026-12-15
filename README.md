# Entropy and sparse direct coupling analysis

Code and data for *Expanding functional protein sequence space using high entropy
generative models*, by Roberto Netti, Emily Hinds, Francesco Calvanese, Rama
Ranganathan, Martin Weigt and Francesco Zamponi. This release uses the
`natural-gmm-renorm` classification, based on a two-component Gaussian mixture
fitted to natural chorismate mutase enrichments in each experiment.

## Layout

| Path | Contents |
| --- | --- |
| [scripts/](scripts) | Analysis, figure generation, table export and Transformer code |
| [data/](data) | Processed experimental input tables and the natural alignment. The larger numerical inputs are distributed separately. |
| [results/](results) | Saved numerical results, including the energy, rank and coverage data and the mixing-time log |
| [figures/](figures) | Exact figure files used in the paper and their [manifest](figures/manuscript_figures.tsv) |
| [tables/](tables) | CSVs for Figure 2B, Figure 2C and Tables S1–S2 |

## Verify the archived results

From the repository root, run:

```sh
python3 scripts/build_revised_figures.py --check
```

This checks the archived figures, table CSVs and other small input and output
files against [SHA256SUMS](SHA256SUMS). It needs only Python's standard library,
does not modify files and does not run the analyses. If you also have the
manuscript sources locally, add `--manuscript-dir /path/to/Cell_Systems_revised`
to compare the figures and the table exports directly with those in the paper.

The energy ranks in Figure 4C were verified against the saved two-million-sequence
equilibrium sample for each model, restricted to the matching divergence bin.
At a 25% rank cutoff, Figure 4D gives 156/172 and 59/60 functional designs for
meDCA, and 44/183 and 1/44 for eaDCA, in the 20–25% and 40–45% bins,
respectively. The Figure S7 log records mixing times of 961, 3,157, 5,631 and
83,292 for meDCA, edDCA, eaDCA and bmDCA, respectively.

## Restore large inputs and regenerate figures

Use the version-matched `entropy-sparse-dca-data-v2.0.1.zip` from [Zenodo v2.0.1](https://doi.org/10.5281/zenodo.25249675). Verify it against the release's accompanying `SHA256SUMS`, then unpack
it into the repository root:

```sh
unzip -n /path/to/entropy-sparse-dca-data-v2.0.1.zip -d .
python3 -m pip install -r requirements.txt
python3 scripts/build_revised_figures.py --render
```

The archive restores model parameters, equilibrium samples, entropy arrays,
leave-one-group-out models, Transformer checkpoints and reusable caches
under `data/`. The rendering environment used Python 3.10.19 and the versions
listed in [requirements.txt](requirements.txt). Plots also use LaTeX and dvipng.

Regenerate figures in a working copy because rendering can replace the archived
plots. Figure 1 is a supplied schematic. Figure S7 is preserved from the completed
run and can be regenerated separately with `python3 scripts/mixing_time.py`.
This is a longer calculation, preferably run on a GPU. The stochastic estimates
and randomized PCA can vary between runs.

## Figure and table provenance

| Paper item | Code and saved inputs or outputs |
| --- | --- |
| Figure 1 | Supplied [schematic](figures/main/fig01_functional_sequence_space.png) |
| Figure 2 | [figure02_extended.py](scripts/figure02_extended.py), its stored decimation trajectory, the [model comparison](results/table1_model_comparison.csv), and [functional fractions](results/functional_fraction_bars.csv) |
| Figure 3 | [entropy_and_energy_landscape.py](scripts/entropy_and_energy_landscape.py), [entropy_decile_correction.py](scripts/entropy_decile_correction.py), the equilibrium energy arrays, and the [saved decile estimates](results/entropy_correction_results.json) |
| Figure 4 | [cross_model_scoring.py](scripts/cross_model_scoring.py), [functional_space_coverage.py](scripts/functional_space_coverage.py), [per-design energies and ranks](results/functional_space_coverage/designs_accessibility.csv), and [coverage curves](results/functional_space_coverage/coverage_curves.csv) |
| Figure 5 | [generalization_mutability_figure.py](scripts/generalization_mutability_figure.py) and the cached panel data and retrained models in the data archive |
| Figure S1 | [experimental_functional_rates.py](scripts/experimental_functional_rates.py), [classification.py](scripts/classification.py), and the [experimental enrichment tables](data/experiment) |
| Figure S2 | [entropy_and_energy_landscape.py](scripts/entropy_and_energy_landscape.py) and the cross-scored arrays in the data archive |
| Figures S3–S5 | [leave_one_out_generalization.py](scripts/leave_one_out_generalization.py) and the leave-one-group-out inputs in the data archive |
| Figure S6 | [mutability.py](scripts/mutability.py), the natural alignment, and model parameters in the data archive |
| Figure S7 | [mixing_time.py](scripts/mixing_time.py), [run log](results/mixing_time_analysis.log), and [saved plot](figures/supplementary/figS7_mixing_time.png) |
| Figure S8 | [leave_one_out_generalization.py](scripts/leave_one_out_generalization.py) and the four family trajectories stored in that script |
| Figure S9 | [sequence_diversity_vs_entropy.py](scripts/sequence_diversity_vs_entropy.py), the tested designs, and [Hamming distance summary](results/hamming_diversity_by_bin.csv) |
| Table S1 | [Values reported in the paper](tables/table_s01_gpt_architectures.csv), six checkpoints and logs in the data archive, and [saved inference results](results/tableS1_gpt_architectures.csv) from [gpt_inference.py](scripts/transformer/gpt_inference.py) |
| Table S2 | [Primer CSV](tables/table_s02_primers.csv), transcribed from the paper's supplement |

## Scope of reproduction

- **Table S1.** The six checkpoint epochs, parameter counts, losses and learning
  rates agree between the paper and the saved inference. A separate set of
  samples gives slightly different entropy and correlation estimates. The
  table CSV preserves the values reported in the paper.
- **Figure 3B.** The plotted series recomputes per-bin entropy from the equilibrium
  arrays. Figures 3B and 4 use bins open at the lower endpoint and closed
  at the upper endpoint. Figure 3B includes all samples at or below the
  empirical decile energy threshold and uses their observed probability mass. The functional fraction comes from the
  experimentally tested pool, while the decile volume comes from the
  equilibrium sample.
- **Upstream experiments and training.** This release starts from processed
  experimental enrichment tables and saved DCA parameters. Raw sequencing
  reads, original experimental design-selection pools and a complete record
  of all upstream DCA training runs are outside the archived inputs.

Use [CITATION.cff](CITATION.cff) for the software citation. The archived release is available at [DOI 10.5281/zenodo.25249675](https://doi.org/10.5281/zenodo.25249675).
