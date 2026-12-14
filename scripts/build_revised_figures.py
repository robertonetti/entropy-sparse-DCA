#!/usr/bin/env python3
"""Verify the frozen release, compare with a manuscript, or regenerate plots."""

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

from export_manuscript_tables import export_tables


ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

# The extended Fig. 4 reads the energies and ranks written by the previous two scripts.
RENDER = (
    ("coupling_strength.py",),
    ("figure02_extended.py",),
    ("entropy_and_energy_landscape.py",),
    ("entropy_decile_correction.py",),
    ("cross_model_scoring.py",),
    ("functional_space_coverage.py",),
    ("functional_space_coverage.py", "--figure04-extended"),
    ("generalization_mutability_figure.py",),
    ("experimental_functional_rates.py",),
    ("functional_fraction_bars.py",),
    ("leave_one_out_generalization.py",),
    ("mutability.py",),
    ("sequence_diversity_vs_entropy.py",),
)


def verify_release():
    mismatches = []
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            mismatches.append(name)
    if mismatches:
        raise SystemExit("Missing or modified release files:\n" + "\n".join(mismatches))
    export_tables(check=True)
    print("Release checksums and figure-data tables verified.")


def verify_manuscript(paper):
    with (ROOT / "figures/manuscript_figures.tsv").open(newline="") as stream:
        figures = list(csv.DictReader(stream, delimiter="\t"))
    references = []
    for filename in ("main.tex", "method_s1.tex", "supplemental.tex"):
        text = (paper / filename).read_text(encoding="utf-8")
        text = re.sub(r"(?<!\\)%[^\n]*", "", text)
        references.extend(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", text))
    if references != [row["manuscript"] for row in figures]:
        raise SystemExit("The LaTeX figure list differs from the release manifest.")
    for row in figures:
        path = paper / row["manuscript"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise SystemExit(f"Figure {row['figure']} differs: {path}")
    export_tables(paper / "supplemental.tex", check=True)
    print(f"Verified {len(figures)} manuscript figures and all four table exports.")


def render():
    if not (ROOT / "data/models/meDCA_params.dat").is_file():
        raise SystemExit("Restore the Zenodo input archive before rendering.")
    env = dict(os.environ, CM_CLASSIFICATION="natural-gmm-renorm",
               CM_FIGS1_THRESHOLD="actual", MPLBACKEND="Agg")
    for command in RENDER:
        if command[0] == "mutability.py" and all(
            (ROOT / f"figures/supplementary/figS6_mutability_all_models.{ext}").is_file()
            for ext in ("pdf", "png")
        ):
            continue
        print("Running " + " ".join(command), flush=True)
        subprocess.run([sys.executable, *command], cwd=SCRIPTS, env=env, check=True)
    export_tables()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="verify archived outputs without rerunning analyses")
    mode.add_argument("--render", action="store_true", help="regenerate plots after restoring the input archive")
    parser.add_argument("--manuscript-dir", type=Path, help="optionally compare with a local manuscript checkout")
    args = parser.parse_args()
    if args.render:
        if args.manuscript_dir is not None:
            parser.error("--manuscript-dir is used with --check")
        render()
    else:
        verify_release()
        if args.manuscript_dir is not None:
            verify_manuscript(args.manuscript_dir.resolve())


if __name__ == "__main__":
    main()
