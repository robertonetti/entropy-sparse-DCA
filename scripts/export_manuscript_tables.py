#!/usr/bin/env python3
"""Export the figure data and supplemental tables of Cell_Systems_revised."""

import argparse
import csv
import io
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
TABLES = ROOT / "tables"


def export_table(name, columns, rows, *, check):
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    expected = output.getvalue().encode("utf-8")
    path = TABLES / name
    if path.is_file() and path.read_bytes() == expected:
        return
    if check:
        raise SystemExit(f"Missing or out-of-date table export: {path}")
    path.write_bytes(expected)


def latex_rows(text, label, prefix):
    after_label = text.split(r"\label{" + label + "}", 1)[1]
    tabular = after_label.split(r"\begin{tabular}", 1)[1].split(r"\end{tabular}", 1)[0]
    rows = []
    for line in tabular.splitlines():
        if line.startswith(prefix):
            cells = line.split(r"\\", 1)[0].split("&")
            rows.append([cell.strip() for cell in cells])
    if not rows:
        raise ValueError(f"No data rows for {label}")
    return rows


def clean_cell(cell):
    cell = cell.replace(r"$C_{ij}$", "Cij")
    cell = cell.strip("$")
    cell = re.sub(r"\\texttt\{([^}]+)\}", r"\1", cell)
    return re.sub(r"\\verb\|([^|]+)\|", r"\1", cell)


def export_tables(supplement=None, *, check=False):
    if not check:
        TABLES.mkdir(exist_ok=True)

    with (RESULTS / "table1_model_comparison.csv").open(newline="") as source:
        rows = list(csv.reader(source))
    export_table("figure_02b_model_characteristics.csv", ["metric", *rows[0][1:]], rows[1:], check=check)

    with (RESULTS / "functional_fraction_bars.csv").open(newline="") as source:
        rows = list(csv.reader(source))
    plotted = [row for row in rows[1:] if row[0] != "natural CM" or row[1] == "pooled"]
    export_table("figure_02c_functional_fractions.csv", rows[0], plotted, check=check)

    if supplement is None:
        return
    text = supplement.read_text(encoding="utf-8")
    for label, prefix, name, columns in (
        ("tab:gpt_stopping", "GPT-", "table_s01_gpt_architectures.csv",
         ["architecture", "protocol", "n_params", "stop_epoch", "cij_pearson",
          "entropy_nats", "train_loss", "learning_rate"]),
        ("SItab:primers", r"\verb|", "table_s02_primers.csv", ["primer_name", "primer_sequence"]),
    ):
        parsed = [[clean_cell(cell) for cell in row] for row in latex_rows(text, label, prefix)]
        export_table(name, columns, parsed, check=check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path, help="also export Tables S1 and S2 from LaTeX")
    parser.add_argument("--check", action="store_true", help="verify the existing CSVs without writing")
    args = parser.parse_args()
    export_tables(args.supplement, check=args.check)
