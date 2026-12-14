#!/usr/bin/env python3
"""
GPT architectures, entropies and Cij correlations on Chorismate Mutase.

Results
-------
Tab. S1   results/tableS1_gpt_architectures.csv, and the same table on stdout

Inputs
------
data/transformer/              CM_130530_MC.fasta (1259 natural sequences, the full
                               training set), CM_train.fasta (1000) and
                               CM_validation.fasta (259), the 1000/259 split used to
                               choose the stopping epoch
data/transformer/checkpoints/  the six reported checkpoints under their original
                               training directory names, plus the training logs of all
                               nine runs

Runtime
-------
A few minutes per architecture on a GPU: each row generates `--sample-size` sequences
autoregressively, one token at a time. On a CPU it is many times slower.

What the table reports
----------------------
Six rows: three architectures under two stopping protocols.

  Validation-loss stop   The model is trained on CM_train.fasta (1000 sequences) with
                         CM_validation.fasta (259) held out, and early stopping with
                         patience 5. The epoch of minimum validation loss is then used
                         to retrain from scratch on the full 1259 sequences. The
                         reported checkpoint is that retrained model, so it lives in
                         the plain `..._Rew_...` directory, while the epoch was chosen
                         in the matching `..._Rew_Val_...` run.

  Cij Pearson stop       The model is trained on the full 1259 sequences and stopped at
                         the first evaluation where the Pearson correlation between the
                         natural two-point correlations Cij and those of an equilibrium
                         sample from the model reaches 0.94, the fitting quality of the
                         DCA models in Table 1. GPT-E64-H4-L4 never reaches 0.94: it
                         saturates near 0.81, and epoch 4000 was selected there.

For each row the script reloads the checkpoint, generates a fresh sample, and
recomputes the Cij Pearson correlation and the entropy

    S = - <log P(s)>

over the generated sequences, which for an autoregressive model is exactly the mean
negative log-likelihood of its own samples. The stopping epoch, the training loss and
the learning rate are read back from the training log, so every column of the table has
a single source.

Because each row samples afresh, the entropy and the correlation move by a few tenths
between runs; the training loss and the learning rate are exact.
"""

import argparse
import re
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # scripts/ holds paths.py
from paths import RESULTS_DIR, TRANSFORMER_CHECKPOINTS_DIR, TRANSFORMER_DATA_DIR

import pandas as pd
import torch
import torch.nn.functional as F

from adabmDCA.stats import get_correlation_two_points, get_freq_single_point, get_freq_two_points

from mc import generate_block, print_fasta, score_sequences
from transformer import GPTTransformer
from Transformer_Reint import load_dataset

# ---------------------------------------------------------------------------
# The six rows of Table S1
# ---------------------------------------------------------------------------
# `checkpoint_dir` and `checkpoint` identify the reported model; `selection_log` is the
# run whose log fixes the stopping epoch. For the validation-loss rows the two differ:
# the epoch is chosen on the 1000/259 split and the model is the full-data retrain.

CONFIGS = [
    {
        "architecture": "GPT-E64-H4-L4",
        "protocol": "Validation-loss stop",
        "n_embd": 64, "n_head": 4, "n_layer": 4,
        "checkpoint_dir": "CM_130530_MC_GPT_Rew_L4_H4_E64",
        "checkpoint": "CM_130530_MC_GPT_Rew_iter500.pt",
        "selection_log": "CM_130530_MC_GPT_Rew_Val_L4_H4_E64",
    },
    {
        "architecture": "GPT-E64-H4-L4",
        "protocol": "Cij Pearson stop",
        "n_embd": 64, "n_head": 4, "n_layer": 4,
        "checkpoint_dir": "CM_130530_MC_GPT_Rew_Pearson_L4_H4_E64",
        "checkpoint": "CM_130530_MC_GPT_Rew_Pearson_iter4000.pt",
        "selection_log": "CM_130530_MC_GPT_Rew_Pearson_L4_H4_E64",
    },
    {
        "architecture": "GPT-E128-H4-L4",
        "protocol": "Validation-loss stop",
        "n_embd": 128, "n_head": 4, "n_layer": 4,
        "checkpoint_dir": "CM_130530_MC_GPT_Rew_L4_H4_E128",
        "checkpoint": "CM_130530_MC_GPT_Rew_iter220.pt",
        "selection_log": "CM_130530_MC_GPT_Rew_Val_L4_H4_E128",
    },
    {
        "architecture": "GPT-E128-H4-L4",
        "protocol": "Cij Pearson stop",
        "n_embd": 128, "n_head": 4, "n_layer": 4,
        "checkpoint_dir": "CM_130530_MC_GPT_Rew_Pearson_L4_H4_E128",
        "checkpoint": "CM_130530_MC_GPT_Rew_Pearson_iter1600.pt",
        "selection_log": "CM_130530_MC_GPT_Rew_Pearson_L4_H4_E128",
    },
    {
        "architecture": "GPT-E128-H8-L6",
        "protocol": "Validation-loss stop",
        "n_embd": 128, "n_head": 8, "n_layer": 6,
        "checkpoint_dir": "CM_130530_MC_GPT_Rew_L6_H8_E128",
        "checkpoint": "CM_130530_MC_GPT_Rew_iter180.pt",
        "selection_log": "CM_130530_MC_GPT_Rew_Val_L6_H8_E128",
    },
    {
        "architecture": "GPT-E128-H8-L6",
        "protocol": "Cij Pearson stop",
        "n_embd": 128, "n_head": 8, "n_layer": 6,
        "checkpoint_dir": "CM_130530_MC_GPT_Rew_Pearson_L6_H8_E128",
        "checkpoint": "CM_130530_MC_GPT_Rew_Pearson_iter900.pt",
        "selection_log": "CM_130530_MC_GPT_Rew_Pearson_L6_H8_E128",
    },
]

MAX_CONTEXT = 98
SEQUENCE_LENGTH = 96
CIJ_WARMUP_SIZE = 8
REWEIGHTING = True
REWEIGHTING_TH = 0.8
CIJ_THRESHOLD = 0.94


# ---------------------------------------------------------------------------
# Training logs
# ---------------------------------------------------------------------------

def read_log(directory):
    """Parse one training log into the EVAL and TRAIN records it holds."""
    path = TRANSFORMER_CHECKPOINTS_DIR / directory / "training_log.txt"
    evaluations, training, header = {}, {}, {}
    for line in path.read_text().splitlines():
        if line.startswith("RUN "):
            header = dict(re.findall(r"(\w+)=([^\s]+)", line))
        elif line.startswith("EVAL "):
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            evaluations[int(fields["step"])] = fields
        elif line.startswith("TRAIN "):
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            training[int(fields["step"])] = fields
    return header, evaluations, training


def selected_epoch(config):
    """The stopping epoch, re-derived from the log rather than taken on trust.

    For a validation run it is the last evaluation that improved the validation loss,
    i.e. the one the early stopping counter was reset at. For a Cij Pearson run it is
    the first evaluation reaching 0.94, and when the run never gets there (the smallest
    architecture) the epoch recorded in the checkpoint name.
    """
    _, evaluations, _ = read_log(config["selection_log"])
    from_name = int(re.search(r"iter(\d+)\.pt$", config["checkpoint"]).group(1))

    if config["protocol"] == "Validation-loss stop":
        improving = [step for step, fields in evaluations.items()
                     if fields.get("patience") == "0/5"]
        return max(improving), from_name

    reached = sorted(step for step, fields in evaluations.items()
                     if float(fields.get("cij_pearson", "nan")) >= CIJ_THRESHOLD)
    return (reached[0] if reached else from_name), from_name


# ---------------------------------------------------------------------------
# Vocabulary, dataset and the natural Cij reference
# ---------------------------------------------------------------------------

def build_vocabulary(train_path, validation_path):
    """The character-level protein vocabulary, exactly as training built it."""
    characters = []
    for dataset_path in (train_path, validation_path):
        with open(dataset_path, "r", encoding="utf-8") as handle:
            characters.extend(handle.read().splitlines()[1::2])
    chars = sorted(set("\n".join(characters)))

    pad_character = "?"
    chars = chars + [pad_character]
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos, stoi[pad_character]


def tokens_to_alignment_one_hot(sequences, valid_token_ids, token_remap, device):
    """Keep the sequences that carry 96 biological positions, as a one-hot alignment."""
    alignment = []
    valid = set(valid_token_ids)
    for sequence in sequences:
        filtered = [token_remap[int(token)] for token in sequence.tolist() if int(token) in valid]
        if len(filtered) >= SEQUENCE_LENGTH:
            alignment.append(filtered[:SEQUENCE_LENGTH])
    if not alignment:
        return None
    alignment = torch.tensor(alignment, dtype=torch.long, device=device)
    return F.one_hot(alignment, num_classes=len(valid_token_ids)).to(torch.float32)


# ---------------------------------------------------------------------------
# One row of the table
# ---------------------------------------------------------------------------

def evaluate(config, *, context, args):
    """Reload one checkpoint, sample from it, and measure entropy and Cij agreement."""
    device = context["device"]
    stoi = context["stoi"]

    model = GPTTransformer(
        vocab_size=context["vocab_size"],
        embed_dim=config["n_embd"],
        num_layers=config["n_layer"],
        num_heads=config["n_head"],
        mlp_ratio=4,
        dropout_p=0.1,
        pad_id=context["pad_token"],
    )
    checkpoint = TRANSFORMER_CHECKPOINTS_DIR / config["checkpoint_dir"] / config["checkpoint"]
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model = model.to(device)
    model.eval()

    num_parameters = sum(parameter.numel() for parameter in model.parameters())

    torch.manual_seed(args.seed)
    generated, _, _ = generate_block(
        model,
        beta_sampling=1,
        N=args.sample_size,
        num_tokens=SEQUENCE_LENGTH + 1,
        max_context=MAX_CONTEXT,
        device=device,
        bos_eos_token=stoi["\n"],
        pad_token=context["pad_token"],
    )

    generated_one_hot = tokens_to_alignment_one_hot(
        generated, context["valid_token_ids"], context["token_remap"], device)
    if generated_one_hot is None:
        raise ValueError(f"{config['checkpoint']} generated no sequence with "
                         f"{SEQUENCE_LENGTH} alignment positions.")

    pearson_cij, _ = get_correlation_two_points(
        fi=context["fi_natural"],
        pi=get_freq_single_point(data=generated_one_hot, weights=None, pseudo_count=0.0),
        fij=context["fij_natural"],
        pij=get_freq_two_points(data=generated_one_hot, weights=None, pseudo_count=0.0),
    )

    # S = -<log P(s)> over the model's own samples.
    log_probabilities = score_sequences(generated, model, pad_token=context["pad_token"])
    entropy_nats = -log_probabilities.mean().item()

    # The same quantity restricted to the 96 alignment positions, which excludes the
    # cost of emitting the end-of-sequence marker.
    valid = set(context["valid_token_ids"])
    aligned = []
    for sequence in generated:
        filtered = [int(token) for token in sequence.tolist() if int(token) in valid]
        if len(filtered) >= SEQUENCE_LENGTH:
            aligned.append([stoi["\n"]] + filtered[:SEQUENCE_LENGTH])
    aligned = torch.tensor(aligned, dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(aligned[:, :-1])["logits"]
        per_token = F.cross_entropy(logits.transpose(1, 2), aligned[:, 1:], reduction="none")
    entropy_96 = per_token.sum(dim=1).mean().item()

    stop_epoch, checkpoint_epoch = selected_epoch(config)
    header, _, training = read_log(config["checkpoint_dir"])
    train_record = training.get(checkpoint_epoch, {})

    if args.fasta_dir is not None:
        args.fasta_dir.mkdir(parents=True, exist_ok=True)
        target = args.fasta_dir / f"{config['checkpoint_dir']}_{config['checkpoint'][:-3]}.fasta"
        with open(target, "w", encoding="utf-8") as handle, redirect_stdout(handle):
            print_fasta(generated, context["pad_token"], context["decode"])
        print(f"    sequences written to {target}")

    return {
        "architecture": config["architecture"],
        "protocol": config["protocol"],
        "n_params": num_parameters,
        "stop_epoch": stop_epoch,
        "checkpoint_epoch": checkpoint_epoch,
        "cij_pearson": round(float(pearson_cij), 4),
        "entropy_nats": round(entropy_nats, 2),
        "entropy_96_positions_nats": round(entropy_96, 2),
        "train_loss": float(train_record["train_loss"]) if "train_loss" in train_record else float("nan"),
        "learning_rate": float(header.get("lr", "nan")),
        "checkpoint": f"{config['checkpoint_dir']}/{config['checkpoint']}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--sample-size", type=int, default=10_000,
                        help="sequences generated per architecture (default: 10000, "
                             "the size used during training)")
    parser.add_argument("--seed", type=int, default=1337,
                        help="seed of the generation (default: 1337)")
    parser.add_argument("--rows", nargs="*", default=[],
                        help="restrict to some rows, by architecture or protocol "
                             "substring, e.g. --rows E64 Pearson")
    parser.add_argument("--fasta-dir", type=Path, default=None,
                        help="also write the generated sequences to this directory")
    args = parser.parse_args()

    selected = CONFIGS
    if args.rows:
        selected = [config for config in CONFIGS
                    if all(any(token.lower() in config[field].lower()
                               for field in ("architecture", "protocol"))
                           for token in args.rows)]
        if not selected:
            parser.error(f"no row matches {args.rows}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    train_path = str(TRANSFORMER_DATA_DIR / "CM_130530_MC.fasta")
    validation_path = str(TRANSFORMER_DATA_DIR / "CM_validation.fasta")

    chars, stoi, itos, pad_token = build_vocabulary(train_path, validation_path)
    decode = lambda tokens: "".join(itos[token] for token in tokens)

    dataset = load_dataset(
        seq_path=train_path,
        validation_seq_path=validation_path,
        label_path=".",
        block_size=MAX_CONTEXT,
        train_size=None,
        encode_fn=lambda s: [stoi[c] for c in s],
        pad_token=pad_token,
        reweighting=REWEIGHTING,
        reweighting_th=REWEIGHTING_TH,
    )

    valid_token_ids = [stoi[ch] for ch in chars if ch not in {"?", "\n"}]
    token_remap = {token_id: index for index, token_id in enumerate(valid_token_ids)}

    train_weights = torch.tensor(dataset["train"]["weights"], dtype=torch.float32, device=device)
    if REWEIGHTING and torch.any(train_weights == 0):
        raise ValueError("Reweighting is on but some training weight is zero.")

    # The statistics helpers allocate their buffers on first use; warm them up on a
    # handful of sequences so the natural reference below is computed in one go.
    warmup = tokens_to_alignment_one_hot(
        dataset["train"]["data"][:CIJ_WARMUP_SIZE], valid_token_ids, token_remap, device)
    if warmup is not None:
        warmup_weights = train_weights[:warmup.shape[0]] if REWEIGHTING else None
        fi_warmup = get_freq_single_point(data=warmup, weights=warmup_weights, pseudo_count=0.0)
        fij_warmup = get_freq_two_points(data=warmup, weights=warmup_weights, pseudo_count=0.0)
        get_correlation_two_points(fi=fi_warmup, pi=fi_warmup, fij=fij_warmup, pij=fij_warmup)

    natural = tokens_to_alignment_one_hot(
        dataset["train"]["data"], valid_token_ids, token_remap, device)
    if natural is None:
        raise ValueError("No natural training sequence has 96 alignment positions.")

    natural_weights = train_weights if REWEIGHTING else None
    fi_natural = get_freq_single_point(data=natural, weights=natural_weights, pseudo_count=0.0)
    fij_natural = get_freq_two_points(data=natural, weights=natural_weights, pseudo_count=0.0)

    print(f"Device: {device}")
    print(f"Natural Cij reference: sequences={natural.shape[0]}, L={natural.shape[1]}, "
          f"q={natural.shape[2]}, reweighting={REWEIGHTING}, "
          f"Meff={train_weights.sum().item():.3f}")
    print(f"Generating {args.sample_size} sequences per architecture, seed {args.seed}.\n")

    context = {
        "device": device, "stoi": stoi, "decode": decode,
        "pad_token": pad_token, "vocab_size": len(stoi),
        "valid_token_ids": valid_token_ids, "token_remap": token_remap,
        "fi_natural": fi_natural, "fij_natural": fij_natural,
    }

    rows = []
    for config in selected:
        print(f"  {config['architecture']:<15} {config['protocol']}")
        rows.append(evaluate(config, context=context, args=args))

    table = pd.DataFrame(rows)

    print("\n" + "=" * 100)
    print("Table S1. GPT architectures under two stopping protocols")
    print("=" * 100)
    display = table.drop(columns=["checkpoint", "checkpoint_epoch"]).copy()
    display["n_params"] = display["n_params"].map("{:,}".format)
    print(display.to_string(index=False))

    disagreeing = table[table["stop_epoch"] != table["checkpoint_epoch"]]
    if not disagreeing.empty:
        print("\nNote: for the rows below the reported model is not at the epoch the "
              "selection rule returns.")
        for _, row in disagreeing.iterrows():
            print(f"  {row['architecture']} / {row['protocol']}: "
                  f"rule gives {row['stop_epoch']}, checkpoint is at {row['checkpoint_epoch']}.")

    target = RESULTS_DIR / "tableS1_gpt_architectures.csv"
    table.to_csv(target, index=False)
    print(f"\nTable written to {target}")


if __name__ == "__main__":
    main()
