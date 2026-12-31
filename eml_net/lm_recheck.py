"""Exploratory follow-up on new seeds with the compact PyTorch activations."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch import nn

from . import AffineBump, LogGap
from .language import fit, metrics, save
from .transformer import SHA256, corpus, evaluate


def run(folder, cache):
    torch.set_num_threads(1)
    alphabet, train, val, test = corpus(cache)
    folder.mkdir(parents=True, exist_ok=True)
    models = {"GELU": nn.GELU, "LogGap": LogGap, "AffineBump": AffineBump}
    # Avoid charging the first timed model for the first optimizer import.
    fit(len(alphabet), nn.GELU, train, 0, 1)
    rows = []
    for i, seed in enumerate((45, 46, 47)):
        names = list(models)
        for name in names[i:] + names[:i]:
            start = perf_counter()
            model = fit(len(alphabet), models[name], train, seed, 1500)
            seconds = perf_counter() - start
            result = metrics(*evaluate(model, test))
            rows.append(
                {
                    "name": name,
                    "seed": seed,
                    "train_s": seconds,
                    "validation": metrics(*evaluate(model, val)),
                    "test": result,
                }
            )
            torch.save(model.state_dict(), folder / f"direct-{name}-{seed}.pt")
            print(
                f"{seed} {name:12} {result['bpc']:.4f} bpc, {result['accuracy']:.2%}, {seconds:.1f} s",
                flush=True,
            )
    report = {
        "steps": 1500,
        "corpus_sha256": SHA256,
        "runs": rows,
        "median_training_s": {
            name: median(r["train_s"] for r in rows if r["name"] == name)
            for name in models
        },
    }
    save(folder / "direct_check.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/lm/run"))
    parser.add_argument(
        "--cache", type=Path, default=Path("artifacts/lm/tinyshakespeare.txt")
    )
    args = parser.parse_args()
    run(args.folder, args.cache)


if __name__ == "__main__":
    main()
