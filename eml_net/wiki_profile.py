"""Profile the saved WikiText-2 checkpoints and check the equivalent EML trees."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median

import torch
from torch.nn import functional as F

from . import convert
from .lm_profile import check_modes, time_models
from .wiki import encode, store, text
from .wiki_eval import checkpoint, load

EML_NAMES = ("LogGap", "AffineBump", "LogBump", "Bump")


def literal(model):
    """Only expand the feed-forward activations, retaining ordinary projections."""
    copy = deepcopy(model)
    for block in copy.blocks:
        block.ff[2] = convert(block.ff[2])
    return copy


def gradient_delta(direct, tree, tokens, batch):
    """Compare all parameter gradients on one batch at fixed trained weights."""
    n = batch * direct.context
    inputs = tokens[:n].view(batch, direct.context)

    def gradient(model):
        logits = model(inputs).flatten(0, 1)
        loss = F.cross_entropy(logits, tokens[1 : n + 1])
        values = torch.autograd.grad(loss, tuple(model.parameters()))
        return torch.cat([v.flatten() for v in values]).double()

    ref = gradient(direct)
    delta = gradient(tree) - ref
    if not torch.isfinite(delta).all() or ref.norm() == 0:
        raise FloatingPointError("invalid gradient comparison")
    return {
        "targets": n,
        "relative_l2": float(delta.norm() / ref.norm()),
        "max_abs": float(delta.abs().max()),
    }


def run(folder, cache):
    torch.set_num_threads(1)
    results = load(folder / "results.json")
    config = results["config"]
    alphabet = "".join(sorted(set(text(cache, "train"))))
    validation = encode(text(cache, "valid"), alphabet)[
        : config["validation_targets"] + 1
    ]
    batch, context = config["batch"], config["model"]["context"]
    sample = validation[: batch * context].reshape(batch, context)
    runs = []
    for seed in config["seeds"]:
        models = {
            name: checkpoint(folder, config, name, seed) for name in results["mean"]
        }
        checks = {}
        for name in EML_NAMES:
            if name not in models:
                continue
            tree = literal(models[name])
            try:
                checks[name] = check_modes(
                    {"selected": tree, "direct": models[name]}, validation
                )
                checks[name]["gradient"] = gradient_delta(
                    models[name], tree, validation, batch
                )
            except FloatingPointError as error:
                checks[name] = {"failure": str(error)}
            else:
                models[name + "_tree"] = tree
        timing = time_models(models, sample)
        runs.append({"seed": seed, "tree_check": checks, "ms": timing})
        print(seed, timing, flush=True)
    medians = {
        k: median(r["ms"][k] for r in runs)
        for k in runs[0]["ms"]
        if all(k in r["ms"] for r in runs)
    }
    report = {
        "device": "cpu",
        "threads": 1,
        "batch": batch,
        "context": context,
        "median_ms": medians,
        "runs": runs,
    }
    store(folder / "profile.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/wiki/run"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/wiki/data"))
    args = parser.parse_args()
    print(run(args.folder, args.cache)["median_ms"])


if __name__ == "__main__":
    main()
