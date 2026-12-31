"""Search and compare EML feed-forward activations on Tiny Shakespeare."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from . import formulas
from .candidates import candidates
from .domain import preflight
from .search import NoCandidate, successive_halving
from .transformer import (
    CONTEXT,
    HEADS,
    LAYERS,
    SHA256,
    WIDTH,
    CharLM,
    batches,
    corpus,
    eml_activation,
    evaluate,
)

STAGES = ((40, 1), (120, 2), (320, 3))
CONTROLS = {
    "GELU": nn.GELU,
    "SiLU": nn.SiLU,
    "ReLU": nn.ReLU,
    "Bump": eml_activation(formulas.BUMP),
    "AffineBump": eml_activation(formulas.AFFINE_BUMP),
    "LogBump": eml_activation(formulas.LOG_BUMP),
}
FINAL_SEEDS = (42, 43, 44)
BATCH = 8


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def fit(vocab, activation, tokens, seed, steps):
    torch.manual_seed(seed)
    model = CharLM(vocab, activation)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for x, y in batches(tokens, steps, seed + 5000, BATCH):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not (torch.isfinite(loss) and torch.isfinite(norm)):
            raise FloatingPointError("nonfinite loss or gradient")
        opt.step()
    return model.eval()


def search(vocab, train, validation, folder, max_k, stages):
    pool = candidates(max_k, distinct=True)
    diagnostics = {}
    rejected = {}
    for word in pool:
        try:
            diagnostics[word] = preflight(word)
        except (FloatingPointError, ValueError, OverflowError) as error:
            rejected[word] = str(error)
    save(folder / "screen.json", {"passed": diagnostics, "rejected": rejected})
    print(f"Preflight: {len(diagnostics)}/{len(pool)} passed", flush=True)

    def prepare(steps, repeats):
        def trial(word):
            scores = []
            for seed in range(repeats):
                m = fit(vocab, eml_activation(word), train, seed, steps)
                scores.append(evaluate(m, validation))
            return mean(t[0] for t in scores), mean(t[1] for t in scores)

        return trial

    with (folder / "trials.csv").open("w", encoding="utf-8", newline="") as log:
        pick = successive_halving(list(diagnostics), prepare, log, stages)
    pick.update(
        generated=len(pool),
        passed=len(diagnostics),
        max_k=max_k,
        diagnostics=diagnostics[pick["winner"]],
        validation_targets=len(validation) - 1,
    )
    save(folder / "selection.json", pick)
    return pick


def metrics(loss, accuracy):
    if not math.isfinite(loss):
        raise FloatingPointError("nonfinite evaluation")
    return {
        "loss": loss,
        "bpc": loss / math.log(2),
        "perplexity": math.exp(loss),
        "accuracy": accuracy,
    }


def compare(pick, alphabet, train, validation, test, folder, steps, seeds):
    models = {"selected": eml_activation(pick["winner"]), **CONTROLS}
    rows = []
    for i, seed in enumerate(seeds):
        # Rotate the timing order. The initial weights and batches are paired by seed.
        names = list(models)
        for name in names[i:] + names[:i]:
            start = perf_counter()
            m = fit(len(alphabet), models[name], train, seed, steps)
            seconds = perf_counter() - start
            val = metrics(*evaluate(m, validation))
            result = metrics(*evaluate(m, test))
            row = {
                "name": name,
                "seed": seed,
                "validation": val,
                "test": result,
                "train_s": seconds,
            }
            rows.append(row)
            save(folder / "runs.json", rows)
            torch.save(m.state_dict(), folder / f"{name}-{seed}.pt")
            print(
                f"{seed} {name:12} {result['bpc']:.4f} bpc, {result['accuracy']:.2%}, {seconds:.1f} s",
                flush=True,
            )
    averages = {
        name: {
            metric: mean(r["test"][metric] for r in rows if r["name"] == name)
            for metric in ("loss", "bpc", "perplexity", "accuracy")
        }
        for name in models
    }
    report = {
        "corpus_sha256": SHA256,
        "torch": str(torch.__version__),
        "dtype": "float32",
        "model": {
            "width": WIDTH,
            "heads": HEADS,
            "layers": LAYERS,
            "context": CONTEXT,
            "vocab": len(alphabet),
            "parameters": sum(p.numel() for p in m.parameters()),
        },
        "train_chars": len(train),
        "validation_targets": len(validation) - 1,
        "test_targets": len(test) - 1,
        "steps": steps,
        "batch": BATCH,
        "tokens_per_model": steps * CONTEXT * BATCH,
        "selection": pick,
        "mean": averages,
        "runs": rows,
    }
    save(folder / "results.json", report)
    return report


def run(folder, cache, max_k=21, steps=1500):
    torch.set_num_threads(1)
    folder.mkdir(exist_ok=True, parents=True)
    alphabet, train, val, test = corpus(cache)
    start = perf_counter()
    pick = search(len(alphabet), train, val[:12289], folder, max_k, STAGES)
    print(
        f"Chosen on validation in {perf_counter() - start:.1f}s: {pick['winner']}",
        flush=True,
    )
    return compare(pick, alphabet, train, val, test, folder, steps, FINAL_SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/lm/run"))
    parser.add_argument(
        "--cache", type=Path, default=Path("artifacts/lm/tinyshakespeare.txt")
    )
    parser.add_argument("--max-k", type=int, choices=range(9, 24, 2), default=21)
    parser.add_argument(
        "--steps",
        type=int,
        default=1500,
        help="steps per final model, after the fixed validation search",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    try:
        result = run(args.out, args.cache, args.max_k, args.steps)
    except (NoCandidate, FloatingPointError, ValueError) as error:
        parser.exit(1, f"Language experiment stopped: {error}\n")
    print(json.dumps(result["mean"], indent=2))


if __name__ == "__main__":
    main()
