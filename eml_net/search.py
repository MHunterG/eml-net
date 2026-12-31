"""Rank unary EML activations on validation data using successive halving."""

from __future__ import annotations

import argparse
import csv
import json
import math
from copy import deepcopy
from pathlib import Path
from statistics import mean

import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch import nn

from . import Bump, EMLTree
from .candidates import candidates
from .demo import classifier, digits, train

STAGES = ((20, 1), (80, 2), (250, 3))
FINAL_SEEDS = (42, 43, 44, 45, 46)


class NoCandidate(RuntimeError):
    """The requested pool contains no viable activations."""


def split_selection(x, y, seed):
    training, validation = train_test_split(
        range(len(y)), test_size=0.2, random_state=seed, stratify=y.numpy()
    )
    return x[training], y[training], x[validation], y[validation]


def starts(n, steps, seeds):
    """Match the initialization and batch order across formulas at each budget."""
    for seed in seeds:
        torch.manual_seed(seed)
        model = classifier()
        yield model, torch.randint(n, (steps, 32))


def fit(activation, start, x, y):
    initial, batches = start
    net = deepcopy(initial)
    net[1] = activation
    train(net, x, y, batches)
    return net.eval()


@torch.inference_mode()
def score(net, x, y):
    logits = net(x)
    loss = nn.functional.cross_entropy(logits, y).item()
    if not math.isfinite(loss):
        raise FloatingPointError("non-finite classification loss")
    return loss, (logits.argmax(dim=1) == y).sum().item()


def select(words, train_x, train_y, val_x, val_y, log, *, stages=STAGES, factor=5):
    """Return a validation ranking. Test inputs are deliberately absent."""

    def prepare(steps, repeats):
        inputs = list(starts(len(train_x), steps, range(repeats)))

        def trial(word):
            scores = [
                score(fit(EMLTree(word), start, train_x, train_y), val_x, val_y)
                for start in inputs
            ]
            return mean(v[0] for v in scores), mean(v[1] for v in scores) / len(val_y)

        return trial

    return successive_halving(words, prepare, log, stages, factor)


def successive_halving(words, prepare, log, stages, factor=5):
    """Prepare a matched validation trial for each budget, then keep the best fraction."""
    writer = csv.writer(log, lineterminator="\n")
    writer.writerow(
        [
            "stage",
            "steps",
            "starts",
            "rpn",
            "K",
            "validation_loss",
            "validation_accuracy",
            "status",
        ]
    )
    rounds = []
    if not words:
        raise NoCandidate("empty candidate pool, increase --max-k")
    for i, (steps, repeats) in enumerate(stages, 1):
        trial = prepare(steps, repeats)
        ranked = []
        for word in words:
            try:
                loss, accuracy = trial(word)
                if not math.isfinite(loss) or not math.isfinite(accuracy):
                    raise FloatingPointError("nonfinite score")
            except FloatingPointError:
                writer.writerow(
                    [i, steps, repeats, word, len(word), "", "", "nonfinite"]
                )
                continue
            writer.writerow([i, steps, repeats, word, len(word), loss, accuracy, "ok"])
            ranked.append(
                {"rpn": word, "k": len(word), "loss": loss, "accuracy": accuracy}
            )
        log.flush()
        if not ranked:
            raise NoCandidate(
                f"all candidates were non-finite at stage {i}. Try a larger --max-k"
            )
        ranked.sort(key=lambda t: (t["loss"], t["k"], t["rpn"]))
        count = math.ceil(len(ranked) / factor) if i < len(stages) else 1
        rounds.append(
            {
                "steps": steps,
                "starts": repeats,
                "entered": len(words),
                "failed": len(words) - len(ranked),
                "kept": count,
                "leader": ranked[0],
            }
        )
        words = [row["rpn"] for row in ranked[:count]]
        print(
            f"stage {i}: {rounds[-1]['entered']} -> {count}, validation loss {ranked[0]['loss']:.5f}, leader {words[0]}",
            flush=True,
        )
    return {"winner": ranked[0]["rpn"], "rounds": rounds, "finalists": ranked}


def evaluate_winner(word, x, y, test, targets, out):
    """Refit the locked choice and fixed controls on the entire development split."""
    models = {
        "winner": lambda: EMLTree(word),
        "Bump": Bump,
        "ReLU": nn.ReLU,
        "SiLU": nn.SiLU,
        "Tanh": nn.Tanh,
    }
    rows = []
    for seed, start in zip(FINAL_SEEDS, starts(len(x), 250, FINAL_SEEDS), strict=True):
        row = {"seed": seed}
        for name, create in models.items():
            net = fit(create(), start, x, y)
            loss, correct = score(net, test, targets)
            row[name] = {"correct": correct, "loss": loss}
            if name == "winner":
                torch.save(net.state_dict(), out / f"winner-{seed}.pt")
        rows.append(row)
    averages = {
        name: {
            "accuracy": mean(r[name]["correct"] for r in rows) / len(test),
            "loss": mean(r[name]["loss"] for r in rows),
        }
        for name in models
    }
    return {"steps": 250, "test_size": len(test), "runs": rows, "mean": averages}


def run_split(data, pool, out, max_k, distinct, split_seed, fold=0):
    out.mkdir(parents=True, exist_ok=True)
    x, y, test, targets = data
    selection = split_selection(x, y, split_seed + 1 + fold)
    with (out / "trials.csv").open("w", encoding="utf-8", newline="") as log:
        report = select(pool, *selection, log)
    report.update(
        max_k=max_k,
        distinct=distinct,
        split_seed=split_seed,
        fold=fold,
        train_size=len(selection[0]),
        validation_size=len(selection[2]),
        torch=str(torch.__version__),
        sklearn=sklearn.__version__,
    )
    # Persist the decision before fitting any model that sees the held-out set.
    (out / "selection.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    report["evaluation"] = evaluate_winner(report["winner"], x, y, test, targets, out)
    (out / "search.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    for name, row in report["evaluation"]["mean"].items():
        print(f"{name:8} test accuracy {row['accuracy']:.2%}, loss {row['loss']:.5f}")
    return report


def folds(seed):
    """Five disjoint outer test folds. Each gets an independent inner search."""
    images, labels = load_digits(return_X_y=True)
    x, y = torch.tensor(images) / 16 - 0.5, torch.tensor(labels)
    splitter = StratifiedKFold(5, shuffle=True, random_state=seed)
    for training, test in splitter.split(images, labels):
        yield x[training], y[training], x[test], y[test]


def run(max_k, split_seed, out, *, distinct=False, cv=False):
    torch.set_num_threads(1)
    pool = candidates(max_k, distinct=distinct)
    print(f"{len(pool)} candidates through K={max_k}", flush=True)
    if not cv:
        return run_split(digits(split_seed), pool, out, max_k, distinct, split_seed)

    results = []
    for fold, data in enumerate(folds(split_seed), 1):
        print(f"Outer fold {fold}/5", flush=True)
        report = run_split(
            data, pool, out / f"fold-{fold}", max_k, distinct, split_seed, fold
        )
        results.append(
            {
                "fold": fold,
                "winner": report["winner"],
                "evaluation": report["evaluation"],
            }
        )

    total = sum(row["evaluation"]["test_size"] for row in results)
    average = {
        model: {
            metric: sum(
                row["evaluation"]["mean"][model][metric]
                * row["evaluation"]["test_size"]
                for row in results
            )
            / total
            for metric in ("accuracy", "loss")
        }
        for model in results[0]["evaluation"]["mean"]
    }
    summary = {
        "max_k": max_k,
        "distinct": distinct,
        "split_seed": split_seed,
        "test_size": total,
        "mean": average,
        "folds": results,
    }
    (out / "cv.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("Pooled outer folds:", average)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-k", type=int, choices=range(9, 24, 2), default=21)
    parser.add_argument(
        "--distinct",
        action="store_true",
        help="skip Bump and retain one representative per output-affine shape",
    )
    parser.add_argument(
        "--cv",
        action="store_true",
        help="repeat the complete search inside five outer folds",
    )
    parser.add_argument("--split-seed", type=int, default=2027)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    default = (
        "activation-search"
        + (f"-k{args.max_k}" if args.max_k != 21 else "")
        + (f"-seed{args.split_seed}" if args.split_seed != 2027 else "")
        + ("-distinct" if args.distinct else "")
        + ("-cv" if args.cv else "")
    )
    out = args.out or Path("artifacts") / default
    try:
        run(args.max_k, args.split_seed, out, distinct=args.distinct, cv=args.cv)
    except (NoCandidate, FloatingPointError) as error:
        parser.exit(1, f"Search stopped: {error}. See the logs under {out}.\n")


if __name__ == "__main__":
    main()
