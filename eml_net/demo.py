"""Train from scratch and convert a trained classifier on 8x8 handwritten digits."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter

import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

from . import Bump, convert, to_torch


def digits(seed):
    x, y = load_digits(return_X_y=True)
    train_x, test_x, train_y, test_y = train_test_split(
        x, y, test_size=0.2, random_state=seed, stratify=y
    )
    return (
        torch.tensor(train_x) / 16 - 0.5,
        torch.tensor(train_y),
        torch.tensor(test_x) / 16 - 0.5,
        torch.tensor(test_y),
    )


def classifier():
    return nn.Sequential(nn.Linear(64, 24), nn.Tanh(), nn.Linear(24, 10)).double()


def train(model, x, y, batches):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    start = perf_counter()
    for indices in batches:
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x[indices]), y[indices])
        loss.backward()
        if not all(torch.isfinite(p.grad).all() for p in model.parameters()):
            raise FloatingPointError("non-finite gradient")
        optimizer.step()
    return perf_counter() - start


@torch.inference_mode()
def measure(model, test):
    model.eval()
    # Warm up on the first batch. Measure complete passes on all test inputs.
    model(test[:32])
    elapsed = []
    for _ in range(3):
        start = perf_counter()
        scores = torch.cat([model(batch) for batch in test.split(32)])
        elapsed.append(perf_counter() - start)
    return scores, median(elapsed)


def run(seed, steps, fuse, out):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, labels, test, targets = digits(seed)
    model = classifier()
    # Copy BEFORE training: same initialization, independent optimizers.
    direct = deepcopy(model)
    direct[1] = Bump()
    native = convert(direct, fuse=fuse)
    batches = torch.randint(len(x), (steps, 32))
    trainable = {"tanh": model, "direct_bump": direct, "eml_bump": native}
    times = {key: train(net, x, labels, batches) for key, net in trainable.items()}
    deployed = to_torch(native.eval())
    models = {
        **trainable,
        "converted": convert(model.eval(), fuse=fuse),
        "deployed": deployed,
        "activation_only": convert(deployed, mode="activation", fuse=fuse),
    }
    scores, seconds = {}, {}
    for name, net in models.items():
        scores[name], seconds[name] = measure(net, test)
    predictions = {name: v.argmax(dim=1) for name, v in scores.items()}

    def compare(first, second):
        return {
            "changed_predictions": (predictions[first] != predictions[second])
            .sum()
            .item(),
            "max_logit_error": (scores[first] - scores[second]).abs().max().item(),
        }

    report = {
        "torch": str(torch.__version__),
        "sklearn": sklearn.__version__,
        "seed": seed,
        "steps": steps,
        "fuse": fuse,
        "dtype": "float64",
        "params": sum(p.numel() for p in model.parameters()),
        "train": len(x),
        "test": len(test),
        "correct": {
            name: (pred == targets).sum().item() for name, pred in predictions.items()
        },
        "conversion": compare("tanh", "converted"),
        "deployment": compare("eml_bump", "deployed"),
        "hybrid": compare("eml_bump", "activation_only"),
        "independent_training": compare("direct_bump", "eml_bump"),
        "training_seconds": times,
        "test_seconds": seconds,
        "activation_rpn": native[1].rpn,
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for name, net in models.items():
            torch.save(net.state_dict(), out / f"{name}.pt")
        (out / "report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--fuse", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    print(
        json.dumps(
            run(args.seed, args.steps, args.fuse, args.out), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
