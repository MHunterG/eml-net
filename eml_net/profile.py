"""Replay a saved Digits model with matched weights and different EML layers."""

from __future__ import annotations

import argparse
import json
from itertools import islice
from pathlib import Path

import torch

from . import EMLTree, convert, to_torch
from .demo import classifier, digits, measure
from .search import folds


def load_run(folder: Path, seed: int = 42):
    """Load a single demo, a search or one outer fold from its local artifacts."""
    if (folder / "search.json").is_file():
        report = json.loads((folder / "search.json").read_text())
        word = report["winner"]
        weights = folder / f"winner-{seed}.pt"
        split = report["split_seed"]
        fold = report["fold"]
        data = next(islice(folds(split), fold - 1, fold)) if fold else digits(split)
    else:
        report = json.loads((folder / "report.json").read_text())
        word = report["activation_rpn"]
        weights = folder / "eml_bump.pt"
        split = report["seed"]
        fold = 0
        data = digits(split)
    net = classifier()
    net[1] = EMLTree(word)
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    meta = {"weights": weights.name, "rpn": word, "split_seed": split, "fold": fold}
    return net.eval(), data[2], data[3], meta


def variants(model):
    """Yield the checked version of each graph before its unchecked counterpart."""
    for mode in ("activation", "full"):
        for fuse in (False, True):
            name = mode + ("_fused" if fuse else "")
            for check in (True, False):
                net = convert(model, mode=mode, fuse=fuse, check_finite=check)
                yield name + ("" if check else "_unchecked"), net
    try:
        direct = to_torch(model)
    except TypeError:
        # A newly discovered word may have no registered ordinary implementation.
        return
    yield "linear", convert(direct, mode="linear")
    yield "direct", direct


@torch.inference_mode()
def profile(model, test, targets):
    reference = None
    results = {}
    for name, net in variants(model):
        if (
            name.endswith("_unchecked")
            and "error" in results[name.removesuffix("_unchecked")]
        ):
            results[name] = {"error": "checked variant failed"}
            continue
        try:
            scores, seconds = measure(net, test)
            if not torch.isfinite(scores).all():
                raise FloatingPointError("non-finite scores")
        except FloatingPointError as error:
            if reference is None:
                raise
            results[name] = {"error": str(error)}
            continue
        if reference is None:
            reference = scores
        pred = scores.argmax(1)
        results[name] = {
            "milliseconds": seconds * 1000,
            "max_logit_error": float((reference - scores).abs().max()),
            "changed_predictions": int((reference.argmax(1) != pred).sum()),
            "correct": int((pred == targets).sum()),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="directory with search.json or demo report.json and state dicts",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="initialization for a search run"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, test, targets, report = load_run(args.folder, args.seed)
    with torch.inference_mode():
        hidden = model[0](test)
        report.update(
            test_size=len(test),
            preactivation_range=[float(hidden.min()), float(hidden.max())],
            reference="activation",
            torch=str(torch.__version__),
            dtype="float64",
            variants=profile(model, test, targets),
        )
    out = args.out or args.folder / f"profile-{Path(report['weights']).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{report['rpn']} with {report['weights']} on {len(test)} examples")
    print(f"{'mode':30}  time (ms)  changed   max |delta|")
    for mode, row in report["variants"].items():
        if "error" in row:
            print(f"{mode:30}  {row['error']}")
        else:
            print(
                f"{mode:30} {row['milliseconds']:10.3f} {row['changed_predictions']:8} {row['max_logit_error']:13.2e}"
            )


if __name__ == "__main__":
    main()
