"""Score spaced validation windows at saved steps and the full test at the end."""

import argparse
import hashlib
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .language import metrics
from .transformer import CharLM
from .wiki import ACTIVATIONS, HASHES, encode, store, text
from .wiki_eval import checks, load

STRIDE = 6


@torch.inference_mode()
def spaced_validation(net, tokens):
    """Use one full block in six throughout the validation file, preserving labels."""
    windows = tokens.unfold(0, net.context + 1, STRIDE * net.context)
    if not len(windows):
        raise ValueError("validation section too short")
    count = 0
    hits = 0
    loss = 0.0
    for block in windows.split(32):
        logits = net(block[:, :-1]).flatten(0, 1)
        labels = block[:, 1:].flatten()
        loss += F.cross_entropy(logits, labels, reduction="none").double().sum().item()
        hits += (logits.argmax(-1) == labels).sum().item()
        count += len(labels)
    return {**metrics(loss / count, hits / count), "targets": count, "correct": hits}


def checkpoint_scores(folder, config, validation, *, partial=False):
    """Compute each supplementary score only once for a given weight file."""
    steps = config["steps"]
    rows = []
    for seed in config["seeds"]:
        for name in config["activations"]:
            for step in sorted({steps // 4, steps * 3 // 4, steps} - {0}):
                suffix = "" if step == steps else f"-step{step}"
                stem = f"{name}-{seed}{suffix}"
                weights = folder / f"{stem}.pt"
                if partial and not weights.is_file():
                    continue
                stamp = folder / f"{stem}-validation.json"
                digest = hashlib.sha256(weights.read_bytes()).hexdigest()
                row = load(stamp) if stamp.is_file() else {}
                if row.get("weights_sha256") != digest:
                    model = CharLM(
                        config["vocab"], ACTIVATIONS[name], **config["model"]
                    )
                    model.load_state_dict(
                        torch.load(weights, map_location="cpu", weights_only=True)
                    )
                    result = spaced_validation(model.eval(), validation)
                    row = {
                        "name": name,
                        "seed": seed,
                        "step": step,
                        "weights_sha256": digest,
                        "validation": result,
                    }
                    store(stamp, row)
                    print(
                        stem, "spaced validation", round(result["bpc"], 5), flush=True
                    )
                    del model
                rows.append(row)
    return rows


def run(folder, cache, *, watch=False):
    torch.set_num_threads(1)
    cfg = load(folder / "config.json")
    if cfg["hashes"] != HASHES:
        raise ValueError("unknown corpus")
    alphabet = "".join(sorted(set(text(cache, "train"))))
    validation = encode(text(cache, "valid"), alphabet)
    records = [
        folder / f"{name}-{s}.json" for s in cfg["seeds"] for name in cfg["activations"]
    ]
    if watch:
        # Only evaluate when new snapshots are available. Final scores do
        # not change the training schedule or checkpoint selection.
        previous = set()
        while not all(p.is_file() for p in records):
            current = {p for p in folder.glob("*.pt") if not p.stem.endswith("-resume")}
            if current != previous:
                checkpoint_scores(folder, cfg, validation, partial=True)
                if any(p.with_suffix(".pt") in current for p in records):
                    checks(folder, cache, partial=True)
                previous = current
            time.sleep(10)
    rows = checkpoint_scores(folder, cfg, validation)
    store(folder / "validation.json", {"block_stride": STRIDE, "runs": rows})
    report = checks(folder, cache)
    for name, row in report["mean"].items():
        print(name, row["test"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/scale/run"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/wiki/data"))
    parser.add_argument(
        "--watch",
        action="store_true",
        help="follow an active run until all final checkpoints exist",
    )
    args = parser.parse_args()
    run(args.folder, args.cache, watch=args.watch)


if __name__ == "__main__":
    main()
