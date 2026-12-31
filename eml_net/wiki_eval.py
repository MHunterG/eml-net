"""Score final checkpoints on every WikiText-2 test target, on one CPU thread."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

import torch
from torch.nn import functional as F

from .language import metrics
from .transformer import CharLM, sections
from .wiki import ACTIVATIONS, HASHES, encode, store, text


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(folder, config, name, seed):
    model = CharLM(config["vocab"], ACTIVATIONS[name], **config["model"])
    state = torch.load(
        folder / f"{name}-{seed}.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    return model.eval()


def targets(content):
    """Report a second score excluding just the five target characters of each <unk>."""
    mask = torch.ones(len(content), dtype=torch.bool)
    for match in re.finditer("<unk>", content):
        mask[match.start() : match.end()] = False
    return mask[1:]


@torch.inference_mode()
def score(model, tokens, mask):
    if len(mask) != len(tokens) - 1 or not mask.any():
        raise ValueError("invalid test mask")
    losses = []
    correct = []
    for x, y in sections(tokens, model.context):
        logits = model(x).flatten(0, 1)[: len(y)]
        losses.append(F.cross_entropy(logits, y, reduction="none"))
        correct.append(logits.argmax(-1) == y)
    loss = torch.cat(losses).double()
    hits = torch.cat(correct)

    def report(values, ok):
        return {
            **metrics(values.mean().item(), ok.sum().item() / len(values)),
            "targets": len(values),
            "correct": ok.sum().item(),
        }

    return {"test": report(loss, hits), "without_unk": report(loss[mask], hits[mask])}


def summarize(config, rows):
    """Keep failures in the record and compare only complete sets of seeds."""
    table = {}
    for name in config["activations"]:
        runs = [r for r in rows if r["name"] == name and "test" in r]
        if sorted(r["seed"] for r in runs) != sorted(config["seeds"]):
            continue
        table[name] = {
            section: {
                key: mean(r[section][key] for r in runs)
                for key in ("bpc", "loss", "accuracy", "perplexity")
            }
            for section in ("test", "without_unk")
        }
    return table


def checks(folder, cache, *, partial=False):
    torch.set_num_threads(1)
    config = load(folder / "config.json")
    if config["hashes"] != HASHES:
        raise ValueError("different source files")
    alphabet = "".join(sorted(set(text(cache, "train"))))
    content = text(cache, "test")
    tokens = encode(content, alphabet)
    mask = targets(content)
    rows = []
    for seed in config["seeds"]:
        for name in config["activations"]:
            stem = f"{name}-{seed}"
            record = folder / f"{stem}.json"
            if not record.exists() and partial:
                continue
            row = load(record)
            if (row["name"], row["seed"]) != (name, seed):
                raise ValueError(f"mismatched run {stem}")
            rows.append(row)
            if "failure" in row:
                continue
            if row["history"][-1]["step"] != config["steps"]:
                raise ValueError(f"unfinished run {stem}")
            digest = hashlib.sha256((folder / f"{stem}.pt").read_bytes()).hexdigest()
            path = folder / f"{stem}-scores.json"
            saved = load(path) if path.exists() else {}
            if saved.get("weights_sha256") != digest:
                model = checkpoint(folder, config, name, seed)
                try:
                    scores = score(model, tokens, mask)
                except FloatingPointError as error:
                    scores = {"failure": str(error)}
                saved = {"weights_sha256": digest, **scores}
                store(path, saved)
                print(stem, saved.get("test", saved.get("failure")), flush=True)
            row.update(saved)
        if len({r["init_sha256"] for r in rows if r["seed"] == seed}) > 1:
            raise ValueError(f"unequal initial weights for seed {seed}")
    if not partial:
        report = {
            "config": config,
            "test_chars": len(content),
            "test_unk": content.count("<unk>"),
            "score_device": "cpu",
            "runs": rows,
            "mean": summarize(config, rows),
        }
        store(folder / "results.json", report)
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/wiki/run"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/wiki/data"))
    parser.add_argument(
        "--partial",
        action="store_true",
        help="cache only the completed runs during training",
    )
    args = parser.parse_args()
    result = checks(args.folder, args.cache, partial=args.partial)
    if result:
        for name, values in result["mean"].items():
            print(
                f"{name:12} {values['test']['bpc']:.4f} bpc, {values['test']['accuracy']:.2%}"
            )


if __name__ == "__main__":
    main()
