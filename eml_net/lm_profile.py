"""Measure language-model inference and compare EML execution modes on saved weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from . import EMLTree, to_torch
from .language import BATCH, CONTROLS, save
from .transformer import CONTEXT, CharLM, corpus, eml_activation, sections


def restore(folder, vocab, name, seed, activation):
    model = CharLM(vocab, activation)
    model.load_state_dict(
        torch.load(folder / f"{name}-{seed}.pt", map_location="cpu", weights_only=True)
    )
    return model.eval()


@torch.inference_mode()
def time_models(models, x):
    """Fixed teacher-forced input. Rotate the first model on each pass."""
    names = list(models)
    times = {name: [] for name in names}
    for i in range(35):
        j = i % len(names)
        for name in names[j:] + names[:j]:
            start = perf_counter_ns()
            models[name](x)
            duration = (perf_counter_ns() - start) * 1e-6
            if i >= 5:
                times[name].append(duration)
    return {name: median(rows) for name, rows in times.items()}


@torch.inference_mode()
def check_modes(models, test):
    """Compare every unpadded position with the checked selected model."""
    rows = {name: {"max_logit_error": 0.0, "changed_predictions": 0} for name in models}
    ranges = [[float("inf"), -float("inf")] for _ in models["selected"].blocks]

    def observe(bounds):
        def hook(module, args):
            values = args[0].flatten(0, 1)[:n]
            bounds[0] = min(bounds[0], values.min().item())
            bounds[1] = max(bounds[1], values.max().item())

        return hook

    handles = [
        block.ff[2].register_forward_pre_hook(observe(bounds))
        for block, bounds in zip(models["selected"].blocks, ranges, strict=True)
    ]
    try:
        for x, labels in sections(test, models["selected"].context):
            n = len(labels)
            ref = models["selected"](x).flatten(0, 1)[:n]
            for name, m in models.items():
                if name == "selected":
                    continue
                actual = m(x).flatten(0, 1)[:n]
                if not torch.isfinite(actual).all():
                    raise FloatingPointError(f"non-finite scores for {name}")
                row = rows[name]
                row["max_logit_error"] = max(
                    row["max_logit_error"], (actual - ref).abs().max().item()
                )
                row["changed_predictions"] += (
                    (actual.argmax(1) != ref.argmax(1)).sum().item()
                )
    finally:
        for handle in handles:
            handle.remove()
    return {
        "preactivation_ranges": ranges,
        "compared_targets": len(test) - 1,
        "comparisons": rows,
    }


def run(folder, cache, seed):
    torch.set_num_threads(1)
    word = json.loads((folder / "selection.json").read_text())["winner"]
    alphabet, _, val, test = corpus(cache)

    def selected(activation):
        return restore(folder, len(alphabet), "selected", seed, activation)

    variants = {
        "selected": selected(eml_activation(word)),
        "fused": selected(lambda: EMLTree(word, fuse=True)),
        "fused_unchecked": selected(
            lambda: EMLTree(word, fuse=True, check_finite=False)
        ),
    }
    try:
        direct = type(to_torch(EMLTree(word)))
    except TypeError:
        pass
    else:
        variants["direct"] = selected(direct)
    report = check_modes(variants, test)
    for name in ("GELU", "SiLU", "ReLU"):
        variants[name] = restore(folder, len(alphabet), name, seed, CONTROLS[name])
    sample = val[: BATCH * CONTEXT].view(BATCH, CONTEXT)
    timing = time_models(variants, sample)
    report.update(
        seed=seed, word=word, batch=BATCH, context=CONTEXT, milliseconds=timing
    )
    save(folder / f"profile-{seed}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("artifacts/lm/run"))
    parser.add_argument(
        "--cache", type=Path, default=Path("artifacts/lm/tinyshakespeare.txt")
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.folder, args.cache, args.seed), indent=2))


if __name__ == "__main__":
    main()
