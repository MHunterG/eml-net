"""Longer paired WikiText-2 runs. Resume at the last validation checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from .language import metrics
from .transformer import CharLM, batches, evaluate
from .wiki import ACTIVATIONS, BATCH, HASHES, SEEDS, encode, store, text
from .wiki_eval import load

SHAPE = {"width": 512, "layers": 5, "heads": 8, "context": 96}
PAIR = ("GELU", "AffineBump")
STEPS = 8000
PEAK = 0.00075


def rate(step, steps=STEPS):
    """5% of the decay cycle for warmup, then cosine and a fixed final quarter."""
    end = max(1, steps * 3 // 4)
    warmup = max(1, end // 20)
    if step <= warmup:
        return PEAK * step / warmup
    if step >= end:
        return PEAK / 10
    return PEAK * (0.55 + 0.45 * math.cos(math.pi * (step - warmup) / (end - warmup)))


def points(steps):
    return sorted(
        {max(1, steps * i // 8) for i in range(1, 9)}
        | {max(1, steps // 16), max(1, 3 * steps // 16)}
    )


def save_weights(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def run_model(folder, config, train, valid, name, seed):
    tag = f"{name}-{seed}"
    record = folder / f"{tag}.json"
    weights = folder / f"{tag}.pt"
    resume = folder / f"{tag}-resume.pt"
    if record.exists() and weights.exists():
        return
    torch.manual_seed(seed)
    net = CharLM(config["vocab"], ACTIVATIONS[name], **config["model"])
    init = hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    ).hexdigest()
    device = config["device"]
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=PEAK, weight_decay=0.01)
    row = {
        "name": name,
        "seed": seed,
        "params": sum(p.numel() for p in net.parameters()),
        "init_sha256": init,
        "history": [],
    }
    steps = config["steps"]
    completed = 0
    elapsed = 0.0
    if resume.exists():
        state = torch.load(resume, weights_only=True, map_location="cpu")
        if (
            state["config"] != config
            or state["tag"] != tag
            or state["init_sha256"] != init
        ):
            raise ValueError(f"{tag}: checkpoint configuration mismatch")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        row["history"] = state["history"]
        completed = row["history"][-1]["step"]
        elapsed = row["history"][-1]["train_s"]
        del state
        print(tag, "resuming", completed, flush=True)
    windows = batches(train, steps, seed + 5000, config["batch"], context=net.context)
    marks = points(steps)
    print(tag, row["params"], "parameters", init[:12], flush=True)
    # No dropout. Replaying only the integer offset generator restores the
    # identical input stream without rerunning any training.
    for _ in range(completed):
        next(windows)
    started = perf_counter()
    for i, (x, y) in enumerate(windows, completed + 1):
        opt.param_groups[0]["lr"] = rate(i, steps)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(net(x.to(device)).flatten(0, 1), y.to(device).flatten())
        loss.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if not math.isfinite(norm.item()):
            raise FloatingPointError(f"{tag}: nonfinite gradient at {i}")
        if i not in marks:
            continue
        elapsed += perf_counter() - started
        net.eval()
        val = metrics(*evaluate(net, valid))
        row["history"].append(
            {"step": i, "lr": rate(i, steps), "validation": val, "train_s": elapsed}
        )
        print(
            tag,
            i,
            "val BPC",
            round(val["bpc"], 5),
            "acc",
            round(val["accuracy"], 5),
            "train seconds",
            round(elapsed, 2),
            flush=True,
        )
        if i < steps:
            if i in (steps // 4, steps * 3 // 4):
                save_weights(folder / f"{tag}-step{i}.pt", net.state_dict())
            save_weights(
                resume,
                {
                    "config": config,
                    "tag": tag,
                    "init_sha256": init,
                    "model": net.state_dict(),
                    "opt": opt.state_dict(),
                    "history": row["history"],
                },
            )
            store(folder / f"{tag}-progress.json", row)
        net.train()
        started = perf_counter()
    save_weights(weights, net.cpu().state_dict())
    store(record, row)
    resume.unlink(missing_ok=True)
    (folder / f"{tag}-progress.json").unlink(missing_ok=True)


def train_all(folder, cache, device, steps=STEPS):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.set_num_threads(1)
    folder.mkdir(parents=True, exist_ok=True)
    content = text(cache, "train")
    alphabet = "".join(sorted(set(content)))
    train = encode(content, alphabet)
    valid = encode(text(cache, "valid"), alphabet)[: 192 * SHAPE["context"] + 1].to(
        device
    )
    config = {
        "model": SHAPE,
        "vocab": len(alphabet),
        "steps": steps,
        "batch": BATCH,
        "seeds": list(SEEDS),
        "activations": list(PAIR),
        "hashes": HASHES,
        "device": device,
        "torch": str(torch.__version__),
        "train_chars": len(train),
        "validation_targets": len(valid) - 1,
        "peak": PEAK,
        "decay_end": steps * 3 // 4,
        "window_seed_offset": 5000,
    }
    path = folder / "config.json"
    if path.exists() and load(path) != config:
        raise ValueError("experiment configuration changed, choose a fresh directory")
    store(path, config)
    for i, seed in enumerate(SEEDS):
        for name in PAIR if i % 2 == 0 else PAIR[::-1]:
            run_model(folder, config, train, valid, name, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("artifacts/scale/run"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/wiki/data"))
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    parser.add_argument("--steps", type=int, default=STEPS)
    args = parser.parse_args()
    train_all(args.out, args.cache, args.device, args.steps)


if __name__ == "__main__":
    main()
