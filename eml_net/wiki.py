"""Fixed-activation transfer experiment on the PyTorch WikiText-2 splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import AffineBump, Bump, LogBump, LogGap
from .language import metrics
from .transformer import CharLM, batches, evaluate

BASE = (
    "https://raw.githubusercontent.com/pytorch/examples/"
    "acc295dc7b90714f1bf47f06004fc19a7fe235c4/word_language_model/data/wikitext-2"
)
HASHES = {
    "train": "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f",
    "valid": "f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8",
    "test": "d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0",
}
ACTIVATIONS = {
    "GELU": nn.GELU,
    "LogGap": LogGap,
    "AffineBump": AffineBump,
    "SiLU": nn.SiLU,
    "LogBump": LogBump,
    "ReLU": nn.ReLU,
    "Bump": Bump,
}
SEEDS = (101, 102, 103)
SHAPE = {"width": 192, "layers": 4, "heads": 4, "context": 96}
CONTROL_SHAPE = {**SHAPE, "width": 48, "layers": 2}
CONTROL_NAMES = ("GELU", "LogGap", "AffineBump")
BATCH = 6
STEPS = 2000


def text(cache, split):
    path = cache / f"{split}.txt"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(f"{BASE}/{split}.txt", timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != HASHES[split]:
        raise ValueError(f"WikiText-2 checksum mismatch for {split}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data.decode("utf-8")


def encode(content, alphabet):
    # Only training data defines the vocabulary. Preserve the existing text
    # (including <unk> markers and whitespace) exactly.
    index = {c: i for i, c in enumerate(alphabet)}
    return torch.from_numpy(
        np.fromiter(map(index.__getitem__, content), dtype=np.int64, count=len(content))
    )


def store(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temp.replace(path)


def learning_rate(step, steps):
    warmup = max(1, steps // 20)
    if step <= warmup:
        return 0.0015 * step / warmup
    return 0.00015 + 0.000675 * (
        1 + math.cos(math.pi * (step - warmup) / (steps - warmup))
    )


def train(model, train_tokens, validation, steps, seed, device, log):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    windows = batches(train_tokens, steps, seed + 5000, BATCH, context=model.context)
    history = []
    elapsed = 0.0
    started = perf_counter()
    for i, (x, y) in enumerate(windows, 1):
        optimizer.param_groups[0]["lr"] = learning_rate(i, steps)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x.to(device))
        loss = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten())
        loss.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if not math.isfinite(norm.item()):
            raise FloatingPointError(f"nonfinite gradient at step {i}")
        if i % max(1, steps // 4) == 0 or i == steps:
            elapsed += perf_counter() - started
            model.eval()
            result = metrics(*evaluate(model, validation))
            history.append({"step": i, "validation": result, "train_s": elapsed})
            print(
                log,
                i,
                "val BPC",
                round(result["bpc"], 4),
                "time",
                round(elapsed, 1),
                flush=True,
            )
            model.train()
            started = perf_counter()
    return history


def train_all(folder, cache, device, steps, *, control=False):
    shape = CONTROL_SHAPE if control else SHAPE
    names = list(CONTROL_NAMES if control else ACTIVATIONS)

    data = text(cache, "train")
    alphabet = "".join(sorted(set(data)))
    tokens = encode(data, alphabet)
    valid = encode(text(cache, "valid"), alphabet)[: 192 * shape["context"] + 1].to(
        device
    )
    config = {
        "model": shape,
        "vocab": len(alphabet),
        "steps": steps,
        "batch": BATCH,
        "seeds": list(SEEDS),
        "activations": names,
        "hashes": HASHES,
        "device": device,
        "torch": str(torch.__version__),
        "train_chars": len(tokens),
        "validation_targets": len(valid) - 1,
    }
    config_path = folder / "config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError(
            "experiment configuration changed, choose a fresh output directory"
        )
    store(config_path, config)
    print(config, flush=True)
    for i, seed in enumerate(SEEDS):
        shift = (i * 2) % len(names)
        for name in names[shift:] + names[:shift]:
            tag = f"{name}-{seed}"
            result = folder / f"{tag}.json"
            weights = folder / f"{tag}.pt"
            if result.exists() and weights.exists():
                continue
            torch.manual_seed(seed)
            m = CharLM(len(alphabet), ACTIVATIONS[name], **shape)
            init = hashlib.sha256(
                b"".join(p.detach().numpy().tobytes() for p in m.parameters())
            ).hexdigest()
            row = {
                "name": name,
                "seed": seed,
                "params": sum(p.numel() for p in m.parameters()),
                "init_sha256": init,
            }
            try:
                row["history"] = train(m, tokens, valid, steps, seed, device, tag)
            except FloatingPointError as ex:
                row["failure"] = str(ex)
                print(tag, ex, flush=True)
            else:
                torch.save(m.cpu().state_dict(), weights)
            store(result, row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--control",
        action="store_true",
        help="compare three fixed activations with two 48-wide blocks and the same WikiText-2 windows",
    )
    parser.add_argument("--cache", type=Path, default=Path("artifacts/wiki/data"))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument(
        "--device", default="mps" if torch.backends.mps.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    folder = args.out or Path("artifacts/wiki") / ("control" if args.control else "run")
    folder.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train_all(folder, args.cache, args.device, args.steps, control=args.control)


if __name__ == "__main__":
    main()
