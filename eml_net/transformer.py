"""Small causal character model and a fixed Tiny Shakespeare data protocol."""

from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F

from . import EMLTree

URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt"
)
SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
CONTEXT = 48
WIDTH = 48
HEADS = 4
LAYERS = 2


def corpus(path: Path):
    """Fetch once. Check the same digest on cached and fresh reads."""
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=40) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Tiny Shakespeare checksum mismatch: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return split_text(data.decode("ascii"))


def split_text(text):
    """Keep contiguous 90/5/5 sections. Infer the alphabet from training only."""
    a, b = len(text) * 9 // 10, len(text) * 19 // 20
    alphabet = "".join(sorted(set(text[:a])))
    ids = {c: i for i, c in enumerate(alphabet)}
    tokens = torch.tensor([ids[c] for c in text], dtype=torch.long)
    return alphabet, tokens[:a], tokens[a:b], tokens[b:]


class Block(nn.Module):
    def __init__(self, activation, width=WIDTH, heads=HEADS):
        super().__init__()
        if heads <= 0 or width <= 0 or width % heads:
            raise ValueError("width must be a positive multiple of heads")
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            activation,
            nn.Linear(width * 2, width),
        )

    def forward(self, x):
        batch, time, width = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(batch, time, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(attn.transpose(1, 2).reshape(batch, time, width))
        return x + self.ff(x)


class CharLM(nn.Module):
    """Only the feed-forward activation is replaced in each residual block."""

    def __init__(
        self,
        vocab: int,
        activation,
        *,
        width=WIDTH,
        layers=LAYERS,
        heads=HEADS,
        context=CONTEXT,
    ):
        super().__init__()
        if context < 1 or layers < 1:
            raise ValueError("context and layers must be positive")
        self.context = context
        self.tokens = nn.Embedding(vocab, width)
        self.positions = nn.Embedding(context, width)
        self.blocks = nn.Sequential(
            *(Block(activation(), width, heads) for _ in range(layers))
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, vocab))

    def forward(self, ids):
        if ids.size(1) > self.context:
            raise ValueError("sequence exceeds model context")
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        return self.output(self.blocks(x))


def eml_activation(word):
    return lambda: EMLTree(word)


def batches(tokens, steps, seed, batch_size=8, *, context=CONTEXT):
    """Draw starts using a generator independent of model construction."""
    if len(tokens) <= context:
        raise ValueError("need more than one context of training text")
    gen = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(tokens) - context, (steps, batch_size, 1), generator=gen)
    offsets = torch.arange(context + 1)
    for start in starts:
        samples = tokens[start + offsets]
        yield samples[:, :-1], samples[:, 1:]


def sections(tokens, context=CONTEXT):
    """Cover every next-character pair once and keep padding out of the labels."""
    if len(tokens) < 2:
        raise ValueError("empty evaluation section")
    for start in range(0, len(tokens) - 1, 32 * context):
        section = tokens[:-1][start : start + 32 * context]
        x = F.pad(section, (0, (-len(section)) % context)).view(-1, context)
        yield x, tokens[start + 1 : start + 1 + len(section)]


@torch.inference_mode()
def evaluate(model, tokens):
    loss = correct = count = 0
    for x, labels in sections(tokens, model.context):
        logits = model(x).flatten(0, 1)[: len(labels)]
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
        count += len(labels)
    return loss / count, correct / count
