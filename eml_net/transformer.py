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
    def __init__(self, activation):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, WIDTH * 2),
            activation,
            nn.Linear(WIDTH * 2, WIDTH),
        )

    def forward(self, x):
        batch, time, width = x.shape
        q, k, v = (
            self.qkv(self.norm(x))
            .view(batch, time, 3, HEADS, width // HEADS)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.project(attn.transpose(1, 2).reshape(batch, time, width))
        return x + self.ff(x)


class CharLM(nn.Module):
    """Only the feed-forward activation is replaced in each residual block."""

    def __init__(self, vocab: int, activation):
        super().__init__()
        self.tokens = nn.Embedding(vocab, WIDTH)
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        self.blocks = nn.Sequential(*(Block(activation()) for _ in range(LAYERS)))
        self.output = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, vocab))

    def forward(self, ids):
        positions = torch.arange(ids.size(1), device=ids.device)
        x = self.tokens(ids) + self.positions(positions)
        return self.output(self.blocks(x))


def eml_activation(word):
    return lambda: EMLTree(word)


def batches(tokens, steps, seed, batch_size=8):
    """Draw starts using a generator independent of model construction."""
    if len(tokens) <= CONTEXT:
        raise ValueError("need more than one context of training text")
    gen = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(tokens) - CONTEXT, (steps, batch_size, 1), generator=gen)
    offsets = torch.arange(CONTEXT + 1)
    for start in starts:
        samples = tokens[start + offsets]
        yield samples[:, :-1], samples[:, 1:]


def sections(tokens):
    """Cover every next-character pair once and keep padding out of the labels."""
    if len(tokens) < 2:
        raise ValueError("empty evaluation section")
    for start in range(0, len(tokens) - 1, 32 * CONTEXT):
        section = tokens[:-1][start : start + 32 * CONTEXT]
        x = F.pad(section, (0, (-len(section)) % CONTEXT)).view(-1, CONTEXT)
        yield x, tokens[start + 1 : start + 1 + len(section)]


@torch.inference_mode()
def evaluate(model, tokens):
    loss = correct = count = 0
    for x, labels in sections(tokens):
        logits = model(x).flatten(0, 1)[: len(labels)]
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        correct += (logits.argmax(-1) == labels).sum().item()
        count += len(labels)
    return loss / count, correct / count
