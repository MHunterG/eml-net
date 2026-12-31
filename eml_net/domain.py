"""Numerical preflight for scalar EML activations used by the language model."""

import math

import torch

from .trees import EMLTree


def log_boundaries(tree: EMLTree) -> list[float]:
    """Solve log-argument = 0 along paths with one variable child at each step.

    Inspired by NEMS' inverse probes (00df161). Invert either side recursively.
    A node depending on x through both children ends that path. This deliberately
    incomplete test must not be used as a certificate of a global domain.
    """
    if tree.fuse or "y" in tree.rpn:
        raise ValueError("use an unfused unary tree")
    constants = [1.0, None, None]
    for left, right, _ in tree.ops:
        a, b = constants[left], constants[right]
        if b is not None and b <= 0:
            raise ValueError("constant outside the real logarithm domain")
        constants.append(
            math.exp(a) - math.log(b) if a is not None and b is not None else None
        )

    roots = set()
    for _, node, _ in tree.ops:
        target = 0.0
        while node >= 3:
            left, right, _ = tree.ops[node - 3]
            a, b = constants[left], constants[right]
            if a is not None and b is None:
                # log(right) = exp(left) - target
                z = math.exp(a) - target
                if not -700 < z < 700:
                    break
                node, target = right, math.exp(z)
            elif b is not None and a is None:
                z = target + math.log(b)
                if z <= 0:
                    break
                node, target = left, math.log(z)
            else:
                break
        if node == 1:
            roots.add(target)
    return sorted(roots)


def preflight(word: str) -> dict:
    """Check the actual fp32 program and its derivatives against float64."""
    tree = EMLTree(word)
    roots = log_boundaries(tree)
    if any(-8 <= root <= 8 for root in roots):
        raise ValueError("log boundary in [-8, 8]")
    points = torch.linspace(-8, 8, 1025, dtype=torch.float64)

    def sample(x):
        x = x.requires_grad_()
        value = tree(x)
        (slope,) = torch.autograd.grad(value.sum(), x)
        return torch.stack([value.detach(), slope])

    ref = sample(points)
    actual = sample(points.float()).double()
    if not torch.isfinite(actual).all() or not torch.allclose(
        actual, ref, rtol=1e-4, atol=1e-4
    ):
        raise FloatingPointError("unstable fp32 value or derivative")
    return {"boundaries": roots, "probe_max_error": (actual - ref).abs().max().item()}
