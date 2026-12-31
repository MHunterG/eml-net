"""Differentiable evaluator for the 1xyE interchange format used by NEMS."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn


class EMLTree(nn.Module):
    """Compile a postfix word once, sharing identical subtrees.

    With fuse=True only E(a, E(b, 1)) is lowered to exp(a) - b. This is
    valid over the reals and avoids materialising exp(b) just to take log.
    """

    def __init__(self, rpn: str, *, fuse: bool = False, check_finite: bool = True):
        super().__init__()
        self.rpn = rpn
        self.fuse = fuse
        self.check_finite = check_finite
        # The first three slots are reserved for 1, x and y.
        nodes = []
        seen = {}
        stack = []
        for pos, token in enumerate(rpn):
            if token in "1xy":
                stack.append("1xy".index(token))
            elif token == "E" and len(stack) >= 2:
                right, left = stack.pop(), stack.pop()
                key = (left, right)
                if key not in seen:
                    seen[key] = 3 + len(nodes)
                    nodes.append(key)
                stack.append(seen[key])
            else:
                raise ValueError(f"invalid EML token {token!r} at offset {pos}")
        if len(stack) != 1:
            raise ValueError("expected one complete EML tree")

        # Generate only reachable instructions, including after fusion.
        slots = {0: 0, 1: 1, 2: 2}
        self.ops = []

        def emit(ref):
            if ref not in slots:
                a, b = nodes[ref - 3]
                direct = fuse and b >= 3 and nodes[b - 3][1] == 0
                if direct:
                    b = nodes[b - 3][0]
                left, right = emit(a), emit(b)
                slots[ref] = 3 + len(self.ops)
                self.ops.append((left, right, direct))
            return slots[ref]

        self.output = emit(stack[0])

    @classmethod
    def from_dense_k(cls, path: str | Path, index: int = 0, **kwargs):
        """Read one candidate from a NEMS Dense-K JSON report."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        record = data["records"][index]
        if not record["rpn"]:
            raise ValueError(f"no candidate at index {index}")
        if data["arity"] == 1 and "y" in record["rpn"]:
            raise ValueError("binary word in unary report")
        return cls(record["rpn"], **kwargs)

    def extra_repr(self):
        return f"K={len(self.rpn)}, instructions={len(self.ops)}, fuse={self.fuse}, check_finite={self.check_finite}"

    def forward(self, x: Tensor, y: Tensor | None = None) -> Tensor:
        if not x.is_floating_point():
            raise TypeError("expected real floating-point inputs")
        if "y" in self.rpn and y is None:
            raise ValueError("this EML tree needs two inputs")
        if y is not None and (x.device != y.device or x.dtype != y.dtype):
            raise ValueError("x and y must share dtype and device")
        if self.check_finite and (
            not torch.isfinite(x).all()
            or (y is not None and not torch.isfinite(y).all())
        ):
            raise FloatingPointError("non-finite input")
        values = [x.new_ones(()), x, y]
        for i, (left, right, direct) in enumerate(self.ops):
            b = values[right]
            node = values[left].exp() - (b if direct else b.log())
            if self.check_finite and not torch.isfinite(node).all():
                raise FloatingPointError(
                    f"non-finite EML value at instruction {i} of K={len(self.rpn)}. "
                    "Check log domains and input scale, try float64 or fuse=True"
                )
            values.append(node)
        output = values[self.output]
        shape = x.shape if y is None else torch.broadcast_shapes(x.shape, y.shape)
        return output.expand(shape)
