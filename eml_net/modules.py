"""Small networks with scalar forward arithmetic expressed as EML trees."""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Literal

import torch
from torch import Tensor, nn

from . import formulas
from .trees import EMLTree


class Bump(nn.Module):
    """Ordinary PyTorch implementation of the 15-token activation."""

    def forward(self, x: Tensor) -> Tensor:
        return math.e / (x.exp() - x)


class AffineBump(nn.Module):
    """Output reflection, shift and scale of Bump, selected on Digits."""

    def forward(self, x: Tensor) -> Tensor:
        scale = math.exp(1 / math.expm1(math.e))
        return math.e - (scale * math.e) / (x.exp() - x)


class NegAffineBump(AffineBump):
    """The sign-reversed word selected in two of the five outer folds."""

    def forward(self, x: Tensor) -> Tensor:
        return -super().forward(x)


class LogBump(nn.Module):
    """Distinct-shape search result. Real only for x < exp(e)."""

    def forward(self, x: Tensor) -> Tensor:
        return math.e / (x.exp() - x) - (math.exp(math.e) - x).log()


class LogGap(nn.Module):
    """The character search winner. The offset is implied by its EML tree."""

    offset = -math.log(math.e - math.log(math.exp(math.e) - math.e)) / math.exp(math.e)

    def forward(self, x: Tensor) -> Tensor:
        return -((x.exp() - x).reciprocal() + self.offset).log()


class EMLLinear(nn.Module):
    """Use a trainable weight bank, elementwise EML products and a balanced sum."""

    def __init__(
        self, source: nn.Linear, *, fuse: bool = False, check_finite: bool = True
    ):
        super().__init__()
        if source.in_features == 0:
            raise ValueError("EMLLinear needs at least one input feature")
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = source.weight
        self.bias = source.bias
        self.mul = EMLTree(formulas.MUL, fuse=fuse, check_finite=check_finite)
        self.add = EMLTree(formulas.ADD, fuse=fuse, check_finite=check_finite)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim == 0 or x.shape[-1] != self.in_features:
            raise ValueError(f"expected last dimension {self.in_features}")
        items = self.mul(x.unsqueeze(-2), self.weight)
        while items.shape[-1] > 1:
            pairs = items.shape[-1] // 2
            sums = self.add(items[..., :pairs], items[..., pairs : 2 * pairs])
            if items.shape[-1] % 2:
                sums = torch.cat((sums, items[..., -1:]), dim=-1)
            items = sums
        result = items.squeeze(-1)
        return self.add(self.bias, result) if self.bias is not None else result


_ACTIVATIONS = {
    nn.Sigmoid: formulas.SIGMOID,
    nn.Tanh: formulas.TANH,
    Bump: formulas.BUMP,
    AffineBump: formulas.AFFINE_BUMP,
    NegAffineBump: formulas.NEG_AFFINE_BUMP,
    LogBump: formulas.LOG_BUMP,
    LogGap: formulas.LOG_GAP,
    nn.SiLU: formulas.SILU,
}


def _rewrite(model, transform):
    # Work on an independent graph. Shared submodules and tied parameters
    # must stay shared even when a Sequential references them multiple times.
    memo = {}

    def visit(layer, path):
        if layer in memo:
            return memo[layer]
        if type(layer) is nn.Sequential:
            result = layer
            for name, child in list(layer._modules.items()):
                setattr(result, name, visit(child, f"{path}.{name}"))
        elif type(layer) in (nn.Identity, nn.Flatten):
            result = layer
        else:
            result = transform(layer)
            if result is None:
                raise TypeError(f"unsupported module at {path}: {layer!r}")
            result.train(layer.training)
        memo[layer] = result
        return result

    return visit(deepcopy(model), "model")


def convert(
    model: nn.Module,
    *,
    mode: Literal["full", "activation", "linear"] = "full",
    fuse: bool = False,
    check_finite: bool = True,
) -> nn.Module:
    """Copy the model and expand all, only activation, or only linear layers.

    The default checks each node. Disable these checks only for profiling
    inputs already checked with the same weights and arithmetic.
    """
    if mode not in ("full", "activation", "linear"):
        raise ValueError(f"unknown conversion mode {mode!r}")

    def expand(layer):
        if type(layer) is nn.Linear:
            if mode == "activation":
                return layer
            return EMLLinear(layer, fuse=fuse, check_finite=check_finite)
        if type(layer) is EMLTree:
            if mode == "linear":
                return layer
            rpn = layer.rpn
        elif type(layer) in _ACTIVATIONS and not getattr(layer, "inplace", False):
            if mode == "linear":
                return layer
            rpn = _ACTIVATIONS[type(layer)]
        else:
            return None
        return EMLTree(rpn, fuse=fuse, check_finite=check_finite)

    return _rewrite(model, expand)


def to_torch(model: nn.Module) -> nn.Module:
    """Lower only the exact known templates back to ordinary PyTorch kernels."""

    def lower(layer):
        if type(layer) is nn.Linear or type(layer) in _ACTIVATIONS:
            return layer
        if type(layer) is EMLLinear:
            if layer.mul.rpn != formulas.MUL or layer.add.rpn != formulas.ADD:
                raise ValueError("unrecognized EMLLinear arithmetic")
            linear = nn.Linear(
                layer.in_features,
                layer.out_features,
                bias=layer.bias is not None,
                device="meta",
            )
            linear.weight = layer.weight
            linear.bias = layer.bias
            return linear
        if type(layer) is EMLTree:
            for cls, rpn in _ACTIVATIONS.items():
                if layer.rpn == rpn:
                    return cls()
        return None

    return _rewrite(model, lower)
