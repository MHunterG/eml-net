"""Small networks with scalar forward arithmetic expressed as EML trees."""

from __future__ import annotations

import math
from copy import deepcopy

import torch
from torch import Tensor, nn

from . import formulas
from .trees import EMLTree


class Bump(nn.Module):
    """Ordinary PyTorch implementation of the 15-token activation."""

    def forward(self, x: Tensor) -> Tensor:
        return math.e / (x.exp() - x)


class EMLLinear(nn.Module):
    """Use a trainable weight bank, elementwise EML products and a balanced sum."""

    def __init__(self, source: nn.Linear, *, fuse: bool = False):
        super().__init__()
        if source.in_features == 0:
            raise ValueError("EMLLinear needs at least one input feature")
        self.in_features = source.in_features
        self.out_features = source.out_features
        self.weight = source.weight
        self.bias = source.bias
        self.mul = EMLTree(formulas.MUL, fuse=fuse)
        self.add = EMLTree(formulas.ADD, fuse=fuse)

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


def convert(model: nn.Module, *, fuse: bool = False) -> nn.Module:
    """Replace supported layers in a copy. Fail on any unrecognized operation."""

    def expand(layer):
        if type(layer) is nn.Linear:
            return EMLLinear(layer, fuse=fuse)
        if type(layer) in _ACTIVATIONS and not getattr(layer, "inplace", False):
            return EMLTree(_ACTIVATIONS[type(layer)], fuse=fuse)
        return None

    return _rewrite(model, expand)


def to_torch(model: nn.Module) -> nn.Module:
    """Lower only the exact known templates back to ordinary PyTorch kernels."""

    def lower(layer):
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
