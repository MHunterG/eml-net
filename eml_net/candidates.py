"""Generate unary EML trees and screen their values and derivatives on probes."""

from __future__ import annotations

import numpy as np


def shape_key(v, d):
    """Fingerprint modulo output translation, scaling and sign on the probe grid."""
    centered = v - v.mean()
    scale = centered[np.argmax(abs(centered))]
    if scale == 0:
        raise ValueError("constant has no shape")
    return (np.concatenate((centered, d)) / scale).round(6) + 0.0


def candidates(max_k: int = 21, *, distinct: bool = False) -> list[str]:
    """Grow 1,x,E trees by token count, retaining one representative per signature.

    The filters apply on a finite grid. They are heuristics, not domain proofs.
    A constant or a large subtree can still be useful inside a later activation.
    """
    if not 3 <= max_k <= 23 or max_k % 2 == 0:
        raise ValueError("max_k must be odd and between 3 and 23")
    x = np.linspace(-8.0, 8.0, 65)
    center = abs(x) <= 1

    def signature(values, slopes):
        # Normalize the sign of rounded zero before comparing byte strings.
        return (np.concatenate((values, slopes)).round(7) + 0.0).tobytes()

    leaves = [("1", np.ones_like(x), np.zeros_like(x)), ("x", x, np.ones_like(x))]
    levels = {1: leaves}
    seen = {signature(v, d) for _, v, d in leaves}
    # Only deduplicate *finished* activations by shape. Affine changes
    # inside a subtree can completely change the function of its parent.
    shapes = set()
    if distinct:
        g = np.exp(x) - x
        shapes.add(shape_key(np.e / g, -np.e * np.expm1(x) / g**2).tobytes())
    accepted = []
    for k in range(3, max_k + 1, 2):
        levels[k] = []
        for left_size in range(1, k, 2):
            right_size = k - 1 - left_size
            for left, a, da in levels[left_size]:
                if a.min() < -70 or a.max() > 20:
                    continue
                exp_a = np.exp(a)
                for right, b, db in levels[right_size]:
                    if b.min() <= 1e-14:
                        continue
                    v = exp_a - np.log(b)
                    d = exp_a * da - db / b
                    vmax, dmax = abs(v).max(), abs(d).max()
                    if max(vmax, dmax) > 1e8:
                        continue
                    key = signature(v, d)
                    if key in seen:
                        continue
                    seen.add(key)
                    word = left + right + "E"
                    if k < max_k:
                        levels[k].append((word, v, d))
                    # Prefer bounded outputs, changing slopes and a response
                    # around zero, where the model starts training.
                    if (
                        vmax < 4
                        and dmax < 8
                        and np.ptp(v[center]) > 0.1
                        and np.ptp(d) > 0.05
                    ):
                        if distinct:
                            shape = shape_key(v, d).tobytes()
                            if shape in shapes:
                                continue
                            shapes.add(shape)
                        accepted.append(word)
    return accepted
