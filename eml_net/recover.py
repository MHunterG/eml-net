"""Recover the demo activation from eight samples using a local NEMS checkout."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import Bump, EMLTree
from .formulas import BUMP


def recover(nems: Path, folder: Path):
    # The solver receives real observations only. Keep the validation grid separate.
    x = np.array([0.42, 0.77, 1.24, 1.667, -0.5, -1.1, -2.4, 2.2])
    samples, report = folder / "samples.npz", folder / "run.json"
    np.savez(samples, x=x, y=(np.e / (np.exp(x) - x))[None, :])
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "experiments.dense_k",
            str(samples),
            str(report),
            "--table-k",
            "15",
            "--max-k",
            "17",
            "--seconds",
            "5",
            "--tolerance",
            "1e-10",
        ],
        cwd=nems,
        check=True,
    )
    tree = EMLTree.from_dense_k(report)
    grid = torch.linspace(-8.0, 8.0, 4097, dtype=torch.float64, requires_grad=True)
    actual, expected = tree(grid), Bump()(grid)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-11)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), grid),
        torch.autograd.grad(expected.sum(), grid),
        rtol=0,
        atol=1e-11,
    )
    print(
        f"{tree.rpn} (K={len(tree.rpn)}), values and derivatives agree on {grid.numel()} inputs"
    )
    print("Matches the Lean-checked BUMP tree:", tree.rpn == BUMP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nems", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as d:
        recover(args.nems, Path(d).resolve())


if __name__ == "__main__":
    main()
