import json

import pytest
import torch

from eml_net import Bump, EMLTree, formulas


@pytest.mark.parametrize("word", ["", "E", "xE", "xx", "xyEE", "x2E", "x y E"])
def test_invalid_word(word):
    with pytest.raises(ValueError):
        EMLTree(word)


def test_input_checks():
    tree = EMLTree("xyE")
    with pytest.raises(TypeError):
        tree(torch.tensor(1))
    with pytest.raises(ValueError, match="two inputs"):
        tree(torch.tensor(1.0))
    with pytest.raises(ValueError, match="dtype"):
        tree(torch.tensor(1.0), torch.tensor(1.0).double())
    with pytest.raises(FloatingPointError):
        tree(torch.tensor(0.0), torch.tensor(-1.0))
    with pytest.raises(FloatingPointError):
        tree(torch.tensor(-torch.inf), torch.tensor(1.0))


def test_tree_and_intermediate_overflow():
    # exp(e - log(exp(x))) would mask an intermediate infinity at x=1000.
    x = torch.tensor([1000.0], dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="instruction"):
        EMLTree("1x1EE1E")(x)
    torch.testing.assert_close(EMLTree("1x1EE1E", fuse=True)(x), torch.zeros_like(x))


def test_repeated_subtrees_and_constants():
    x = torch.tensor([0.3, 1.2], dtype=torch.float64)
    assert len(EMLTree("x1Ex1EE").ops) == 2
    torch.testing.assert_close(EMLTree("x1Ex1EE")(x), x.exp().exp() - x)
    torch.testing.assert_close(EMLTree("1")(x), torch.ones_like(x))


@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize(
    "word,reference",
    [
        (formulas.SIGMOID, torch.sigmoid),
        (formulas.SILU, torch.nn.functional.silu),
        (formulas.TANH, torch.tanh),
        (formulas.BUMP, Bump()),
    ],
)
def test_unary_values_and_derivatives(word, reference, fuse):
    x = torch.linspace(-4.0, 4.0, 513, dtype=torch.float64, requires_grad=True)
    actual, expected = EMLTree(word, fuse=fuse)(x), reference(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)
    (a,) = torch.autograd.grad(actual.sum(), x)
    (b,) = torch.autograd.grad(expected.sum(), x)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-10)


@pytest.mark.parametrize("fuse", [False, True])
@pytest.mark.parametrize(
    "word,ref", [(formulas.MUL, torch.mul), (formulas.ADD, torch.add)]
)
def test_binary_values_and_partial_derivatives(word, ref, fuse):
    a = torch.linspace(-1.5, 1.5, 17, dtype=torch.float64, requires_grad=True)
    b = torch.linspace(-1.0, 1.0, 13, dtype=torch.float64, requires_grad=True)[:, None]
    result = EMLTree(word, fuse=fuse)(a, b)
    loss_weights = (
        torch.arange(result.numel(), dtype=a.dtype).reshape_as(result) / result.numel()
    )
    expected = ref(a, b)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-11)
    torch.testing.assert_close(
        torch.autograd.grad(result, (a, b), loss_weights),
        torch.autograd.grad(expected, (a, b), loss_weights),
        atol=1e-10,
        rtol=0,
    )


def test_large_partial_sums():
    x = torch.tensor([10.0, 14.0, -10.0], dtype=torch.float64)
    y = torch.tensor([3.0, -4.0, 2.0], dtype=x.dtype)
    torch.testing.assert_close(EMLTree(formulas.ADD)(x, y), x + y)


def test_dense_k_report(tmp_path):
    path = tmp_path / "run.json"
    assert formulas.BUMP == "111E1EExx1EEE1E"
    path.write_text(
        json.dumps(
            {
                "arity": 1,
                "records": [{"rpn": ""}, {"rpn": formulas.BUMP}, {"rpn": "xyE"}],
            }
        )
    )
    t = EMLTree.from_dense_k(path, index=1)
    x = torch.linspace(-6, 6, 129, dtype=torch.float64)
    torch.testing.assert_close(t(x), Bump()(x))
    with pytest.raises(ValueError, match="no candidate"):
        EMLTree.from_dense_k(path)
    with pytest.raises(ValueError, match="binary word"):
        EMLTree.from_dense_k(path, index=2)
