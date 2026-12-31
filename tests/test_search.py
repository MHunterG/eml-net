import csv
from io import StringIO

import pytest
import torch
from torch import nn

from eml_net import (
    AffineBump,
    Bump,
    EMLLinear,
    EMLTree,
    LogBump,
    NegAffineBump,
    convert,
    formulas,
    to_torch,
)
from eml_net.candidates import candidates
from eml_net.demo import classifier
from eml_net.profile import profile
from eml_net.search import NoCandidate, folds, select, split_selection


@pytest.mark.parametrize(
    "mode,linear,activation",
    [
        ("full", EMLLinear, EMLTree),
        ("activation", nn.Linear, EMLTree),
        ("linear", EMLLinear, Bump),
    ],
)
def test_modes(mode, linear, activation):
    source = nn.Sequential(nn.Linear(4, 3), Bump()).double().eval()
    net = convert(source, mode=mode)
    assert type(net[0]) is linear and type(net[1]) is activation
    assert net[0].weight is not source[0].weight
    x = torch.linspace(-1.0, 1.0, 4, dtype=torch.float64)
    torch.testing.assert_close(net(x), source(x))
    torch.testing.assert_close(to_torch(net)(x), source(x))


def test_mode_validation_and_optional_checks():
    with pytest.raises(ValueError, match="mode"):
        convert(classifier(), mode="typo")
    checked = convert(LogBump())
    x = torch.tensor([16.0], dtype=torch.float64)
    with pytest.raises(FloatingPointError):
        checked(x)
    assert not torch.isfinite(convert(LogBump(), check_finite=False)(x)).all()


def test_matched_profile():
    torch.set_num_threads(1)
    net = classifier()
    net[1] = EMLTree(formulas.AFFINE_BUMP)
    scores = profile(
        net, torch.zeros((2, 64), dtype=torch.float64), torch.tensor([0, 1])
    )
    assert len(scores) == 10
    assert {
        "activation",
        "full",
        "direct",
        "linear",
        "full_fused_unchecked",
    } <= scores.keys()
    for r in scores.values():
        assert r["changed_predictions"] == 0 and r["max_logit_error"] < 1e-10
    net[1] = EMLTree("x1E")
    custom = profile(net, torch.zeros((1, 64), dtype=torch.float64), torch.tensor([1]))
    assert "direct" not in custom and "linear" not in custom
    assert custom["full"]["max_logit_error"] < 1e-10


@pytest.mark.parametrize(
    "activation,word",
    [
        (AffineBump, "1111E11EEExx1EEE1E1EE"),
        (NegAffineBump, "111E11EEExx1EEE11E1EE"),
        (LogBump, "111E1EExx1EEE11Ex1EEE"),
    ],
)
def test_discovered_words_and_gradients(activation, word):
    x = torch.linspace(-8.0, 8.0, 513, dtype=torch.float64, requires_grad=True)
    ref = activation()
    net = convert(ref)
    assert net.rpn == word
    assert type(to_torch(net)) is activation
    for fuse in (False, True):
        actual = EMLTree(word, fuse=fuse)(x)
        expected = ref(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
        torch.testing.assert_close(
            torch.autograd.grad(actual.sum(), x),
            torch.autograd.grad(expected.sum(), x),
            rtol=0,
            atol=1e-12,
        )


def test_pool():
    with pytest.raises(ValueError):
        candidates(12)
    full = candidates(21)
    distinct = candidates(21, distinct=True)
    assert len(full) == len(set(full))
    family = {formulas.BUMP, formulas.AFFINE_BUMP, formulas.NEG_AFFINE_BUMP}
    assert family <= set(full)
    assert family.isdisjoint(distinct)
    assert formulas.LOG_BUMP in distinct
    assert set(distinct) < set(full)
    assert all(len(w) <= 21 and set(w) <= set("1xE") and "x" in w for w in full)


def test_selection_reproducible_without_test_inputs():
    torch.set_num_threads(1)
    x = torch.linspace(-0.5, 0.5, 60 * 64, dtype=torch.float64).reshape(60, 64)
    y = torch.arange(60) % 10
    args = split_selection(x, y, 123)
    # "1xE" tries log(x) for nonpositive x and must be rejected.
    words = [formulas.BUMP, formulas.AFFINE_BUMP, "1xE"]
    log = StringIO()
    result = select(words, *args, log, stages=((2, 1), (4, 2)), factor=2)
    assert result == select(words, *args, StringIO(), stages=((2, 1), (4, 2)), factor=2)
    assert result["rounds"][0]["failed"] == 1
    assert result["winner"] in words[:2]
    assert len(result["finalists"]) == 1
    log.seek(0)
    rows = list(csv.DictReader(log))
    assert len(rows) == 4 and rows[2]["status"] == "nonfinite"
    assert rows[-1]["rpn"] == result["winner"]
    with pytest.raises(NoCandidate, match="non-finite"):
        select(["1xE"], *args, StringIO(), stages=((1, 1),))


def test_folds_cover_dataset():
    sizes = []
    for x, y, test, targets in folds(2027):
        assert len(x) == len(y) and len(test) == len(targets)
        assert len(x) + len(test) == 1797
        sizes.append(len(test))
    assert len(sizes) == 5 and sum(sizes) == 1797
