import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from eml_net import EMLTree, formulas
from eml_net.domain import log_boundaries, preflight
from eml_net.language import compare, search
from eml_net.transformer import (
    CONTEXT,
    CharLM,
    batches,
    corpus,
    eml_activation,
    evaluate,
    split_text,
)


@pytest.fixture(autouse=True)
def cpu():
    torch.set_num_threads(1)
    torch.manual_seed(4)


def test_contiguous_split_and_checksum(tmp_path):
    alphabet, train, val, test = split_text("ba" * 100)
    assert alphabet == "ab"
    assert tuple(map(len, (train, val, test))) == (180, 10, 10)
    windows = list(batches(train, 3, 111))
    for (x, y), (xx, yy) in zip(windows, batches(train, 3, 111), strict=True):
        assert torch.equal(x, xx) and torch.equal(y, yy)
        assert torch.equal(x[:, 1:], y[:, :-1])
    path = tmp_path / "text"
    path.write_text("invalid")
    with pytest.raises(ValueError, match="checksum"):
        corpus(path)
    assert path.read_text() == "invalid"


def test_attention_cannot_see_future():
    net = CharLM(17, eml_activation(formulas.BUMP)).eval()
    x = torch.randint(17, (2, CONTEXT))
    future = x.clone()
    future[:, 13:] = (future[:, 13:] + 1) % 17
    torch.testing.assert_close(net(x)[:, :13], net(future)[:, :13], rtol=0, atol=0)
    loss = net(x).square().mean()
    loss.backward()
    for block in net.blocks:
        assert block.ff[1].weight.grad.abs().max() > 0
        assert torch.isfinite(block.qkv.weight.grad).all()


def test_matched_weights_and_windows():
    with torch.random.fork_rng(devices=[]):
        a = CharLM(13, nn.GELU)
    b = CharLM(13, eml_activation(formulas.LOG_BUMP))
    torch.testing.assert_close(a.state_dict(), b.state_dict(), rtol=0, atol=0)
    tokens = torch.randint(13, (CONTEXT * 33 + 12,))
    chunks = []
    for i in range(0, len(tokens) - 1, CONTEXT):
        x = tokens[i : i + CONTEXT].unsqueeze(0)
        chunks.append(a(x)[0])
    logits = torch.cat(chunks)[: len(tokens) - 1]
    loss, acc = evaluate(a, tokens)
    assert loss == pytest.approx(F.cross_entropy(logits, tokens[1:]).item(), abs=2e-6)
    assert acc == pytest.approx((logits.argmax(-1) == tokens[1:]).float().mean().item())


def test_inverse_domain_checks():
    assert log_boundaries(EMLTree(formulas.BUMP)) == []
    assert log_boundaries(EMLTree(formulas.LOG_BUMP)) == pytest.approx(
        [math.exp(math.e)]
    )
    # E(1, E(1, exp(x))) has a boundary between 2.5 and 2.75.
    assert log_boundaries(EMLTree("11x1EEE")) == pytest.approx([math.e])
    with pytest.raises(ValueError, match="boundary"):
        preflight("11x1EEE")
    assert preflight(formulas.AFFINE_BUMP)["probe_max_error"] < 1e-4


def test_small_offline_search(tmp_path):
    alphabet, train, val, test = split_text("abc dfg a" * 160)
    pick = search(len(alphabet), train, val, tmp_path, 15, ((1, 1), (2, 1)))
    assert (tmp_path / "selection.json").exists() and not (
        tmp_path / "results.json"
    ).exists()
    assert pick["winner"] in [r["rpn"] for r in pick["finalists"]]
    result = compare(pick, alphabet, train, val, test, tmp_path, steps=1, seeds=(42,))
    assert result["test_targets"] == len(test) - 1
    assert (tmp_path / "selected-42.pt").exists()
    assert {"ReLU", "SiLU", "GELU", "selected"} <= set(result["mean"])
    for row in result["runs"]:
        assert 0 <= row["test"]["accuracy"] <= 1
        assert row["test"]["perplexity"] == pytest.approx(2 ** row["test"]["bpc"])


def test_log_gap_and_direct_profile():
    from eml_net import LogGap, convert, to_torch
    from eml_net.lm_profile import check_modes

    x = torch.linspace(-8, 8, 4097, dtype=torch.float64, requires_grad=True)
    ref = LogGap()
    tree = convert(ref)
    assert tree.rpn == "11xx1EEE111E11E1EEEEE"
    assert type(to_torch(tree)) is LogGap
    expected = ref(x)
    actual = tree(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=2e-14)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x),
        torch.autograd.grad(expected.sum(), x),
        rtol=0,
        atol=2e-14,
    )
    models = {
        "selected": CharLM(17, eml_activation(formulas.LOG_GAP)),
        "direct": CharLM(17, LogGap),
    }
    models["direct"].load_state_dict(models["selected"].state_dict())
    scores = check_modes(models, torch.arange(79) % 17)
    assert scores["compared_targets"] == 78
    assert scores["comparisons"]["direct"]["max_logit_error"] < 1e-4
    assert all(lo < hi for lo, hi in scores["preactivation_ranges"])
    assert all(
        not block.ff[2]._forward_pre_hooks for block in models["selected"].blocks
    )
