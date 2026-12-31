import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn

from eml_net import AffineBump, LogGap, wiki, wiki_eval, wiki_profile
from eml_net.transformer import CharLM, batches, evaluate, sections


@pytest.fixture(autouse=True)
def cpu():
    torch.set_num_threads(1)
    torch.manual_seed(7)


def test_scaling_preserves_the_original_shape():
    small = CharLM(65, nn.GELU)
    large = CharLM(283, nn.GELU, **wiki.SHAPE)
    assert sum(p.numel() for p in small.parameters()) == 46625
    assert sum(p.numel() for p in large.parameters()) == 1315867
    assert large.context == 96 and len(large.blocks) == 4
    with pytest.raises(ValueError, match="context"):
        small(torch.zeros(1, 49, dtype=torch.long))
    with pytest.raises(ValueError, match="multiple"):
        CharLM(17, nn.GELU, width=15, heads=4)


def test_paired_initialization_and_context():
    torch.manual_seed(5)
    base = CharLM(17, nn.GELU, width=16, layers=3, heads=2, context=12)
    torch.manual_seed(5)
    other = CharLM(17, LogGap, width=16, layers=3, heads=2, context=12)
    torch.testing.assert_close(base.state_dict(), other.state_dict(), rtol=0, atol=0)
    tokens = torch.arange(480) % 17
    x, y = next(batches(tokens, 3, 111, 6, context=12))
    assert x.shape == (6, 12) and torch.equal(x[:, 1:], y[:, :-1])
    future = x.clone()
    future[:, 7:] = (future[:, 7:] + 1) % 17
    torch.testing.assert_close(base(x)[:, :7], base(future)[:, :7], rtol=0, atol=0)
    assert torch.equal(
        torch.cat([labels for _, labels in sections(tokens, 12)]), tokens[1:]
    )
    model = wiki_profile.literal(other)
    torch.testing.assert_close(other(x), model(x), atol=2e-5, rtol=1e-5)


def test_marker_positions_and_tail():
    text = "A<unk>B<unk><unk>C"
    mask = wiki_eval.targets(text)
    assert mask.nonzero().flatten().tolist() == [5, len(text) - 2]
    tokens = wiki.encode(text, "ABC<unk>")
    model = CharLM(8, AffineBump, context=4, width=8, heads=2, layers=1)
    a = wiki_eval.score(model, tokens, mask)
    assert a["test"]["targets"] == len(text) - 1 and a["without_unk"]["targets"] == 2
    loss, acc = evaluate(model, tokens)
    assert a["test"]["loss"] == pytest.approx(loss, abs=1e-6)
    assert a["test"]["accuracy"] == acc
    with torch.inference_mode():
        expected = torch.cat(
            [model(x).flatten(0, 1)[: len(y)] for x, y in sections(tokens, 4)]
        )
    assert a["without_unk"]["loss"] == pytest.approx(
        nn.functional.cross_entropy(expected[mask], tokens[1:][mask]).item(), abs=1e-6
    )
    assert wiki.encode("é.é", "é.").tolist() == [0, 1, 0]


def test_schedule_and_incomplete_summaries():
    assert wiki.learning_rate(100, 2000) == pytest.approx(0.0015)
    assert wiki.learning_rate(2000, 2000) == pytest.approx(0.00015)
    assert wiki.learning_rate(1, 1) > 0
    rows = [
        {"name": "GELU", "seed": 1, "test": {}},
        {"name": "GELU", "seed": 2, "failure": "nonfinite"},
    ]
    assert wiki_eval.summarize({"activations": ["GELU"], "seeds": [1, 2]}, rows) == {}


def test_offline_training_checkpoint_replay_and_mask(tmp_path: Path, monkeypatch):
    shapes = {"width": 16, "context": 8, "layers": 1, "heads": 2}
    monkeypatch.setattr(wiki, "SHAPE", shapes)
    monkeypatch.setattr(wiki, "SEEDS", (101,))
    monkeypatch.setattr(wiki, "ACTIVATIONS", {"GELU": nn.GELU, "LogGap": LogGap})
    for key in wiki.HASHES:
        content = ("ab é<unk>c" + key) * 35 if key == "train" else "ab é<unk>c" * 29
        raw = content.encode()
        (tmp_path / f"{key}.txt").write_bytes(raw)
        monkeypatch.setitem(wiki.HASHES, key, hashlib.sha256(raw).hexdigest())
    out = tmp_path / "run"
    out.mkdir()
    wiki.train_all(out, tmp_path, "cpu", 3)
    stamp = (out / "LogGap-101.pt").stat().st_mtime_ns
    wiki.train_all(out, tmp_path, "cpu", 3)
    assert (out / "LogGap-101.pt").stat().st_mtime_ns == stamp
    result = wiki_eval.checks(out, tmp_path)
    assert set(result["mean"]) == {"GELU", "LogGap"}
    assert result["test_unk"] == 29
    assert len({r["init_sha256"] for r in result["runs"]}) == 1
    assert result == wiki_eval.checks(out, tmp_path)
    timing = wiki_profile.run(out, tmp_path)
    assert "LogGap_tree" in timing["median_ms"]
    report = timing["runs"][0]["tree_check"]["LogGap"]
    assert report["gradient"]["relative_l2"] < 1e-4
    assert report["compared_targets"] == 10 * 29 - 1
    with pytest.raises(ValueError, match="configuration changed"):
        wiki.train_all(out, tmp_path, "cpu", 4)
    (tmp_path / "test.txt").write_text("different")
    with pytest.raises(ValueError, match="checksum"):
        wiki_eval.checks(out, tmp_path)


def test_control_uses_matching_positions_and_vocab():
    torch.manual_seed(101)
    large = CharLM(283, LogGap, **wiki.SHAPE)
    small = CharLM(283, LogGap, **wiki.CONTROL_SHAPE)
    assert large.context == small.context == 96
    assert len(small.blocks) == 2 and len(large.blocks) == 4
    assert sum(v.numel() for v in small.parameters()) == 70075
    tokens = torch.arange(2500)
    x = list(batches(tokens, 3, 5101, 6, context=small.context))
    y = list(batches(tokens, 3, 5101, 6, context=large.context))
    assert all(
        torch.equal(a, b)
        for u, v in zip(x, y, strict=True)
        for a, b in zip(u, v, strict=True)
    )
    assert x[0][0].shape == (6, 96)
