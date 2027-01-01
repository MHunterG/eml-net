"""Small, offline checks for the long paired experiment."""

import pytest
import torch
from torch.nn import functional as F

from eml_net import scale, scale_eval
from eml_net.transformer import CharLM
from eml_net.wiki import ACTIVATIONS
from eml_net.wiki_eval import load


def test_long_schedule_and_model_size():
    assert scale.points(8000) == [
        500,
        1000,
        1500,
        2000,
        3000,
        4000,
        5000,
        6000,
        7000,
        8000,
    ]
    assert scale.rate(300) == scale.PEAK
    assert scale.rate(1) < scale.rate(2) < scale.rate(300)
    assert scale.rate(300) > scale.rate(4000) > scale.rate(6000)
    assert scale.rate(6000) == scale.rate(7000) == scale.rate(8000) == scale.PEAK / 10
    with torch.device("meta"):
        model = CharLM(283, ACTIVATIONS["AffineBump"], **scale.SHAPE)
    assert sum(p.numel() for p in model.parameters()) == 10854171


def tiny_config():
    return {
        "model": {"width": 16, "layers": 1, "heads": 2, "context": 8},
        "vocab": 17,
        "steps": 8,
        "batch": 2,
        "device": "cpu",
        "seeds": [101],
        "activations": ["GELU", "AffineBump"],
    }


def test_resume_and_pairing(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    cfg = tiny_config()
    train, val = torch.arange(250) % 17, torch.arange(99) % 17
    ref = tmp_path / "ref"
    ref.mkdir()
    scale.run_model(ref, cfg, train, val, "GELU", 101)

    save = scale.store

    def interrupt(path, data):
        save(path, data)
        if len(data["history"]) == 3:
            raise InterruptedError("simulated stop")

    with monkeypatch.context() as patch:
        patch.setattr(scale, "store", interrupt)
        with pytest.raises(InterruptedError):
            scale.run_model(tmp_path, cfg, train, val, "GELU", 101)
    assert (tmp_path / "GELU-101-resume.pt").exists()
    with pytest.raises(ValueError, match="checkpoint configuration"):
        scale.run_model(tmp_path, {**cfg, "steps": 9}, train, val, "GELU", 101)
    for name in cfg["activations"]:
        scale.run_model(tmp_path, cfg, train, val, name, 101)
    assert not list(tmp_path.glob("*-resume.pt"))
    assert not list(tmp_path.glob("*-progress.json"))
    current = load(tmp_path / "GELU-101.json")
    assert (
        current["init_sha256"] == load(tmp_path / "AffineBump-101.json")["init_sha256"]
    )
    assert [r["validation"] for r in current["history"]] == [
        r["validation"] for r in load(ref / "GELU-101.json")["history"]
    ]
    for step in (2, 6, 8):
        filename = f"GELU-101-step{step}.pt" if step < 8 else "GELU-101.pt"
        torch.testing.assert_close(
            torch.load(ref / filename, weights_only=True),
            torch.load(tmp_path / filename, weights_only=True),
            rtol=0,
            atol=0,
        )
    scores = scale_eval.checkpoint_scores(tmp_path, cfg, val)
    assert [s["step"] for s in scores] == [2, 6, 8] * 2
    assert scores == scale_eval.checkpoint_scores(tmp_path, cfg, val, partial=True)


def test_validation_windows_are_isolated():
    torch.set_num_threads(1)
    cfg = tiny_config()
    model = CharLM(17, ACTIVATIONS["AffineBump"], **cfg["model"])
    val = torch.arange(96) % 17
    actual = scale_eval.spaced_validation(model, val)
    # Complete 8-character windows at 0 and 48. Do not join the gap.
    chunks = torch.stack([val[0:9], val[48:57]])
    with torch.no_grad():
        scores = model(chunks[:, :-1])
    expected = F.cross_entropy(scores.flatten(0, 1), chunks[:, 1:].flatten())
    assert actual["targets"] == 16
    assert actual["loss"] == pytest.approx(expected.item())
    assert actual["correct"] == int((scores.argmax(-1) == chunks[:, 1:]).sum())


def test_offline_training_evaluation_and_scores(tmp_path, monkeypatch):
    import hashlib

    from eml_net.wiki import HASHES

    folder = tmp_path / "run"
    cfg = tiny_config()
    monkeypatch.setattr(scale, "SHAPE", cfg["model"])
    monkeypatch.setattr(scale, "SEEDS", (101,))
    monkeypatch.setattr(scale, "BATCH", 2)
    for split in HASHES:
        content = ("alpha <unk> beta " * 7).encode()
        (tmp_path / f"{split}.txt").write_bytes(content)
        monkeypatch.setitem(HASHES, split, hashlib.sha256(content).hexdigest())
    scale.train_all(folder, tmp_path, "cpu", 8)
    report = scale_eval.run(folder, tmp_path)
    assert set(report["mean"]) == set(scale.PAIR)
    assert report["test_unk"] == 7
    assert len(load(folder / "validation.json")["runs"]) == 6
    assert scale_eval.run(folder, tmp_path, watch=True) == report
    with pytest.raises(ValueError, match="configuration changed"):
        scale.train_all(folder, tmp_path, "cpu", 10)
