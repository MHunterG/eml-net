from collections import OrderedDict

import pytest
import torch
from torch import nn

from eml_net import Bump, EMLLinear, EMLTree, convert, to_torch


@pytest.mark.parametrize("activation", [nn.Sigmoid, nn.Tanh, nn.SiLU, Bump])
@pytest.mark.parametrize("fuse", [False, True])
def test_round_trip(activation, fuse):
    torch.manual_seed(7)
    model = (
        nn.Sequential(
            OrderedDict(
                [
                    ("input", nn.Flatten(start_dim=-2)),
                    (
                        "hidden",
                        nn.Sequential(nn.Linear(5, 3, bias=False), activation()),
                    ),
                    ("output", nn.Linear(3, 2)),
                ]
            )
        )
        .double()
        .eval()
    )
    model.hidden.train()
    x = torch.randn(2, 3, 1, 5, dtype=torch.float64, requires_grad=True) * 0.3
    target = model(x)
    eml = convert(model, fuse=fuse)
    assert isinstance(eml.hidden[0], EMLLinear)
    assert isinstance(eml.hidden[1], EMLTree)
    assert not any(isinstance(layer, nn.Linear) for layer in eml.modules())
    assert isinstance(model.hidden[0], nn.Linear)
    assert eml.hidden[0].weight is not model.hidden[0].weight
    assert eml.state_dict().keys() == model.state_dict().keys()
    assert not eml.training and eml.hidden[0].training
    eml.load_state_dict(model.state_dict(), strict=True)
    restored = to_torch(eml)
    assert type(restored.hidden[1]) is activation
    torch.testing.assert_close(restored(x), target, rtol=0, atol=0)
    actual = eml(x)
    torch.testing.assert_close(actual, target, rtol=0, atol=1e-10)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), (x, *eml.parameters())),
        torch.autograd.grad(target.sum(), (x, *model.parameters())),
        rtol=0,
        atol=1e-9,
    )


def test_sharing():
    layer = nn.Linear(2, 2)
    other = nn.Linear(2, 2)
    other.weight = layer.weight
    model = nn.Sequential(layer, layer, other)
    expanded = convert(model)
    for result in [expanded, to_torch(expanded)]:
        assert result[0] is result[1]
        assert result[0].weight is result[2].weight
        assert result[2].weight is not other.weight


def test_training_without_dense_kernel(monkeypatch):
    net = convert(nn.Sequential(nn.Linear(1, 3), Bump(), nn.Linear(3, 1)).double())
    opt = torch.optim.Adam(net.parameters(), lr=0.01)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected ordinary linear kernel")

    monkeypatch.setattr(nn.functional, "linear", forbidden)
    before = net[2].bias.detach().clone()
    net(torch.tensor([0.2], dtype=torch.float64)).sum().backward()
    opt.step()
    assert not torch.equal(before, net[2].bias)


def test_unsupported():
    with pytest.raises(TypeError, match="model.1"):
        convert(nn.Sequential(nn.Linear(3, 2), nn.ReLU()))
    with pytest.raises(TypeError, match="SiLU"):
        convert(nn.SiLU(inplace=True))
    with pytest.raises(TypeError, match="EMLTree"):
        to_torch(EMLTree("x1E"))
    with pytest.raises(ValueError, match="last dimension"):
        convert(nn.Linear(3, 2))(torch.ones(2))
    with pytest.raises(ValueError, match="arithmetic"):
        net = convert(nn.Linear(1, 1))
        net.add = EMLTree("xyE")
        to_torch(net)
