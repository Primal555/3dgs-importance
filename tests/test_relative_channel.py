"""验证量程后验、物理位移码字、联合接收和收发梯度。"""
import pytest
import torch

from gaussian_jscc.geometry_reliability import range_moments
from gaussian_jscc.geometry_rounds import detail_waves, unpack_rounds
from gaussian_jscc.relative_channel import RelativeChannel, range_centroids
from gaussian_jscc.sibling_position_channel import analyze
from test_relative_impact import tree_case


def test_quantile_means():
    grid = torch.linspace(0., 16., 2049)
    obs = torch.randn(31, 12)
    refs = torch.randn(2049, 12)
    mu, std = torch.ones(31)*7., torch.ones(31)
    coarse, levels = range_centroids(obs, refs, grid, .1, mu, std)
    expected = range_moments(obs, refs, grid, .1, mu, std, variance=False)
    torch.testing.assert_close(coarse, expected)
    torch.testing.assert_close(levels.mean(1), expected, atol=2e-5, rtol=1e-6)
    assert (levels.diff(dim=1) >= -1.e-4).all()


@pytest.mark.parametrize('grid', [None, [dict(scale=100., intervals=2048, prefix_spacing=1.)]*5])
def test_symbol_and_noise_pairing(tree_case, grid):
    model, a, _ = tree_case
    data = [torch.as_tensor(t, dtype=torch.float32) for t in analyze(a[0], a[1])[:8]]
    transform = RelativeChannel(grid)
    widths = (1,)*8

    def send(db, adapter=None):
        return unpack_rounds(detail_waves(model.net, model.heads, data, a[1], db, a[-1],
                                          widths, relative_tail=adapter), a[1], widths)
    before, after = send(10.), send(10., transform)
    clean, clean_after = send(None), send(None, transform)
    for j, (old, new) in enumerate(zip(before, after)):
        width = 4 if j < 3 else 2
        assert torch.equal(old[..., :width], new[..., :width])
        torch.testing.assert_close(old-clean[j], new-clean_after[j], rtol=0., atol=3e-7)
        if j >= 3:
            z = clean_after[j][..., 2:]
            torch.testing.assert_close(z, transform.transmit(j, data[j]))
            torch.testing.assert_close(z.square().sum(2), torch.ones_like(z[..., 0]))


def test_joint_reception_and_gradients(tree_case):
    model, args, _ = tree_case
    base = model(*args)
    model.relative_tail = RelativeChannel()
    rx, t = model(*args, return_tree=True)
    assert rx.fields == base.fields
    assert torch.equal(rx.gains, base.gains)
    assert rx.power == base.power
    assert torch.isfinite(rx.unit).all()
    (100*t.project(t.recovered-t.target).square().mean()).backward()
    for name, param in model.named_parameters():
        if name.startswith('relative_tail.'):
            assert param.grad is not None and param.grad.isfinite().all(), name
        else:
            assert param.grad is None
    for level in model.relative_tail.levels:
        assert level.phase[-1].weight.grad.abs().sum() > 0
        assert level.calibrate[-1].weight.grad.abs().sum() > 0
    with torch.no_grad():
        repeated = model(*args)
        torch.testing.assert_close(repeated.unit, rx.unit, rtol=0, atol=0)


def test_tail_groups_and_gradient_paths():
    level = RelativeChannel().levels[0]
    n = 35
    units = torch.rand(n*3, 8)
    prior = torch.randn_like(units).log_softmax(1)
    bins = 8.+torch.randn(2, 3, 5)
    y = torch.randn(n*3, 2, requires_grad=True)
    together = level(y, units, prior, bins, .1)
    alone = level(y[96:], units[96:], prior[96:], bins[1:], .1)
    torch.testing.assert_close(together[32:], alone)
    together.sum().backward()
    assert torch.isfinite(y.grad).all() and y.grad.abs().sum() > 0
