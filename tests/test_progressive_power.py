import pytest
import torch

from gaussian_jscc.block_direction import Segment
from gaussian_jscc.independent_direction import pad_blocks
from gaussian_jscc.mean_power import MeanPowerDirection, group_response_loss
from gaussian_jscc.progressive_power import (
    ENDS, dense_segment, network, normalized_response, response_loss, section, train_loss, transform)
from gaussian_jscc.progressive_power_cache import compile_response


def test_q1_unchanged_and_every_increment_preserves_prefix_and_power():
    torch.manual_seed(502)
    models = [network(i) for i in (1, 2, 3)]
    old = MeanPowerDirection(torch.eye(16))
    old.load_state_dict(models[0].state_dict())
    counts = [17, 15, 256, 1, 8]
    tiers = torch.randint(1, 4, (sum(counts),))
    tiers[:17] = 1
    tiers[17:32] = 2
    tiers[-9] = 3
    x = torch.randn(len(tiers), 96)
    active = torch.arange(96)[None] < torch.tensor(ENDS)[tiers, None]
    x = x*active
    z = transform(x, tiers, counts, models, None, 2)
    assert not z[~active].any()
    for i, current in enumerate(models, 1):
        segment = Segment.from_packet(tiers, counts, i)
        a, live = dense_segment(x, segment, i)
        b, _ = dense_segment(z, segment, i)
        torch.testing.assert_close(a.square().sum((1, 2)), b.square().sum((1, 2)))
        assert current.width == i*16 and current.rank == i*4
        if i == 1:
            torch.testing.assert_close(b, old.transfer(a, live)[0])
        prefix = transform(x[:, :ENDS[i]], tiers.clamp_max(i), counts, models[:i], None, 2)
        torch.testing.assert_close(z[:, :ENDS[i]], prefix)
    rx = [network(i) for i in (1, 2, 3)]
    for m, n in zip(rx, models):
        m.load_state_dict(n.state_dict())
    y = transform(z, tiers, counts, rx, 0., 3)
    torch.testing.assert_close(y, x, rtol=2.e-5, atol=6.e-6)
    noisy = z+torch.randn_like(z)*active*.22
    actual = transform(noisy, tiers, counts, rx, .22**2, 3)
    for i in (1, 2):
        restored = transform(noisy[:, :ENDS[i]], tiers.clamp_max(i), counts, rx[:i], .22**2, 3)
        torch.testing.assert_close(restored, actual[:, :ENDS[i]], rtol=2.e-5, atol=6.e-6)


@pytest.mark.parametrize('level', [1, 2, 3])
def test_response_locks_prefix_and_matches_full_projection(level):
    torch.manual_seed(18)
    width = level*16
    x = torch.randn(2, 32, width, dtype=torch.float64, requires_grad=True)
    j = torch.randn(2, 32, 8, width, dtype=torch.float64)
    fixed = torch.randn(2, 2, 8, dtype=torch.float64, requires_grad=True)
    loss, stats = response_loss(x, j, fixed, .05)
    y = (j @ x.unsqueeze(-1)).reshape(2, 2, 16, 8).sum(2)
    expected = (fixed+y).square().sum()/.1
    torch.testing.assert_close(stats[-1], expected.detach())
    torch.testing.assert_close(loss, expected-fixed.square().sum()/.1)
    g, v = torch.autograd.grad(loss, (x, fixed), allow_unused=True)
    assert v is None
    torch.testing.assert_close(g, torch.autograd.grad(expected, x)[0])
    if level == 1:
        no_prefix = response_loss(x, j, torch.zeros_like(fixed), .05)[0]
        torch.testing.assert_close(no_prefix, group_response_loss(x, j, .05)[0])


@pytest.mark.parametrize('level', [1, 2, 3])
def test_active_rows_normalization_and_training(level):
    torch.manual_seed(109)
    w = level*16
    model = network(level)
    x, mask = pad_blocks(torch.randn(39, w), [18, 1, 20])
    current = torch.randn(39, 64, w)
    current[0].zero_()
    current[1] *= 1.e-23
    trace = current.double().square().sum((1, 2))
    old = torch.randn(39, 64)*.1
    old[:2] = 0.
    factors, offset = normalized_response(current, old, trace)
    assert not factors[0].any()
    torch.testing.assert_close(factors[1:].square().sum((1, 2)), torch.ones(38))
    saved, stats = compile_response(x, mask, current, old, trace, need_basis=True)
    assert stats['responsive'] == 38 and not saved['factors'][~mask].any()
    torch.testing.assert_close(saved['factors'][mask].float(), factors, rtol=.001, atol=1e-7)
    assert float(saved['projector'].trace()) == pytest.approx(w//4)
    torch.testing.assert_close(saved['prefix'][0, 0], offset[:16].sum(0)*saved['scale'])
    torch.testing.assert_close(saved['prefix'][1, 0], offset[18]*saved['scale'])
    inputs = saved['factors'].float()*saved['scale']
    loss, report = train_loss(model, x, mask, inputs, saved['prefix'], torch.randn_like(x)*.2, .04)
    loss.backward()
    assert report.numel() == 10 and torch.isfinite(report).all()
    for head in (model.local, model.gain):
        assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in head.parameters())
