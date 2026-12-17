from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import relative_experiment as exp
from gaussian_jscc.online_geometry_training import Visit
from gaussian_jscc.relative_channel import RelativeChannel
from gaussian_jscc.relative_interval_experiment import pair
from gaussian_jscc.relative_intervals import IntervalReceiver
from gaussian_jscc.relative_local import initial_grid
from gaussian_jscc.relative_optimization import make_optimizer
from test_relative_experiment import setup


GRID = [dict(scale=100., intervals=2048, prefix_spacing=1.)]*5


def test_local_support_and_power():
    torch.manual_seed(42)
    ref = RelativeChannel()
    torch.manual_seed(42)
    net = RelativeChannel(GRID)
    for old, layer in zip(ref.levels, net.levels):
        for name in ('phase', 'calibrate'):
            for a, b in zip(getattr(old, name).parameters(), getattr(layer, name).parameters()):
                assert torch.equal(a, b)
    layer = net.levels[0]
    basis = layer.basis
    with torch.no_grad():
        basis.offsets[:, ::2] = -100.
        basis.offsets[:, 1::2] = 100.
        knots = basis.knots()
        assert knots[[0, 1024, -1]].tolist() == [-65536., 0., 65536.]
        assert (knots.diff() > .199*basis.anchor.diff()).all()
        x = torch.cat((knots, (knots[1:]+knots[:-1])/2))
        torch.testing.assert_close(layer.encode(x).square().sum(-1), torch.ones_like(x))
        torch.testing.assert_close(basis.sampling_span(knots[:-1], knots[1:]),
                                   torch.ones_like(knots[:-1]))
        basis.offsets.zero_()
    for index in (11, 1010, 1100, 2039):
        net.zero_grad()
        knots = basis.knots().detach()
        x = knots[index:index+2].mean()
        angle = basis(x, layer.phase)
        angle.backward()
        grad = basis.offsets.grad
        assert grad.count_nonzero() == 2
        change = (basis(knots[index+1], layer.phase)-basis(knots[index], layer.phase)).abs()
        assert grad.abs().sum() <= .401*change


def test_online_grid_and_resume(tmp_path):
    m, attr, scene = setup()
    spec = Visit(scene.name, 0, 3, 915, 518, 10., ())
    part, q = exp.sample(scene, spec, 'mixed')
    grid = initial_grid(list(m.net)[3:8], [(part.grid, q)])
    assert len(grid) == 5 and all(x['intervals'] % 64 == 0 for x in grid)
    with torch.no_grad():
        ref = pair(m, IntervalReceiver(m), attr, part, q, spec, 2)
    m.relative_tail = tail = RelativeChannel(grid)
    with pytest.raises(ValueError):
        make_optimizer(tail, .0005, .1)
    opt = make_optimizer(tail, .0005)
    assert [p for g in opt.param_groups for p in g['params']] == list(tail.parameters())
    row = exp.train_step(m, attr, SimpleNamespace(attribute_batch=2), scene, spec, 'mixed', opt)
    assert row['fields'] == ref['fields'] and row['uses'] == ref['uses']
    assert row['grad_norm']**2 == pytest.approx(sum(x*x for v in row['grad_by_level'].values() for x in v))
    assert all(x > 0 for x in row['grad_by_level']['knots'])
    assert all(p.grad is None for p in attr.parameters())
    exp.append(tmp_path/'training.jsonl', row)
    plan = dict(local_grid=grid)
    exp.checkpoint(tmp_path, plan, tail, opt, 1, True)
    with torch.no_grad():
        first = pair(m, IntervalReceiver(m), attr, part, q, spec, 2)
        m.relative_tail = restored = RelativeChannel(grid)
        assert exp.restore(tmp_path, plan, restored, make_optimizer(restored, .0005)) == 1
        second = pair(m, IntervalReceiver(m), attr, part, q, spec, 2)
    assert first['metrics'] == second['metrics']
    assert first['fields'] == second['fields'] == ref['fields']
    assert sum(first['site_counts'].values()) == sum(ref['site_counts'].values())
