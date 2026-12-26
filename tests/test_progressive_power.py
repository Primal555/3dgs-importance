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


def test_rotation_and_paired_scoring():
    from collections import Counter
    from gaussian_jscc.progressive_power_training import CYCLE, TRAIN, schedule, start_plan
    from gaussian_jscc.progressive_power_eval import variants, difference, scores
    p = start_plan(2, ['a', 'b'], ['q1'], {}, 45000, 384, 42, .0008)
    assert p['uniform_per_scene'] == 12000 and p['mixed_per_scene'] == 3000
    assert Counter(schedule(i) for i in range(CYCLE)) == {
        (key, mode): count for key in TRAIN for mode, count in [('uniform', 4), ('mixed', 1)]}
    widths = [(name, len(layers)) for name, layers, _ in variants([1, 2, 3])]
    assert widths == [('base', 0), ('prefix', 2), ('fixed145', 3), ('protected', 3)]
    x = torch.tensor([[[.1, .01], [.001, .01]], [[.01, .01], [.01, .1]]])
    a, b = scores(x), scores(10*x)
    assert a['mean'] == pytest.approx({'source': 20, 'photo': 17.5})
    assert difference(a, b) == pytest.approx({'source': 10, 'photo': 10})


def test_training_three_stages_and_checkpoints(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from gaussian_jscc import progressive_power_training as training
    from gaussian_jscc.progressive_power import VERSION, MODES, TRAIN
    from gaussian_jscc.progressive_power_cache import cache_dir, frozen_prefix
    from gaussian_jscc.online_geometry_training import digest, load, write

    hashes = ['test1', 'test2', 'test3']
    monkeypatch.setattr(training, 'base_state', lambda path, level: (None, hashes[:level]))
    prior = []
    torch.manual_seed(585)
    for level in range(1, 4):
        width = level*16
        for layout in MODES:
            for name in TRAIN:
                d = cache_dir(tmp_path, level, name, layout)
                d.mkdir(parents=True)
                p = dict(version=VERSION, stage=level, scene=name, base=hashes[:level], prefix=prior,
                         layout=layout, snr_db=10., split='validation', views=['a'], training_views=['b'],
                         draws=[1], training_draws=[2, 3, 4, 5, 6, 7, 8, 9], probes=8)
                x, live = pad_blocks(torch.randn(40, width), [23, 17])
                path = d/'response.pt'
                torch.save(dict(plan=p, code=x, live=live, factors=torch.randn(2, 256, 64, width).half(),
                                scale=.01, prefix=torch.randn(2, 16, 64)*.005*(level-1),
                                projector=torch.diag(torch.arange(width).float())), path)
                write(d/'ready.json', dict(plan=p, sha256=digest(path)))
        args = SimpleNamespace(out=tmp_path, base=tmp_path, stage=level, steps=15, batch=1,
                               device='cpu', lr=.0008, seed=42)
        training.train(args)
        folder = tmp_path/f'q{level}'/'train'
        row = json.loads((folder/'metrics_from_000000.jsonl').read_text())
        assert row['step'] == 15 and len(row['by_scene_layout']) == 6
        assert row['direction_grad'] > 0 and row['gain_grad'] > 0
        assert (row['prefix_constant'] > 0) == (level > 1)
        path = folder/'final.pt'
        target = load(path)
        # 模拟保存 latest.pt 后、写出 final.pt 前中断。
        path.unlink()
        training.train(args)
        actual = load(path)
        assert actual['training_ratio'] == target['training_ratio']
        for k, v in actual['model'].items():
            torch.testing.assert_close(v, target['model'][k], atol=0, rtol=0)
        bank, ids = frozen_prefix(tmp_path, hashes, level, 'cpu')
        assert len(bank) == level and ids == prior+[digest(path)]
        assert all(not w.requires_grad for layer in bank for w in layer.parameters())
        prior = ids
    with pytest.raises(ValueError):
        frozen_prefix(tmp_path, ['bad', *hashes[1:]], 3, 'cpu')


def test_paired_render_evaluation(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import json
    from types import SimpleNamespace
    from gaussian_jscc import progressive_power_eval as ev

    @dataclass
    class Packet:
        received: torch.Tensor
        tiers: torch.Tensor
        counts: list

    @dataclass
    class Observations:
        unit: torch.Tensor
        frame: torch.Tensor
        gains: torch.Tensor
        power: float

    torch.manual_seed(1973)
    tiers = torch.tensor([2, 1, 3, 1, 1, 3, 2, 3, 1])
    live = torch.tensor(ENDS)[tiers, None] > torch.arange(96)
    packet = Packet(torch.randn(9, 96)*live, tiers, [5, 4])
    rx = Observations(torch.zeros(9, 3), torch.zeros(6), torch.ones(3), .1)
    draws = list(range(4))
    eps = torch.randn(4, 9, 96)*live*.05**.5
    tx = SimpleNamespace(clean=packet, draw=lambda attr, i: replace(packet, received=packet.received+eps[i]))
    args = SimpleNamespace(out=tmp_path, stage=3, scene='truck', layout='b80', chunk=3, device='cpu')
    plan = dict(views=['one', 'two'], draws=draws)
    bank = [network(i) for i in [1, 2, 3]]
    monkeypatch.setattr(ev, 'freeze', lambda args, training: (None, None, SimpleNamespace(name='truck'),
                                                             None, draws, bank, plan))
    monkeypatch.setattr(ev, 'delivery', lambda *args: (tx, rx, None))
    monkeypatch.setattr(ev, 'real_views', lambda *args: [(None, packet.received, packet.received+.2)]*2)
    monkeypatch.setattr(ev, 'decoded_scene', lambda attr, p, rx, chunk: p.received)
    monkeypatch.setattr(ev, 'render_errors', lambda points, scene, views: torch.stack([
        torch.stack([((points[0]-target)**2).mean() for target in view[1:]]) for view in views])[:, None])
    ev.evaluate(args)
    p = json.loads((tmp_path/'q3/eval/truck/b80/complete.json').read_text())
    assert len(set(p['plan']['packet_digests'])) == len(draws)
    assert p['finite']['protected']['inverse_max_abs'] < 1.e-5
    assert len(p['awgn']['protected']['draws']) == 4
    expected = -10*eps.square().mean((1, 2)).log10().mean()
    assert p['awgn']['base']['mean']['source'] == pytest.approx(expected.item())
    assert p['delta']['increment'] == ev.difference(p['awgn']['protected'], p['awgn']['prefix'])
