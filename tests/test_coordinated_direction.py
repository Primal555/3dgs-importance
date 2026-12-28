import pytest
import torch

from gaussian_jscc.coordinated_direction import (
    CoordinatedDirection, FIXED, MAX_SINE, paired_directions, similarity, wire_mean, VERSION)
from gaussian_jscc.block_direction import Segment
from gaussian_jscc.progressive_power import (
    ENDS, VERSION as LEGACY, dense_segment, network, prefix_cue, section, transform)
from gaussian_jscc.progressive_power_cache import existing_q2
from gaussian_jscc.online_geometry_training import digest, write


def bank_for_test():
    torch.manual_seed(941)
    models = [network(1), CoordinatedDirection(2), CoordinatedDirection(3)]
    with torch.no_grad():
        for m in models[1:]:
            m.rotation.normal_(std=.06)
            m.local[-1].weight.normal_(std=.22)
    return models


def test_identical_projection_statistic_at_full_batch_size():
    from gaussian_jscc.coordinated_direction import average_projection
    coefs = torch.zeros(384, 16, 8, 4)
    coefs[..., 0] = 1.
    valid = torch.ones(384, 16, dtype=torch.bool)
    for skipped in (0, 37):
        valid[:skipped] = False
        coefs[:skipped] = 0.
        p = average_projection(coefs, valid)
        assert float(p.square().sum()/8) == 1.


def test_uniform_and_mixed_causality_and_inverse():
    models = bank_for_test()
    counts = [32, 1, 13, 256, 39, 2]
    q = torch.randint(1, 4, (sum(counts),))
    q[:32] = 1
    q[32] = 3
    q[33:46] = 2
    q[-2:] = 1
    x = torch.randn(len(q), 96)*(torch.arange(96) < torch.tensor(ENDS)[q, None])
    y = transform(x, q, counts, models, None, 2)
    assert not y[torch.arange(96) >= torch.tensor(ENDS)[q, None]].any()
    # 用独立副本验证接收器不读取本次发送的内部状态。
    rx = [network(1), CoordinatedDirection(2), CoordinatedDirection(3)]
    for m, n in zip(rx, models):
        m.load_state_dict(n.state_dict())
    inv = transform(y, q, counts, rx, 0., 3)
    torch.testing.assert_close(x, inv, atol=8e-6, rtol=2e-5)
    noisy = y+torch.randn_like(y)*.22
    decoded = transform(noisy, q, counts, rx, .05, 2)
    for k in (1, 2, 3):
        seg = Segment.from_packet(q, counts, k)
        a, live = dense_segment(x, seg, k)
        b, _ = dense_segment(y, seg, k)
        torch.testing.assert_close(a.square().sum((1, 2)), b.square().sum((1, 2)), rtol=3e-6, atol=1e-6)
        sent = transform(x[:, :ENDS[k]], q.clamp_max(k), counts, models[:k], None, 2)
        torch.testing.assert_close(sent, y[:, :ENDS[k]])
        r = transform(noisy[:, :ENDS[k]], q.clamp_max(k), counts, rx[:k], .05, 2)
        torch.testing.assert_close(r, decoded[:, :ENDS[k]])
        if k > 1:
            # 按原物理块逐个找高档点，独立核对前档重组和尾组。
            cue = prefix_cue(y, seg, k, live)
            j = 0
            for labels, rows in zip(q.split(counts), y.split(counts)):
                kept = rows[labels >= k, :ENDS[k-1]]
                if not len(kept):
                    continue
                groups = torch.stack([b.mean(0) for b in kept.split(16)])
                torch.testing.assert_close(cue[j, :len(groups)], groups)
                assert cue[j, len(groups):].count_nonzero() == 0
                j += 1
            assert j == len(cue)


@pytest.mark.parametrize('k', [2, 3])
def test_shared_subspace_sensitivity_and_noise(k):
    m = bank_for_test()[k-1]
    code = torch.randn(4, 256, m.width)
    live = torch.arange(256)[None] < torch.tensor([1, 13, 45, 256])[:, None]
    lower = torch.randn(4, 256, m.prefix_width)
    cue = wire_mean(lower, live)
    u, a = m.transfer(code, live, cue)
    restored, b = m.transfer(u+torch.randn_like(u)*.22, live, cue+.07, .05)
    assert torch.isfinite(restored).all() and not restored[~live].any()
    bank = m.shared()
    U, V = m.axes(bank, a), m.axes(bank, b)
    eye = torch.eye(m.rank).expand(*a.shape[:2], -1, -1)
    torch.testing.assert_close(U.mT@U, eye, rtol=2e-5, atol=2e-6)
    assert (a[..., 0].square() >= 1-MAX_SINE**2-1.e-6).all()
    torch.testing.assert_close((U.mT@V).square().sum((-1, -2))/m.rank, similarity(a, b))
    # 固定本层，改变前档可见内容，两个低档都能影响 q3。
    for sl in [slice(0, 16)]+([slice(16, 48)] if k == 3 else []):
        altered = cue.clone()
        altered[..., sl] = 0.
        assert not torch.allclose(m.transfer(code, live, altered)[0], u)
    assert FIXED == 1.45
    residual, cost, stats = paired_directions(m, code, live, cue, torch.randn_like(code)*.2, .04,
                                               torch.Generator().manual_seed(7))
    assert 0 < float(cost.detach()) < .75 and not stats.requires_grad
    assert stats[0]+cost.detach() == pytest.approx(1., abs=1.e-5)
    (residual.square().mean()+cost).backward()
    for p in m.parameters():
        assert p.grad.isfinite().all() and p.grad.norm() > 0


def test_q2_cache_identity(tmp_path):
    p = dict(version=VERSION, stage=2, base=['a', 'b'], prefix=['frozen'])
    old = dict(p, version=LEGACY)
    x, valid = torch.randn(4, 32), torch.ones(4, dtype=torch.bool)
    path = tmp_path/'response.pt'
    torch.save(dict(plan=old, code=x, live=valid), path)
    write(tmp_path/'ready.json', dict(plan=old, sha256=digest(path), stats={}))
    with pytest.raises(ValueError):
        existing_q2(tmp_path, dict(p, stage=3), x, valid)
    with pytest.raises(ValueError):
        existing_q2(tmp_path, dict(p, prefix=['changed']), x, valid)
    with pytest.raises(ValueError):
        existing_q2(tmp_path, p, x+1, valid)
    state, _ = existing_q2(tmp_path, p, x, valid)
    assert torch.equal(state['code'], x) and p['reused_q2'] == digest(path)


@pytest.mark.parametrize('k', [2, 3])
def test_packed_objective_and_per_update_calibration(k):
    from gaussian_jscc.coordinated_objective import PackedSamples, step_gradients, METRICS
    from gaussian_jscc.coordinated_direction import CONSISTENCY
    from gaussian_jscc.progressive_power import response_loss

    m = bank_for_test()[k-1]
    d = m.width
    valid = torch.arange(256)[None] < torch.tensor([2, 1, 21, 256])[:, None]
    code = torch.randn(4, 256, d)*valid[..., None]
    f = torch.randn(4, 256, 64, d).half()*valid[..., None, None]
    state = dict(code=code, live=valid, factors=f, scale=.002,
                 wire_mean=wire_mean(torch.randn(4, 256, m.prefix_width), valid))
    src = PackedSamples(state, 4, 'cpu')
    assert len(src.factors) == 1+int(valid.sum())
    r = torch.randn_like(code).requires_grad_()
    order = torch.tensor([1, 0, 3, 2])
    stats, deriv = src.response(src.rows[order], r, .05, chunk=3)
    loss, ref = response_loss(r, f[order].float()*.002, torch.zeros(4, 16, 64), .05)
    torch.testing.assert_close(stats, ref[:3])
    torch.testing.assert_close(deriv, torch.autograd.grad(loss, r)[0])
    with pytest.raises(ValueError):
        PackedSamples(dict(state, prefix=torch.ones(1)), 4, 'cpu')

    rng = torch.Generator().manual_seed(74)
    opt = torch.optim.AdamW(m.parameters(), lr=.001)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        record = step_gradients(m, src, rng, rng)
        data = dict(zip(METRICS, record.tolist(), strict=True))
        assert torch.isfinite(record).all() and not record.requires_grad
        assert data['relative_grad'] == pytest.approx(CONSISTENCY, abs=1.e-6)
        assert data['local_main_grad'] > 0 and data['shared_grad'] > 0
        assert data['direction_overlap'] > .25
        assert all(w.grad is not None and w.grad.isfinite().all() for w in m.parameters())
        assert all(w.grad.stride() == w.stride() for w in m.parameters())
        opt.step()


@pytest.mark.parametrize('width', [32, 48])
def test_partial_normalization_uses_full_trace_and_keeps_basis(width):
    from gaussian_jscc.progressive_power_cache import compile_response
    torch.manual_seed(701)
    live = torch.arange(256)[None] < torch.tensor([3, 5])[:, None]
    code = torch.randn(2, 256, width)*live[..., None]
    current = torch.randn(8, 64, width)
    current[0].zero_()
    current[1] *= 1.e-23
    current[2] *= 12.
    prefix = torch.zeros(8, 64)
    trace = current.double().square().sum((1, 2))
    trace[3] *= 100  # 前档贡献也必须计入分母
    baseline, _ = compile_response(code, live, current, prefix, trace, need_basis=True)
    partial, stats = compile_response(code, live, current, prefix, trace, need_basis=True, partial=True)
    assert stats['point_alpha'] == .5 and stats['responsive'] == 7
    torch.testing.assert_close(partial['projector'], baseline['projector'], rtol=0., atol=0.)
    expected = current.double()*torch.where(trace > 0, trace.pow(-.25), 0.)[:, None, None]
    expected *= (2/expected.square().sum()).sqrt()
    actual = partial['factors'][live].double()*partial['scale']
    assert not actual[0].any() and not partial['factors'][~live].any()
    assert float((actual-expected).norm()/expected.norm()) < .001
    assert float(actual.square().sum()) == pytest.approx(2, abs=1.e-6)


@pytest.mark.parametrize('partial', [False, True])
def test_enhancement_training_and_replay_compatibility(tmp_path, monkeypatch, partial):
    import json
    from types import SimpleNamespace
    from gaussian_jscc import progressive_power_training as training
    from gaussian_jscc.progressive_power import TRAIN, MODES
    from gaussian_jscc.progressive_power_cache import cache_dir, frozen_prefix
    from gaussian_jscc.progressive_power_eval import variants, direction_summary
    from gaussian_jscc.online_geometry_training import load

    hashes = ['test1', 'test2', 'test3']
    monkeypatch.setattr(training, 'base_state', lambda path, level: (None, hashes[:level]))
    first = tmp_path/'q1/train/final.pt'
    first.parent.mkdir(parents=True)
    torch.manual_seed(600)
    torch.save(dict(plan=dict(version=LEGACY, stage=1, base=hashes[:1], prefix=[], steps=45000),
                    step=45000, model=network(1).state_dict()), first)
    prefix = [digest(first)]
    for level in (2, 3):
        d = level*16
        for layout in MODES:
            for name in TRAIN:
                folder = cache_dir(tmp_path, level, name, layout)
                folder.mkdir(parents=True)
                p = dict(version=VERSION, stage=level, scene=name, base=hashes[:level], prefix=prefix,
                         layout=layout, snr_db=10., split='validation', views=['a'], training_views=['b'],
                         draws=[1], training_draws=[2, 3, 4, 5, 6, 7, 8, 9], probes=8)
                if partial:
                    p['point_alpha'] = .5
                live = torch.arange(256)[None] < torch.tensor([23, 17])[:, None]
                path = folder/'response.pt'
                torch.save(dict(plan=p, code=torch.randn(2, 256, d)*live[..., None], live=live,
                                factors=torch.randn(2, 256, 64, d).half(), scale=.01,
                                wire_mean=torch.randn(2, 16, ENDS[level-1]),
                                projector=torch.diag(torch.arange(d).float())), path)
                write(folder/'ready.json', dict(plan=p, sha256=digest(path)))
        args = SimpleNamespace(out=tmp_path, base=tmp_path, stage=level, steps=15, batch=1,
                               device='cpu', lr=.0008, seed=42, coordinated=True, partial_normalization=partial)
        with pytest.raises(ValueError):
            training.inventory(tmp_path, level, hashes[:level], prefix, version=VERSION, partial=not partial)
        training.train(args)
        folder = tmp_path/f'q{level}'/'train'
        row = json.loads((folder/'metrics_from_000000.jsonl').read_text())
        assert row['step'] == 15 and len(row['by_scene_layout']) == 6
        assert row['relative_grad'] == pytest.approx(.2)
        assert 'prefix_cross' not in row
        path = folder/'final.pt'
        target = load(path)
        assert target['plan'].get('point_alpha', 1.) == (.5 if partial else 1.)
        with pytest.raises(ValueError):
            frozen_prefix(tmp_path, hashes, level, 'cpu', coordinated=True, partial=not partial)
        assert target['training_ratio'] == 1.45 and 'gain.weight' not in target['model']
        path.unlink()
        training.train(args)
        actual = load(path)
        for key, v in actual['model'].items():
            torch.testing.assert_close(v, target['model'][key], atol=0, rtol=0)
        bank, ids = frozen_prefix(tmp_path, hashes, level, 'cpu', coordinated=True)
        assert ids == prefix+[digest(path)] and ids[0] == digest(first)
        prefix = ids
        with pytest.raises(ValueError):
            frozen_prefix(tmp_path, hashes, level, 'cpu')
        assert not any(w.requires_grad for layer in bank for w in layer.parameters())
        assert [x[0] for x in variants(bank)] == (['base', 'prefix']+
                                                 (['q1_only'] if level == 3 else [])+['protected'])
        x = torch.randn(48, ENDS[level])
        q = torch.full((48,), level)
        dirs = []
        sent = transform(x, q, [1, 32, 15], bank, None, 2, directions=dirs)
        t = torch.cat(dirs)
        assert t.shape == (3, level*4, 4)
        scores = []
        for i in range(4):
            dirs = []
            transform(sent+.2*torch.randn_like(sent), q, [1, 32, 15], bank, .04, 1, directions=dirs)
            scores.append(torch.cat(dirs))
        summary = direction_summary([t]+scores)
        truth = torch.stack([similarity(t[i], obs[j]) for i in range(3) for j in range(3) if j != i
                             for obs in scores]).mean()
        assert summary['cross_group'] == pytest.approx(truth.item(), abs=2e-6)
