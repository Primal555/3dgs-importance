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
