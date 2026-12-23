from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import spatial_protection as protection
from gaussian_jscc.data import to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from gaussian_jscc.spatial_noise_paths import Receiver
from gaussian_jscc.spatial_protection import allocate, calibration, observation, scan_factors
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_equal_energy_transfer_even_for_sparse_or_uneven_blocks(dtype):
    energy = torch.tensor([[.001, 4., 1., 1.], [1., 0., 0., 0.], [0., 0., 0., 0.], [4., 1., 2., 1.]], dtype=dtype)
    live = torch.tensor([[True, True, True, False]]).expand_as(energy)
    scores = {'first': -energy, 'last': energy}
    gains, masks, moved = allocate(energy, live, scores)
    torch.testing.assert_close(moved.flatten(), torch.tensor([.001, 0., 0., .21], dtype=torch.float64))
    for k, g in gains.items():
        delta = (g.double().square()-1)*energy
        # 极小转移量的误差受整块能量和增益存储精度共同限制。
        tolerance = 2*torch.finfo(dtype).eps*energy.double().sum(1)
        assert (delta.sum(1).abs() <= tolerance).all()
        assert ((delta.clamp_min(0).sum(1)-moved.flatten()).abs() <= tolerance).all()
        assert not masks[k][~live].any()
        assert torch.all(g[~live | (energy == 0)] == 1)
        assert g.square().min() >= .75-1.e-6 and g.square().max() <= 2+1.e-6


def test_physical_awgn_and_intact_q1():
    clean = torch.randn(6, 48, dtype=torch.float64)
    eps = torch.randn(4, 6, 48, dtype=torch.float64)*.2
    observed = clean+eps
    gain = torch.tensor([1., .9, 1.2, 1., .96, 1.15], dtype=clean.dtype)
    direct = observation(observed, clean, gain, 16, matched=False)
    matched = observation(observed, clean, gain, 16, matched=True)
    for x in (direct, matched):
        assert torch.equal(x[..., :16], observed[..., :16])
        assert torch.equal(x[:, gain == 1], observed[:, gain == 1])
    torch.testing.assert_close(direct[..., 16:], clean[:, 16:]*gain[:, None]+eps[..., 16:])
    torch.testing.assert_close(matched[..., 16:], direct[..., 16:]/gain[:, None])
    # 校准分数应预测接收端抵消缩放后源图损失下降的方向。
    grad = torch.autograd.functional.jacobian(
        lambda a: observation(observed, clean, a.exp(), 16, matched=True).square().sum(), gain.log())
    # 单位缩放走原样拷贝的快捷分支。
    expected = -2*(matched[..., 16:]*eps[..., 16:]/gain[:, None]).sum((0, 2))
    torch.testing.assert_close(grad[gain != 1], expected[gain != 1])


def test_scan_uses_one_ranking_and_moves_requested_energy_per_block():
    # 第一块中的首点仅占 1% 能量，旧版的接收上限会提前截断两档。
    clean = torch.tensor([[1., 0.], [3., 0.], [9., 3.], [0., 0.], [2., 1.], [1., 2.]])
    value = torch.tensor([2., 1., 4., 10., -1., 2.])
    gains, audit = scan_factors(clean, [4, 2], value)
    assert audit['points'] == 2 and audit['eligible'] == 5
    assert set(gains) == {'render_5_matched', 'render_12_matched'}
    for pct in (5, 12):
        key = f'render_{pct}_matched'
        g = gains[key]
        assert (g > 1).tolist() == [True, False, False, False, False, True]
        assert g[3] == 1
        assert audit[key]['actual_percent'] == pytest.approx(pct, abs=1.e-5)
        assert audit[key]['over_double_blocks'] == 1
        assert audit[key]['limited_blocks'] == 0
        for sl in (slice(4), slice(4, 6)):
            before = clean[sl].square().sum(1)
            after = (g[sl, None]*clean[sl]).square().sum(1)
            torch.testing.assert_close(before.sum(), after.sum())
            torch.testing.assert_close((after-before).clamp_min(0).sum(), before.sum()*pct/100)


def test_scan_respects_donor_floor_and_leaves_singletons_untouched():
    clean = torch.tensor([[3.], [1.], [2.], [0.]])
    gains, audit = scan_factors(clean, [2, 1, 1], torch.tensor([10., 0., 1., 1.]))
    for key, g in gains.items():
        torch.testing.assert_close(g.square(), torch.tensor([1+0.25/9, .75, 1., 1.]))
        assert audit[key]['limited_blocks'] == 2
        assert audit[key]['actual_percent'] == pytest.approx(100*.25/14, abs=1.e-5)


@pytest.mark.parametrize('tier', [1, 2])
@torch.no_grad()
def test_split_attention_and_exact_replay(content, tier):
    base, geom, f, q = content
    attr = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(attr)
    attr.set_scene_geometry(geom)
    q = q.clamp_max(tier)
    xyz = delivered_positions(f[..., :3], q, attr.cfg)
    packet = forward(attr, f, q)[2]
    signal = packet['received'][..., :attr.prefix_widths[tier]]
    r = Receiver(attr, q, xyz, packet['scales'][:, :tier], .1, 1)
    mass = r.attention_mass(signal, tier)
    torch.testing.assert_close(mass.sum(1), ((q >= tier) & r.graph.valid.any(-1)).sum(1).float())
    assert not mass[q == 0].any()
    assert torch.equal(r.attention_mass(signal), r.attention_mass(signal, 1))
    y = attr.receive(signal, r.scales, q, xyz, 10., noise_variance=.05)[0]
    ref = r.trace(signal)
    torch.testing.assert_close(ref['context'], y)
    for cut in r.cuts():
        torch.testing.assert_close(r.replay(ref, cut, torch.zeros_like(q)), ref['semantic'])


def test_pilot_cannot_use_validation():
    specs = [SimpleNamespace(views=['v'], draw=i*8192) for i in range(4)]
    scene = SimpleNamespace(record=dict(train_view_names=[str(i) for i in range(24)]))
    plan = calibration(scene, specs)
    assert len(set(plan['pilot_views'])) == 16
    assert not set(plan['pilot_draws']).intersection(s.draw for s in specs)
    scene.record['train_view_names'] = ['v']
    with pytest.raises(ValueError):
        calibration(scene, specs)


@torch.no_grad()
def test_mixed_marginal_includes_changes_at_other_points(content, monkeypatch):
    base, geom, f, q = content
    attr = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(attr)
    attr.set_scene_geometry(geom)
    attr.requires_grad_(False)
    q = q.clamp_max(2)
    live = q > 0
    xyz = delivered_positions(f[..., :3], q, attr.cfg)
    packet = forward(attr, f, q)[2]
    signal = packet['received'][..., :48]
    clean = packet['transmitted'][..., :48]
    scales = packet['scales'][:, :2]

    def decode(z):
        y = attr.receive(z, scales, q, xyz, 10., noise_variance=.05)[0]
        return to_raw(attr.semantic.decode(y, live, xyz)[live], geom, attr)

    def batches(*args):
        yield slice(None), None, live, signal.clone(), scales, q, xyz

    # 只观察 q1 点的外观，扰动 q2 增量段的梯度必须经邻域传递。
    def picture(points, *args):
        return points[q[live] == 1, 11:14]

    monkeypatch.setattr(protection, 'decoded_scene', lambda *args: decode(signal))
    monkeypatch.setattr(protection, 'receiver_batches', batches)
    monkeypatch.setattr(protection, 'render', picture)
    p = SimpleNamespace(tiers=q[live], received=signal[live])
    tx = SimpleNamespace(draw=lambda *args: p, clean=SimpleNamespace(received=clean[live]))
    rx = SimpleNamespace(power=.1, unit=xyz)
    scene = SimpleNamespace(degree=3, record=dict(white_background=False))
    grad = protection.marginal(attr, tx, p, rx, geom, scene, dict(pilot_draws=[0]), [(None, 0.)], 1, 16)
    assert not grad[p.tiers == 1].any()
    assert grad[p.tiers == 2].abs().sum() > 0

    def loss(a):
        z = signal.clone()
        z[..., 16:] += a*(signal[..., 16:]-clean[..., 16:])
        return picture(decode(z)).square().mean()

    finite = (loss(.01)-loss(-.01))/.02
    torch.testing.assert_close(grad.sum(), finite, rtol=.03, atol=2.e-5)
    assert all(t.grad is None for t in attr.parameters())
