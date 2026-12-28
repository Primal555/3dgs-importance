import pytest
import torch

from gaussian_jscc.low_energy_axes import band_alignment, centered, spectrum, bands
from gaussian_jscc.low_energy_replay import contributions, split_gain
from gaussian_jscc.low_energy_receiver import (
    Independent, columns, input_slice, leading_frame, moments, observations, profile_projection,
    regression, sources_for, upper)
from gaussian_jscc.jacobian_axis import known_map
from gaussian_jscc.coordinated_direction import CoordinatedDirection
from gaussian_jscc.independent_direction import pad_blocks
from gaussian_jscc.mean_direction_model import grouped
from gaussian_jscc.progressive_power import TRAIN, network, section


@pytest.mark.parametrize('width', [16, 32, 48])
def test_spectrum_and_complement(width):
    torch.manual_seed(110)
    live = torch.arange(256)[None] < torch.tensor([256, 92, 1])[:, None]
    z = torch.randn(3, 256, width, dtype=torch.double).masked_fill(~live[..., None], 0.)
    d, count = centered(z, live)
    u, valid, null, low, power = spectrum(d, count, .05)
    assert (null[0].sum(-1) == width-15).all()
    assert null[1, 5].sum() == width-11
    assert valid[2].sum() == 0
    assert (null <= low).all()
    assert (d @ (u*null.unsqueeze(-2))).abs().max() < 1.e-9
    truth = torch.eye(width, dtype=z.dtype)
    totals = bands(u, valid, null, low, power, truth)
    torch.testing.assert_close(totals[2]+totals[3], totals[0])
    torch.testing.assert_close(totals[:, 0], totals[:, 2])
    torch.testing.assert_close(totals[0, 1], d.square().sum())
    frame = torch.linalg.qr(torch.randn(3, 16, width, width//4, dtype=z.dtype)).Q
    proj, _, _, mask, _ = spectrum(d, count, .05, frame)
    torch.testing.assert_close(proj @ proj.mT, frame @ frame.mT)
    common = truth[:, :width//4]
    ratio = 1+torch.rand(count.shape, dtype=z.dtype)
    full = torch.ones_like(mask)
    y = known_map(z, live, common, frame, ratio)[0]
    for variance in (None, 0., .05):
        x = z if variance is None else y
        torch.testing.assert_close(split_gain(x, live, common, proj, ratio, full, variance),
                                   known_map(x, live, common, frame, ratio, variance)[0])
    mask = torch.rand(mask.shape) < .3
    for enabled in (mask, ~mask, full, ~full):
        sent = split_gain(z, live, common, proj, ratio, enabled)
        torch.testing.assert_close(sent.square().sum((1, 2)), z.square().sum((1, 2)))
        recovered = split_gain(sent, live, common, proj, ratio, enabled, 0.)
        torch.testing.assert_close(recovered, z)


def test_attribution():
    v = contributions(2., 4., 1., 5.)
    assert v['low'] == 3 and v['high'] == 0 and v['interaction'] == 2.
    assert v['low']+v['high'] == v['both']


def test_per_degree_threshold_and_zero_signal():
    diff = torch.zeros(1, 2, 16, 16, dtype=torch.double)
    diff[0, 0, :2, 0] = torch.tensor([.1, -.1])
    diff[0, 0, :3, 1] = torch.tensor([.2, .2, -.4])
    count = torch.tensor([[[3.], [2.]]])
    ref = spectrum(diff, count, .05)
    _, valid, null, low, _ = ref
    assert valid.all() and null[0, 0].sum() == 14 and low[0, 0].sum() == 15
    assert null[0, 1].all() and low[0, 1].all()
    u = torch.zeros(1, 2, 16, 1, dtype=torch.double)
    u[..., 1, :] = .8
    u[..., 2, :] = .6
    align = band_alignment(ref, spectrum(diff, count, .05, u))
    torch.testing.assert_close(align[3], torch.full((2,), .36, dtype=torch.double))


def test_observation_columns_are_prefix_safe_and_masked():
    torch.manual_seed(322)
    wave = torch.randn(2, 256, 96)
    live = torch.arange(256)[None] < torch.tensor([241, 53])[:, None]
    all_x, active = observations(wave, live)
    assert not active[0, -1] and active[1, 3] and not active[1, 4]
    for k in (1, 2, 3):
        for mode in ('current', 'prefix'):
            sl = input_slice(k, mode)
            ids = columns(96, sl, wave.device)
            short, mask = observations(wave[..., sl], live)
            assert torch.equal(active, mask)
            torch.testing.assert_close(short, all_x[..., ids])
            changed = wave.clone()
            changed[~live] = 123.
            changed[..., :sl.start] += 3.
            changed[..., sl.stop:] -= 7.
            torch.testing.assert_close(short, observations(changed, live)[0][..., ids])
    for s in TRAIN:
        assert set(sources_for(s)) == set(TRAIN)-{s}


def test_conditional_readout_and_projection_overlap():
    torch.manual_seed(163)
    u = torch.linalg.qr(torch.randn(16, 4)).Q
    proj = u @ u.T
    x = torch.randn(120, 25)
    a, b = moments(x, upper(proj).expand(len(x), -1))
    w, bias = regression(a, b, torch.arange(x.size(-1)))
    estimated = leading_frame(x[:2] @ w+bias, 16)
    torch.testing.assert_close(estimated @ estimated.mT, proj.expand(2, 16, 16))
    selected = torch.tensor([[True, True, False, False]]).expand(2, 4)
    ratio = torch.ones(2, 1)
    receiver = Independent.__new__(Independent)
    receiver.params = {(1, 'prior'): (u,)}
    result = receiver.metrics({1: (estimated, ratio, torch.ones(2, dtype=torch.bool))},
                              {1: dict(energy=u.expand(2, 16, 4), ratio=ratio, energy_low=selected)})
    for key in ('all', 'low', 'high'):
        assert result[1][key] == pytest.approx(1., abs=1.e-5)
        assert result[1]['prior_'+key] == pytest.approx(1., abs=1.e-5)
    assert result[1]['ratio_mae'] == 0.


def test_standalone_readout_cache_and_actual_gain(tmp_path):
    from gaussian_jscc.low_energy_axes import VERSION
    from gaussian_jscc.online_geometry_training import digest, write
    from gaussian_jscc.value_experiment import save

    folder = tmp_path/'calibration'/'truck'
    folder.mkdir(parents=True)
    params, profiles = {}, {}
    layers = [network(1), CoordinatedDirection(2), CoordinatedDirection(3)]
    for k, net in enumerate(layers, 1):
        axes = net.basis[:, :net.rank]
        bias = upper(axes @ axes.T)
        profiles[k] = profile_projection(bias.expand(2, 16, -1), net.width)
        for mode in ('current', 'prefix'):
            size = len(columns(96, input_slice(k, mode), 'cpu'))
            params[k, mode] = (torch.zeros(size, bias.numel()), bias)
    save(folder/'weights.pt', params)
    write(folder/'complete.json', dict(version=VERSION, excluded='truck', sources=sources_for('truck'),
          profiles=profiles, sha256=digest(folder/'weights.pt')))
    receiver = Independent(tmp_path, 'truck', layers, [256, 91], 'cpu')
    y = torch.randn(347, 96)
    r1, _ = receiver.restore(y, .05, 'current', 0)
    r2, _ = receiver.restore(y, .05, 'prefix', 0)
    torch.testing.assert_close(r1, r2)
    assert len(receiver.cache) == 5
    r3, _ = receiver.restore(y, .02, 'prefix', 0)
    assert (r3-r2).abs().max() > 0
    r4, _ = receiver.restore(y, .02, 'prefix', 1)
    torch.testing.assert_close(r3, r4)
    # 接收端读出的方向与发送一致时，通过同一条独立接收路径可还原干净码字。
    packed, live = pad_blocks(y, [256, 91])
    sent = []
    for k, net in enumerate(layers, 1):
        x = packed[..., section(k)]
        _, mu, count = grouped(x, live)
        ratio = net.decide(mu, count, None)[1] if k == 1 else torch.full_like(count, 1.45)
        frame = net.basis[:, :net.rank]
        sent.append(known_map(x, live, frame, frame.expand(2, 16, -1, -1), ratio)[0][live])
    restored, _ = receiver.restore(torch.cat(sent, -1), 0., 'prefix', None)
    torch.testing.assert_close(restored, y, atol=1.e-5, rtol=2.e-5)
    receiver.pool.shutdown()


def test_low_rank_noise_correction():
    # 全部关闭差异轴时，均值保护与其他自由度的扣噪数量仍应相加为总维数。
    torch.manual_seed(48)
    live = torch.arange(256)[None] < 97
    x = torch.randn(1, 256, 16, dtype=torch.double).masked_fill(~live[..., None], 0.)
    eye = torch.eye(16, 4, dtype=x.dtype)
    mask = torch.zeros(1, 16, 4, dtype=torch.bool)
    ratio = x.new_full((1, 16, 1), 1.45)
    std2 = .05
    d, count = centered(x, live)
    selected = (x.reshape(1, 16, 16, 16)-d)[..., :4]
    mass = (selected.square()*live.view(1, 16, 16, 1)).sum()
    a = mass-std2*4*(count > 0).sum().item()
    b = x.square().sum()-mass-std2*(97*16-4*7)
    expected = x.clone()
    expected[..., :4] -= .25*selected.flatten(1, 2)*live.unsqueeze(-1)
    expected *= ((a+b)/(a*9/16+b)).sqrt()
    result = split_gain(x, live, eye, eye.expand(1, 16, 16, 4), ratio, mask, std2)
    torch.testing.assert_close(result, expected)
