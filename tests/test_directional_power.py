from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import directional_power as dp
from gaussian_jscc.codeword_sensitivity import random_frame
from gaussian_jscc.data import to_raw
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


def directions(n):
    return {k: random_frame(1 if k == 'shared' else n, i)[..., :4] for i, k in enumerate(dp.LABELS)}


def test_common_transfer_clips_degenerate_points_for_all_controls():
    z = torch.ones(5, 16)
    z[1, :4] = 0.
    z[2, 4:] = 0.
    z[3] = 0.
    z[4, :4] = .01
    frames = directions(len(z))
    frames['shared'] = torch.eye(16)[None, :, :4]
    moved = dp.budgets(z, frames)
    for pct, d in moved.items():
        assert d[0] > 0 and not d[1:4].any()
        assert d[4] <= 3*dp.energy(z[4:, :4].double())
        for u in frames.values():
            y, up, down, audit = dp.transfer(z, u.double(), d)
            assert audit['max_power_ratio'] <= dp.MAX_RATIO+1.e-6
            assert audit['min_donor_ratio'] >= dp.DONOR_FLOOR-1.e-6
            torch.testing.assert_close(y[1:4], z[1:4])
            torch.testing.assert_close(dp.energy(y), dp.energy(z))
    with pytest.raises(ValueError):
        dp.budgets(z, dict(frames, local=frames['local']*1.1))


def test_same_noise_and_exact_power_per_point_for_both_transfer_levels():
    rng = torch.Generator().manual_seed(7)
    z = torch.randn(256, 16, generator=rng)
    observed = z+torch.randn(4, *z.shape, generator=rng)*.22
    frames = directions(len(z))
    packets, data = dp.packets(z, observed, frames)
    assert torch.equal(packets['natural'], observed)
    for pct, amount in dp.budgets(z, frames).items():
        for key, frame in frames.items():
            u = frame.double()
            sent, up, down, _ = dp.transfer(z, u, amount)
            name = f'{key}_{pct}'
            torch.testing.assert_close(dp.energy(sent), dp.energy(z))
            increase = dp.energy(dp.project(sent.double(), u))-dp.energy(dp.project(z.double(), u))
            torch.testing.assert_close(increase, amount, atol=4.e-6, rtol=2.e-6)
            expected = dp.recover((observed-z).double(), u, up, down)
            torch.testing.assert_close((packets[name]-z).double(), expected, atol=1.e-6, rtol=2.e-6)
            assert data[name]['protected_noise_ratio'] < 1 < data[name]['remaining_noise_ratio']


def test_cached_frames_follow_recipe_and_do_not_refit(monkeypatch, tmp_path):
    tx = SimpleNamespace(ids=range(3))
    full = {k: random_frame(1 if k == 'shared' else 3, 10) for k in dp.LABELS}
    monkeypatch.setattr(dp, 'fit_directions', lambda *args: (full, {}, None))
    def cached(seed):
        return dp.cached_directions(None, tx, None, SimpleNamespace(name='toy'), 1,
                                    dict(selection_seed=seed), None, tmp_path)
    first = cached(13)
    monkeypatch.setattr(dp, 'fit_directions', lambda *args: pytest.fail('unexpected refit'))
    second = cached(13)
    assert all(torch.equal(first[k], second[k]) for k in dp.LABELS)
    with pytest.raises(ValueError):
        cached(14)


@torch.no_grad()
def test_paired_replay_matches_individual_q1_decoder(content, monkeypatch):
    base, geom, f, q = content
    attr = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(attr)
    attr.requires_grad_(False)
    attr.set_scene_geometry(geom)
    q = q.clamp_max(1)
    live = q > 0
    xyz = delivered_positions(f[..., :3], q, attr.cfg)
    info = forward(attr, f, q)[2]
    clean = info['transmitted'][live][:, :16]
    scales = info['scales'][:, :1]
    rng = torch.Generator().manual_seed(71)
    obs = clean+torch.randn(4, *clean.shape, generator=rng)*.22
    def decode(v):
        y = attr.receive(dp.pack(v, live), scales, q, xyz, 10., noise_variance=.05)[0]
        return to_raw(attr.semantic.decode(y, live, xyz)[live], geom, attr)
    def measure(pts, *args):
        return pts[..., 11:13].double().square().mean(1)[None]+.01
    monkeypatch.setattr(dp, 'render_errors', measure)
    monkeypatch.setattr(dp, 'receiver_batches', lambda *args: [
        (slice(None), None, live, None, scales, q, xyz)])
    reference = dict(natural=measure(torch.stack([decode(v) for v in obs])).tolist(),
                     zero=measure(decode(clean)[None]).tolist())
    tx = SimpleNamespace(ids=range(len(clean)), clean=SimpleNamespace(tiers=q[live], received=clean),
                         draw=lambda m, i: SimpleNamespace(received=obs[i]))
    rx = SimpleNamespace(frame=torch.cat((geom.lower, geom.span)), power=.1, unit=xyz)
    scene = SimpleNamespace(name='toy', raw=f)
    frames = directions(len(clean))
    actual = dp.evaluate(attr, tx, rx, scene, [], 1, dict(attribute_draws=list(range(4))), frames,
                         dict(mse_view_trial_reference=reference))
    for label, packets in dp.packets(clean, obs, frames)[0].items():
        expected = measure(torch.stack([decode(x) for x in packets]))
        torch.testing.assert_close(torch.as_tensor(actual['mse_view_trial_reference'][label], dtype=torch.float64),
                                   expected, rtol=2.e-5, atol=1.e-7)
