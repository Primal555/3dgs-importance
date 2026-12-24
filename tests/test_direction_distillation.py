from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import direction_distill_replay as replay
from gaussian_jscc import direction_distillation as dd
from gaussian_jscc.codeword_sensitivity import random_frame
from gaussian_jscc.data import to_raw
from gaussian_jscc.direction_distill_experiment import train_step
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


def fixture(n=3, width=8):
    rng = torch.Generator().manual_seed(7)
    target = random_frame(n*width, 8)[..., :4].contiguous().view(n, width, 16, 4)
    valid = torch.ones(n, width, 3, dtype=torch.bool)
    valid[:, -1] = False
    return dd.SenderCache(torch.randn(n, width, 200, generator=rng),
                          torch.randint(width, (n, width, 3), generator=rng), valid,
                          torch.randn(n, width, 3, 5, generator=rng), target, valid.any(-1), n*width-1)


def test_orthogonal_invariant_and_unresponsive_labels():
    v = random_frame(11, 6)
    r = random_frame(11, 7)
    v[-1] = r[-1]
    with pytest.raises(ValueError):
        dd.teacher_labels(dict(local=v, random=r), 11)
    target, mask = dd.teacher_labels(dict(local=v, random=r), 10)
    rotated = target @ torch.linalg.qr(torch.randn(4, 4)).Q
    rotated[-1].zero_()
    assert abs(float(dd.direction_loss(rotated, target, mask))) < 1.e-6
    assert float(dd.direction_loss(v[..., 4:], target, mask)) == pytest.approx(1.)


def test_sender_independent_of_label_and_validity_and_reproducible_gradient():
    net = dd.DirectionSender()
    cache = fixture()
    original = cache.predict(net, 1)
    torch.testing.assert_close(original.transpose(-1, -2) @ original,
                               torch.eye(4).expand(len(original), 4, 4), atol=2.e-6, rtol=2.e-6)
    old_target = cache.target.clone()
    cache.target.zero_()
    torch.testing.assert_close(cache.predict(net, 2), original)
    cache.target.copy_(old_target)
    # 保持总能量不变，交换码字分量，检查方向头能读取码字内容。
    cache.features[..., -16:] = cache.features[..., -16:].flip(-1)
    assert not torch.allclose(cache.predict(net, 3), original)
    opt = torch.optim.AdamW(net.parameters(), lr=3.e-4)
    rng = torch.Generator().manual_seed(42)
    stats = train_step(net, opt, cache, 2, rng)
    assert stats['supervised'] == 14 and stats['grad_norm'] > 0
    for branch in (net.latent, net.attributes, net.symbols, net.condition, net.edges):
        assert branch[0].weight.grad.norm() > 0


@pytest.mark.parametrize('percent', [5, 12])
def test_exact_inverse_and_energy_caps(percent):
    z = torch.randn(19, 16)
    z[0] = 0.
    z[1, :4] = 0.
    z[2, 4:] = 0.
    axes = torch.eye(16)[None, :, :4].expand(len(z), -1, -1)
    eps = torch.randn(4, *z.shape)*.22
    eps[0].zero_()
    obs, audit = dd.exact_replay(z, eps, axes, axes, percent)
    torch.testing.assert_close(obs[0], z)
    assert audit['reference_percent'] == pytest.approx(audit['actual_percent'])
    assert audit['peak_point_error'] < 2.e-6
    assert audit['max_power_ratio'] <= 4.000001 and audit['min_donor_ratio'] >= .749999
    assert 0 < audit['actual_percent'] <= percent
    torch.testing.assert_close(obs[:, :3], z[:3]+eps[:, :3])
    # 参考方向只做诊断，替换教师不会改变 C 组收包。
    other, _ = dd.exact_replay(z, eps, axes, random_frame(len(z), 3)[..., :4], percent)
    torch.testing.assert_close(obs, other)


def test_unseen_gram_and_pair_overlap_match_enumeration():
    frame = random_frame(8, 24)[..., :4]
    mask = torch.tensor([1, 0, 1, 1, 1, 0, 1, 1], dtype=torch.bool)
    gram = frame @ frame.transpose(-1, -2)
    summary = dd.frame_statistics(frame, frame, mask, gram, chunk=3)
    pairs = [dd.overlap(a, b) for i, a in enumerate(frame[mask]) for b in frame[mask][:i]]
    assert summary['pair_overlap'] == pytest.approx(float(torch.stack(pairs).mean()))
    assert summary['validation_coverage'] == pytest.approx(1.)
    assert summary['teacher_overlap'] == pytest.approx(1.)


@torch.no_grad()
def test_abc_replay_agrees_with_separate_receiver(content, monkeypatch, tmp_path):
    base, geom, f, q = content
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant='split')).eval()
    activate(model)
    model.requires_grad_(False)
    model.set_scene_geometry(geom)
    q = q.clamp_max(1)
    live = q > 0
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    details = forward(model, f, q)[2]
    clean, scales = details['transmitted'][live][:, :16], details['scales'][:, :1]
    noise = torch.randn(4, *clean.shape)*.22
    def decode(v):
        y = model.receive(replay.pack(v, live), scales, q, xyz, 10., noise_variance=.05)[0]
        return to_raw(model.semantic.decode(y, live, xyz)[live], geom, model)
    def measure(pts, *args):
        return pts[..., 11:13].double().square().mean(1)[None]+.01
    monkeypatch.setattr(replay, 'render_errors', measure)
    monkeypatch.setattr(replay, 'receiver_batches', lambda *args: [
        (slice(None), None, live, None, scales, q, xyz)])
    original = measure(torch.stack([decode(clean+x) for x in noise]))
    zero = measure(decode(clean)[None])
    reference = dict(natural=(original*1.1).tolist(), zero=(zero*1.2).tolist())
    tx = SimpleNamespace(clean=SimpleNamespace(received=clean),
                         draw=lambda attr, i: SimpleNamespace(received=clean+noise[i]))
    noise = clean+noise-clean
    rx = SimpleNamespace(frame=torch.cat((geom.lower, geom.span)), power=.1, unit=xyz, gains=scales)
    monkeypatch.setattr(replay, 'decoded_scene', lambda attr, p, rx, b: decode(p.received))
    scene = SimpleNamespace(name='toy', raw=f.flatten(0, 1)[live.flatten()])
    cache = fixture(1, len(clean)+1)
    archive = dict(mse_view_trial_reference=reference, uses=1, fields={})
    digest = replay.packet_digest(clean, noise, rx)
    bundle = replay.Replay(scene, tx, rx, [], archive, cache, noise, torch.eye(16).expand(len(clean), -1, -1),
                           tuple(range(len(noise))), digest)
    args = SimpleNamespace(out=tmp_path, eval_chunk=2, forward_blocks=1)
    (tmp_path/'toy').mkdir()
    net = dd.DirectionSender()
    for group, sender in [('B', None), ('C', net)]:
        result = replay.evaluate(args, model, bundle, sender=sender, step=600 if sender else 0)
        if sender is None:
            assert result['replay_max_db'] < .01 and result['historical_natural_max_db'] > .1
        torch.testing.assert_close(torch.as_tensor(result['mse_view_trial_reference']['zero'], dtype=torch.double), zero)
        frame = bundle.reference if sender is None else cache.predict(net, 1)
        for pct in (5, 12):
            obs = dd.exact_replay(clean, noise, frame, bundle.reference, pct)[0]
            expected = measure(torch.stack([decode(v) for v in obs]))
            actual = result['mse_view_trial_reference'][f'{group}_{pct}']
            torch.testing.assert_close(torch.as_tensor(actual, dtype=torch.double), expected, atol=1.e-6, rtol=2.e-5)
    different = replace(bundle, packet_hash=replay.packet_digest(clean, -noise, rx))
    with pytest.raises(ValueError, match='续训收包变化'):
        replay.evaluate(args, model, different)
    with pytest.raises(ValueError, match='本机原接收器'):
        replay.check_baseline(model, bundle, dict(natural=(original*1.1).tolist()), 2)
