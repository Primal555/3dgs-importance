from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import directional_supervision as supervision
from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.context_wire_calibration import BlockReplay
from gaussian_jscc.directional_protection import DirectionalProtection
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage, frozen_digest
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.training import full_scene_step
from test_spatial_content import activate, content
from test_spatial_variants import variant
from test_wire_prefix_repair import forward, pair


@torch.no_grad()
def perturb(module):
    for layer in module.layers:
        layer.mix.normal_(std=.12)
        for head in (layer.first, layer.second):
            head[-1].weight.normal_(std=.3)


@pytest.mark.parametrize('width', [16, 32, 48])
def test_energy_inverse_and_tied_parameters(width):
    torch.manual_seed(42)
    m = DirectionalProtection(width)
    x = torch.randn(4, 17, width)
    x[0] = 0.
    x[1] *= 1.e-7
    assert torch.equal(x, m(x))
    perturb(m)
    z = m(x)
    torch.testing.assert_close(x.square().sum(-1), z.square().sum(-1), rtol=2.e-6, atol=1.e-18)
    assert not torch.equal(z, x)
    torch.testing.assert_close(m.inverse(z), x, rtol=2.e-6, atol=2.e-6)
    torch.testing.assert_close(m.ideal_conditions(x, z), x, rtol=2.e-6, atol=2.e-6)
    noisy = z + .22*torch.randn_like(z)
    assert not torch.equal(m.inverse(noisy), m.ideal_conditions(x, noisy))
    (m.inverse(noisy)-x).square().mean().backward()
    assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in m.parameters())


@pytest.fixture
def protected(content):
    _, geom, f, q = content
    base = variant(content, 'split')
    expected_rng = torch.get_rng_state()
    torch.manual_seed(42)
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, directional_protection=True))
    model.eval().set_scene_geometry(geom)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert 'directional_protection' not in base.layer_config.to_dict()
    assert model.identity() != base.identity()
    assert torch.equal(forward(model, f, q)[1], forward(base, f, q)[1])
    activate(model)
    for layer in model.protection:
        perturb(layer)
    return model, geom, f, q


@torch.no_grad()
def test_packet_prefix_and_replay(protected, tmp_path):
    model, geom, f, q = protected
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    wire = forward(model, f, q, True)[2]
    z, scales = wire['transmitted'], wire['scales']
    assert not torch.equal(z, wire['canonical'])
    torch.testing.assert_close(wire['canonical_received'], wire['canonical'], rtol=2.e-6, atol=2.e-6)
    assert not z[~model.symbol_mask(q, z.size(-1))].any()
    for k in (1, 2):
        prefix, gains = model.encode(data[..., 59:], q.clamp_max(k), 10., xyz=xyz)
        assert torch.equal(z[..., :model.prefix_widths[k]], prefix)
        assert torch.equal(scales[:, :k], gains)
    rx = model.transmit(z, 10.).masked_fill(~model.symbol_mask(q, z.size(-1)), 0.)
    y, _ = model.receive(rx, scales, q, xyz, 10., noise_variance=.05)
    replay = BlockReplay(model, rx, scales, q, xyz, .05**.5)
    torch.testing.assert_close(replay.decode(2, (1., 1.)), model.semantic.decode(y, q > 0, xyz))
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    for clean in (False, True):
        folder = tmp_path/str(clean)
        size, _ = export_packet(model, scene, [data], [q], 10., 42, folder, noiseless=clean)
        assert size['payload_complex_symbols'] == int(torch.tensor([0, 8, 24, 48])[q].sum())
        expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
        torch.testing.assert_close(receive_packet(model, folder), expected)


def test_directional_replay_and_calibration(protected, monkeypatch):
    model, geom, f, layout = protected

    def probes(points, cameras, scene, count, rng):
        return torch.randn(count, *points.shape, generator=rng)
    monkeypatch.setattr(supervision, 'pixel_probes', probes)

    class Render:
        def backward_scene(self, points):
            loss = points.square().mean()
            loss.backward()
            return loss.detach()

    cameras = [SimpleNamespace(image_name=i) for i in range(6)]
    for tier in range(1, 4):
        q = layout.clamp_max(tier)
        data = masked_batch(model, f, q)
        opt = configure_stage(model, tier, 1.e-4)
        model.train()
        frozen = frozen_digest(model)
        calibration = {}
        task = supervision.DirectionalUpdate(Render(), model, tier, None, cameras, 10., 993, calibration)

        def batch(d, q):
            pred, y, wire = model.forward_cached(d[..., :59], d[..., 59:], q, 10.)
            raw = pred[q > 0]
            if torch.is_grad_enabled():
                task.observe(raw, q, wire)
            return raw, y.square().mean()+wire['wire_loss'], {}

        full_scene_step(model, [(data, q)]*2, geom, 10., 'awgn', task, batch_forward=batch)
        grad = [p.grad.clone() for p in model.encoders[tier-1].parameters() if p.grad is not None]
        stats = task.finish()
        assert stats['gradient_ratio'] == pytest.approx(.2)
        assert stats['projected_noise_ratio'] > 0 and stats['ideal_condition_ratio'] > 0
        assert 0 < stats['radial_sensitivity_share'] < 1
        assert all(torch.equal(a, b) for a, b in zip(grad, (p.grad for p in model.encoders[tier-1].parameters()
                                                           if p.grad is not None), strict=True))
        opt.step()
        assert frozen == frozen_digest(model)


def test_directional_schedule_and_comparison(monkeypatch):
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 '
           '--spatial-content --spatial-variant split --local-response-weight .1').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(cli+extra))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan)
    monkeypatch.setattr(paired, 'load', lambda x:x)
    monkeypatch.setattr(paired, 'restore_context', lambda p, r, d, through: through)
    base = make([])
    new = make(['--directional-protection', '--through-tier', '1'])
    p = new['plan']
    assert p['total_updates'] == 19122
    sched = p['directional_protection']
    assert sched['uniform_updates'] + sched['mixed_updates'] == 117 and sched['mixed_updates'] > 0
    assert paired.channel_pair(base, new, {}, 'cpu') == dict(baseline=1, spatial=1)
    base['plan']['settings']['snr'] = 5.
    with pytest.raises(ValueError):
        paired.channel_pair(base, new, {}, 'cpu')
