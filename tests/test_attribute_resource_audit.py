from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.attribute_resource_probe import (
    auxiliary_parts, coverage, drop_axes, gradient_report, replace_fields, response_gram, select_axes,
)
from gaussian_jscc.attribute_resource_audit import observed, replay_error
from gaussian_jscc.online_geometry_scene import Packet
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec
from gaussian_jscc.progressive_power import section


def test_swaps_keep_coordinates_and_other_fields():
    ordinary, direct = torch.zeros(3, 59), torch.ones(3, 59)
    for group, cols in (
        ('shape', range(4, 11)), ('geometry', range(3, 11)), ('dc', range(11, 14)),
        ('sh', range(14, 59)), ('geometry_sh', list(range(3, 11))+list(range(14, 59))),
        ('all_attributes', range(3, 59)),
    ):
        result = replace_fields(ordinary, direct, group)
        assert torch.where(result[0] != 0)[0].tolist() == list(cols)
    assert ordinary.sum() == 0 and direct.min() == 1


@pytest.mark.parametrize('tier', (1, 2, 3))
def test_direction_removal_makes_no_change_to_other_segments(tier):
    part = section(tier)
    n = part.stop-part.start
    gram = torch.zeros(3, n, n)
    for k in range(3):
        gram[k, 2*k, 2*k] = 1
        gram[k, 2*k+1, 2*k+1] = 1
    state = torch.random.get_rng_state()
    axes, energy = select_axes(gram, torch.eye(n), seed=42)
    assert torch.equal(state, torch.random.get_rng_state())
    assert energy['sh'] == pytest.approx(energy['random'])
    assert coverage(gram, axes['sh']) == dict(geometry=0., dc=0., sh=1.)
    wire = torch.randn(17, 96, dtype=torch.double)
    keep = wire.clone()
    keep[:, part.start+4:part.start+6] = 0.
    torch.testing.assert_close(drop_axes(wire, part, axes['sh']), keep)


def test_group_jacobian_and_conflict():
    x = torch.randn(2, 8, 48, requires_grad=True)
    y = x.flatten(0, 1)
    pred = torch.cat((y[:, :11], y[:, 16:19], y[:, 21:22].expand(-1, 45)), 1)
    with pytest.raises(ValueError):
        select_axes(response_gram(pred, x, section(2), torch.Generator()), torch.eye(32), 42)
    gram = response_gram(pred, x, slice(0, 48), torch.Generator())
    assert gram[2].diagonal().nonzero().flatten().tolist() == [21]
    assert gram[1].diagonal().nonzero().flatten().tolist() == [16, 17, 18]
    assert gram[0].diagonal().nonzero().flatten().tolist() == list(range(3, 11))
    a = torch.tensor([2., 0.])
    report = gradient_report([a, -2*a, a.flip(0)])
    assert report['cosine'] == dict(geometry_dc=-1., geometry_sh=0., dc_sh=0.)
    assert report['norm']['dc'] == 4.


def test_control_matches_low_energy_subspace_on_whole_scene():
    from gaussian_jscc.attribute_resource_probe import signal_moment
    gram = torch.eye(16, dtype=torch.double).repeat(3, 1, 1)
    gram[2, :2, :2] *= 100
    wave = torch.randn(70000, 16, generator=torch.Generator().manual_seed(7), dtype=torch.double)
    wave[:, :5] *= .13
    m = signal_moment(wave, 1)
    torch.testing.assert_close(m, wave.T @ wave)
    axes, energy = select_axes(gram, m, seed=92)
    assert 0 < energy['sh'] < .005
    assert energy['random'] == pytest.approx(energy['sh'], abs=1.e-9)
    assert not torch.allclose(axes['random'] @ axes['random'].T, axes['sh'] @ axes['sh'].T)
    for kind, a in axes.items():
        removed = wave-drop_axes(wave, section(1), a)
        assert float(removed.square().sum()/wave.square().sum()) == pytest.approx(energy[kind])


def test_auxiliary_scale_and_groups():
    attr = SimpleNamespace(attr_mean=torch.zeros(56), attr_std=torch.ones(56))
    scales = dict(shape=1., opacity=1., dc=1., sh=1.)
    settings = dict(latent_weight=1., attribute_weight=.02)
    target = torch.zeros(2, 59)
    target[:, 7] = 1.
    pred = target.clone()
    pred[:, 11:14] = 2.
    z = torch.ones(2, 128)
    parts = auxiliary_parts(attr, scales, settings, pred, target, target, z, z*0.)
    assert [v.item() for v in parts] == pytest.approx([40/128, 16/128+.02*4/5, 72/128])


def test_final_partial_packet_uses_full_seed_slots():
    x = torch.zeros(3*256+17, 48)
    packet = Packet(None, [256, 256, 256, 17], None, None, x, 0)
    state = torch.random.get_rng_state()
    new = observed(LayeredAttributeCodec, packet, 7, 3)
    expected = LayeredAttributeCodec.transmit(torch.zeros(4, 256, 48), 10.,
                                              generator=torch.Generator().manual_seed(63), chunks=3)
    assert torch.equal(new.received, expected.flatten(0, 1)[:len(x)])
    assert torch.equal(state, torch.random.get_rng_state()) and not x.count_nonzero()


def test_reference_views_and_field_matching():
    spec = SimpleNamespace(views=['x'], draw=8, snr=10.)
    ref = dict(views=[dict(name='x', photo_psnr=23., source_psnr=32.)])
    old = dict(draw=8, snr_db=10., fields={'gain': 12}, received=ref)
    assert replay_error(ref, old, spec, old['fields']) == 0
    with pytest.raises(ValueError):
        replay_error(ref, old, spec, {'gain': 6})


def test_frozen_encoder_gradients_and_wire_replay():
    import numpy as np
    from gaussian_jscc.attribute_resource_probe import probe_blocks
    from gaussian_jscc.attribute_resource_audit import send, ideal, decode
    from gaussian_jscc.coordinated_direction import CoordinatedDirection
    from gaussian_jscc.data import Geometry
    from gaussian_jscc.online_geometry_scene import Source, decoded_scene
    from gaussian_jscc.priority_protected import PacketProtection
    from gaussian_jscc.progressive_allocation_codec import allocated_packet
    from gaussian_jscc.progressive_attribute_channel import LayerConfig, THREE_RATES
    from gaussian_jscc.progressive_power import network
    from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY, SemanticAttributeCodec
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(71)
        cfg = LayerConfig(rates=THREE_RATES, wire_repair=True, spatial_content=True,
                          spatial_variant='split', attribute_context=True)
        attr = LayeredAttributeCodec(SemanticAttributeCodec(PRIVATE_ONLY), cfg).eval().requires_grad_(False)
        bank = (network(1), CoordinatedDirection(2), CoordinatedDirection(3))
        attr.allocation_protection = PacketProtection(tuple(m.eval().requires_grad_(False) for m in bank), 64)
        raw = torch.rand(256+27, 59)
        geo = Geometry.fit(raw[:, :3], 16)
        scene = Source('test', raw, geo.quantize(raw[:, :3]).numpy(), geo, 3, {}, None, np.arange(len(raw)))
        state = dict(plan=dict(settings=dict(attribute_weight=.02, latent_weight=1.)),
                     loss_scales=dict(opacity=1., dc=1., sh=1., shape=1.))
        for tier in (1, 2, 3):
            tx, direct = send(attr, scene, tier, 1)
            packet, ref = allocated_packet(scene, attr, torch.full((len(raw),), tier), 3, 10., 83, 1, clean=True)
            noisy = observed(attr, tx, 83, 1)
            torch.testing.assert_close(tx.gains, packet.gains)
            torch.testing.assert_close(direct, ref)
            torch.testing.assert_close(noisy.received, packet.received)
            rx = ideal(tx, scene)
            rx.variance = .05
            original = decoded_scene(attr, packet, rx, 1)
            tested = decode(attr, noisy, rx, 1)[0]
            torch.testing.assert_close(original, tested)
            gram, report = probe_blocks(attr, scene, tier, noisy, rx, torch.tensor([0]), state, 557)
            assert gram.isfinite().all() and min(report['norm'].values()) > 0
            assert not any(p.requires_grad or p.grad is not None for p in attr.parameters())
