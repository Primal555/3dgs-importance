from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.attribute_neighborhood import neighborhood
from gaussian_jscc.context_wire_calibration import BlockReplay
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import (
    LayerConfig, LayeredAttributeCodec, configure_stage, frozen_digest,
)
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.spatial_cross_check import exchange
from test_spatial_content import activate, content
from test_wire_prefix_repair import forward, pair


def variant(content, mode):
    base, geom, _, _ = content
    torch.manual_seed(42)
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_variant=mode))
    model.set_scene_geometry(geom)
    return model.eval()


@pytest.mark.parametrize('mode', ('noise', 'split'))
def test_identical_start_and_trainable_branches(content, mode):
    base, _, f, q = content
    initial = torch.get_rng_state()
    model = variant(content, mode)
    assert torch.equal(initial, torch.get_rng_state())
    assert 'spatial_variant' not in base.layer_config.to_dict()
    assert LayerConfig(**model.layer_config.to_dict()) == model.layer_config
    assert base.identity() != model.identity()
    for clean in (True, False):
        a, b = forward(base, f, q, clean), forward(model, f, q, clean)
        assert torch.equal(a[1], b[1])
        for key in ('transmitted', 'scales', 'received'):
            assert torch.equal(a[2][key], b[2][key])
    for tier in (1, 2, 3):
        opt = configure_stage(model, tier, 1e-4)
        before = frozen_digest(model)
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            forward(model, f, q.clamp_max(tier))[1].square().sum().backward()
            opt.step()
        assert before == frozen_digest(model)
        for side in (model.encoders, model.decoders):
            for m in side[tier-1].exchange:
                if mode == 'noise':
                    if side is model.decoders:
                        assert m.noise.weight.grad.norm() > 0
                    else:
                        assert m.noise is None
                else:
                    assert all(g.norm() > 0 for g in m.fuse[-1].weight.grad.chunk(2, -1))
                    assert m.fuse[0].peer.weight.grad.norm() > 0


@torch.no_grad()
def test_noise_matches_received_prefix_and_never_changes_sender(content):
    _, _, f, q = content
    model = variant(content, 'noise')
    activate(model)
    clean, noisy = forward(model, f, q, True), forward(model, f, q)
    readings = []
    for decoder in model.decoders:
        for m in decoder.exchange:
            m.noise.weight.normal_(std=.5)
        decoder.exchange[0].noise.register_forward_pre_hook(lambda _, x: readings.append(x[0]))
    after = forward(model, f, q, True)
    assert torch.equal(after[1], clean[1])
    assert all(not x.any() for x in readings)
    readings.clear()
    after = forward(model, f, q)
    assert torch.equal(after[2]['transmitted'], noisy[2]['transmitted'])
    assert torch.equal(after[2]['scales'], noisy[2]['scales'])
    assert not torch.equal(after[1], noisy[1])
    assert len(readings) == 5 and not any(x.any() for x in readings[:2])
    for tier, x in enumerate(readings[2:], 1):
        assert x.shape == (len(q), tier+1)
        torch.testing.assert_close(x[:, :1], torch.full_like(x[:, :1], .05**.5))
        torch.testing.assert_close(x[:, 1:], torch.log1p(.05**.5 * after[2]['scales'][:, :tier]))


@torch.no_grad()
def test_split_isolated_own_peer_and_inactive(content):
    _, _, f, q = content
    model = variant(content, 'split')
    activate(model)
    graph = neighborhood(model.neighbor, delivered_positions(f[..., :3], q, model.cfg), q > 0)
    empty = replace(graph, valid=torch.zeros_like(graph.valid))
    for side in (model.encoders, model.decoders):
        m = side[0].exchange[0]
        hidden = torch.randn(*q.shape, model.layer_config.hidden)
        condition = torch.randn_like(hidden)
        active = q > 0
        isolated = m(hidden, condition, empty, active, None)
        full = m(hidden, condition, graph, active, None)
        with exchange(side, False, isolate_neighbors=True):
            own = m(hidden, condition, graph, active, None)
        for a, b, c, x in zip(isolated, own, full, (hidden, condition)):
            assert torch.equal(a, b) and not torch.equal(b, c)
            assert torch.equal(c[~active], x[~active]) and not torch.equal(a[active], x[active])
        values = m.local(hidden)
        z = torch.cat((values, torch.zeros_like(values), m.snr(condition)), -1)
        assert not m.fuse[0](z).chunk(2, -1)[1].any()


@pytest.mark.parametrize('mode', ('noise', 'split'))
@torch.no_grad()
def test_prefix_replay_and_packet(content, tmp_path, mode):
    _, geom, f, q = content
    model = variant(content, mode)
    activate(model)
    if mode == 'noise':
        for decoder in model.decoders:
            for m in decoder.exchange:
                m.noise.weight.normal_(std=.5)
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    z, scales = model.encode(data[..., 59:], q, 10., xyz=xyz)
    for k in (1, 2):
        prefix, gains = model.encode(data[..., 59:], q.clamp_max(k), 10., xyz=xyz)
        assert torch.equal(z[..., :model.prefix_widths[k]], prefix)
        assert torch.equal(scales[:, :k], gains)
    rx = model.transmit(z, 10.)
    y, _ = model.receive(rx, scales, q, xyz, 10., noise_variance=.03)
    replay = BlockReplay(model, rx, scales, q, xyz, .03**.5)
    torch.testing.assert_close(replay.decode(2, (1., 1.)), model.semantic.decode(y, q > 0, xyz))
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    for clean in (False, True):
        folder = tmp_path/str(clean)
        size, _ = export_packet(model, scene, [data], [q], 10., 42, folder, noiseless=clean)
        assert size['payload_complex_symbols'] == int(torch.tensor([0, 8, 24, 48])[q].sum())
        expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
        torch.testing.assert_close(receive_packet(model, folder), expected)


@pytest.mark.parametrize('mode', ('noise', 'split'))
def test_paired_protocol(content, monkeypatch, mode):
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(cli + extra))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan, state={'semantic.x':torch.ones(1)})
    monkeypatch.setattr(paired, 'load', lambda x:x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *args, **kwargs:x)
    extra = ['--spatial-variant', mode]
    with pytest.raises(ValueError):
        make(extra)
    extra.append('--spatial-content')
    new = make(extra)
    assert new['plan']['total_updates'] == 57366
    for base in (make([]), make(['--spatial-content'])):
        assert paired.channel_pair(base, new, {}, 'cpu')['spatial'] is new
    for flag in (['--noise-render-feedback'], ['--message-mode', 'tier_heads32']):
        with pytest.raises(ValueError):
            make(extra + flag)
    with pytest.raises(ValueError):
        paired.channel_pair(new, new, {}, 'cpu')
    if mode == 'split':
        trial = make([*extra, '--surface-consistency'])
        assert trial['plan']['schedule'] == new['plan']['schedule']
        assert trial['plan']['surface_consistency']['gradient_ratio'] == .1
        assert paired.channel_pair(new, trial, {}, 'cpu')['spatial'] is trial
        for other in (base, trial):
            with pytest.raises(ValueError):
                paired.channel_pair(other, trial, {}, 'cpu')
        with pytest.raises(ValueError):
            make([*extra, '--surface-consistency', '--directional-protection', '--through-tier', '1'])
        trial['plan']['surface_consistency']['gradient_ratio'] = .2
        with pytest.raises(ValueError):
            paired.channel_pair(new, trial, {}, 'cpu')
    else:
        with pytest.raises(ValueError):
            make([*extra, '--surface-consistency'])
