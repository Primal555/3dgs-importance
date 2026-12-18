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
from test_wire_prefix_repair import pair, forward


@pytest.fixture
def content(pair):
    base, _, geom, f, q = pair
    torch.manual_seed(42)
    model = LayeredAttributeCodec(base.semantic, replace(base.layer_config, spatial_content=True))
    model.set_scene_geometry(geom)
    return model.eval(), geom, f, q


@torch.no_grad()
def activate(model):
    for side in (model.encoders, model.decoders):
        for mapping in side:
            for module in mapping.exchange:
                module.fuse[-1].weight.normal_(std=.1)


def test_same_start_and_rng(content):
    model, geom, f, q = content
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    base = LayeredAttributeCodec(model.semantic, replace(model.layer_config, spatial_content=False))
    assert torch.equal(rng, torch.get_rng_state())
    base.eval().set_scene_geometry(geom)
    assert 'spatial_content' not in base.layer_config.to_dict()
    assert LayerConfig(**model.layer_config.to_dict()) == model.layer_config
    assert model.identity() != base.identity()
    for key, value in base.state_dict().items():
        assert torch.equal(value, model.state_dict()[key])
    for clean in (False, True):
        a, b = forward(base, f, q, clean), forward(model, f, q, clean)
        for x, y in zip(a[:2], b[:2]):
            assert torch.equal(x, y)
        for key in ('transmitted', 'received', 'scales'):
            assert torch.equal(a[2][key], b[2][key])


@pytest.mark.parametrize('tier', (1, 2, 3))
def test_both_ends_train_only_this_tier(content, tier):
    model, _, f, q = content
    opt = configure_stage(model, tier, 1e-4)
    before = frozen_digest(model)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        _, y, _ = forward(model, f, q.clamp_max(tier))
        y.square().sum().backward()
        for side in (model.encoders, model.decoders):
            for m in side[tier-1].exchange:
                for g in m.fuse[-1].weight.grad.chunk(2):
                    assert torch.isfinite(g).all() and g.abs().sum() > 0
                if step:
                    assert m.value.weight.grad.abs().sum() > 0
                    if tier > 1:
                        assert m.previous[1].weight.grad.abs().sum() > 0
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        opt.step()
    assert before == frozen_digest(model)


def test_mixed_uses_only_available_peer_features(content):
    model, _, f, q = content
    activate(model)
    active = q >= 2
    graph = neighborhood(model.neighbor, delivered_positions(f[..., :3], q, model.cfg), q > 0)
    for mapping in (model.encoders[1], model.decoders[1]):
        x = torch.randn(*q.shape, mapping.input.in_features, requires_grad=True)
        previous = torch.randn(*q.shape, 128, requires_grad=True)
        y = mapping(x, 10., graph=graph, active=active, previous=previous)
        own, prev = torch.autograd.grad(y[0, 1].sum(), (x, previous))
        assert not own[q < 2].any() and not prev[q == 0].any()
        assert own[0, 2].abs().sum() > 0 and prev[0, 0].abs().sum() > 0
        assert not own[1].any() and not prev[1].any()
        isolated = mapping(x, 10., graph=replace(graph, valid=torch.zeros_like(graph.valid)),
                           active=active, previous=previous)
        condition = mapping.snr(x.new_full((*q.shape, 1), .5))
        h = mapping.input(x) + condition
        for block in mapping.blocks:
            h = block(h, condition)
        assert torch.equal(isolated, mapping.readout(h))


@pytest.mark.parametrize('clean', [False, True])
@torch.no_grad()
def test_prefix_cost_replay_and_deleted_neighbors(content, tmp_path, clean):
    model, geom, f, q = content
    activate(model)
    changed = f.clone()
    changed[q == 0] = 1.e4
    torch.testing.assert_close(forward(model, f, q, clean)[1], forward(model, changed, q, clean)[1])
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    z, gains = model.encode(data[..., 59:], q, 10., xyz=xyz)
    for k in (1, 2):
        clipped, scales = model.encode(data[..., 59:], q.clamp_max(k), 10., xyz=xyz)
        assert torch.equal(z[..., :model.prefix_widths[k]], clipped)
        assert torch.equal(gains[:, :k], scales)
    if not clean:
        rx = model.transmit(z, 10.)
        replay = BlockReplay(model, rx, gains, q, xyz, .05**.5)
        for factors in [(1., 1.), (0., 0.)]:
            model.wire_repair.disabled_tiers = () if factors[0] else (2,)
            y, _ = model.receive(rx, gains, q, xyz, 10.)
            torch.testing.assert_close(replay.decode(2, factors), model.semantic.decode(y, q > 0, xyz))
        model.wire_repair.disabled_tiers = ()
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    folder = tmp_path/'packet'
    size, _ = export_packet(model, scene, [data], [q], 10., 42, folder, noiseless=clean)
    assert size['payload_complex_symbols'] == int(torch.tensor([0, 8, 24, 48])[q].sum())
    expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
    torch.testing.assert_close(receive_packet(model, folder), expected)


def test_plan_and_paired_validation(monkeypatch):
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(cli + extra))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan, state={'semantic.x':torch.ones(1), 'encoders.0.x':torch.ones(1)})
    base, new = make([]), make(['--spatial-content'])
    assert new['plan']['total_updates'] == 57366
    assert base['plan']['settings'] == new['plan']['settings']
    assert new['plan']['channel'] == dict(base['plan']['channel'], spatial_content=True)
    with pytest.raises(ValueError):
        make(['--spatial-content', '--spatial-prefix-from', 'unused.pt'])
    monkeypatch.setattr(paired, 'load', lambda x:x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *args, **kwargs:x)
    new['state']['encoders.0.x'].zero_()
    assert paired.channel_pair(base, new, {}, 'cpu')['spatial'] is new
    new['state']['semantic.x'].zero_()
    with pytest.raises(ValueError):
        paired.channel_pair(base, new, {}, 'cpu')
    new['state']['semantic.x'].fill_(1.)
    new['plan']['channel'] = dict(base['plan']['channel'], spatial_prefix=True)
    with pytest.raises(ValueError):
        paired.channel_pair(base, new, {}, 'cpu')
