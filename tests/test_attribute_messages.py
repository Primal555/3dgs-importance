from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.attribute_neighborhood import AttributeMessages, Neighborhood
from gaussian_jscc.context_wire_calibration import BlockReplay
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import (
    LayerConfig, LayeredAttributeCodec, THREE_RATES, configure_stage, frozen_digest,
)
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from test_wire_prefix_repair import pair, forward


@pytest.fixture(params=['scalar32', 'vector12'])
def messages(pair, request):
    old, _, geom, f, q = pair
    torch.manual_seed(42)
    cfg = replace(old.layer_config, message_mode=request.param)
    model = LayeredAttributeCodec(old.semantic, cfg)
    model.set_scene_geometry(geom)
    return model.eval(), geom, f, q


def test_start_and_unchanged_channel(messages):
    model, geom, f, q = messages
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    cfg = model.layer_config
    base = LayeredAttributeCodec(model.semantic, replace(cfg, message_mode='scalar12'))
    assert torch.equal(torch.get_rng_state(), rng)
    base.eval().set_scene_geometry(geom)
    assert 'message_mode' not in base.layer_config.to_dict()
    assert LayerConfig(**cfg.to_dict()) == cfg
    assert base.identity() != model.identity()
    for k, v in base.state_dict().items():
        if cfg.message_mode == 'vector12' or not k.startswith('attribute_context.'):
            assert torch.equal(v, model.state_dict()[k])
    for clean in (False, True):
        before, after = forward(base, f, q, clean), forward(model, f, q, clean)
        assert torch.equal(before[1], after[1])
        for key in ('transmitted', 'received', 'scales'):
            assert torch.equal(before[2][key], after[2][key])


@pytest.mark.parametrize('tier', (1, 2, 3))
def test_messages_learn_on_both_sides(messages, tier):
    model, _, f, q = messages
    opt = configure_stage(model, tier, 1.e-4)
    frozen = frozen_digest(model)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        forward(model, f, q.clamp_max(tier))[1].square().sum().backward()
        layer = model.attribute_context[tier-1]
        for branch in (layer.sender, layer.receiver):
            for head in branch.groups:
                assert head.output.weight.grad.abs().sum() > 0
                if model.layer_config.message_mode == 'vector12':
                    assert head.output.in_features == 12
                    if step:
                        assert head.channel_score.weight.grad.abs().sum() > 0
                else:
                    assert head.channel_score is None and head.output.in_features == 32
                    if step:
                        assert head.value.weight.grad.abs().sum() > 0
        opt.step()
    assert frozen == frozen_digest(model)


@torch.no_grad()
def test_vector_neighbors_compete_per_channel_and_ignore_unavailable_donors():
    head = AttributeMessages(2, 2, vector=True)
    for p in head.parameters():
        p.zero_()
    head.value.weight[:, :2].copy_(torch.eye(2))
    head.output.weight.copy_(torch.eye(2))
    head.position.weight[0, 0] = 1.
    tiers = torch.ones(1, 4, dtype=torch.long)
    ids = torch.tensor([[[1, 2, 3]]]).expand(1, 4, 3)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    valid[0, 0, :2] = True
    pos = torch.zeros(1, 4, 3, 5)
    pos[0, 0, :2, 0] = torch.tensor([1., -1.])
    graph = Neighborhood(ids, valid, pos)
    states = [torch.tensor([[[0., 0.], [0., 1.], [0., -1.], [99., 99.]]])]
    def decode():
        return head(states, tiers, torch.ones_like(ids), graph, valid, 0.)
    assert not decode().any()
    head.channel_score.weight[0, 2] = 10.
    result = decode()
    # Centering gives opposite logits (+5, -5) and (-5, +5), followed by a 0.5 gate.
    torch.testing.assert_close(result[0, 0], .5 * torch.tensor([5., -5.]).tanh())
    assert not result[0, 1:].any()


@torch.no_grad()
def test_mixed_packet_and_prefix(messages, tmp_path):
    model, geom, f, q = messages
    for layer in model.attribute_context:
        for branch in (layer.sender, layer.receiver):
            for head in branch.groups:
                head.output.weight.normal_(std=.1)
                if head.channel_score is not None:
                    head.channel_score.weight.normal_(std=.2)
    changed = f.clone()
    changed[q == 0] = 1000.
    torch.testing.assert_close(forward(model, f, q)[1], forward(model, changed, q)[1])
    data = masked_batch(model, f, q)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    z, gains = model.encode(data[..., 59:], q, 10., xyz=xyz)
    for k in (1, 2):
        prefix, scales = model.encode(data[..., 59:], q.clamp_max(k), 10., xyz=xyz)
        assert torch.equal(prefix, z[..., :model.prefix_widths[k]])
        assert torch.equal(scales, gains[:, :k])
    rx = model.transmit(z, 10.)
    replay = BlockReplay(model, rx, gains, q, xyz, .05**.5)
    y, _ = model.receive(rx, gains, q, xyz, 10.)
    torch.testing.assert_close(replay.decode(2, (1., 1.)), model.semantic.decode(y, q > 0, xyz))
    scene = SimpleNamespace(groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)], geometry=geom,
                            name='fixture', raw=f.reshape(-1, 59))
    for clean in (False, True):
        folder = tmp_path/str(clean)
        size, _ = export_packet(model, scene, [data], [q], 10., 42, folder, noiseless=clean)
        assert size['payload_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
        expected, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
        torch.testing.assert_close(receive_packet(model, folder), expected)


@pytest.mark.parametrize('mode', ('scalar32', 'vector12'))
def test_single_factor_and_pairing(mode, monkeypatch):
    cli = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
           '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
           '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(cli + extra))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan, state={'semantic.x': torch.ones(1), 'encoders.0.x': torch.ones(1)})
    extra = ['--message-mode', mode, '--memory-fraction', '.47']
    base, new = make([]), make(extra)
    assert new['plan']['total_updates'] == 57366
    assert base['plan']['settings'] == new['plan']['settings']
    assert new['plan']['channel'] == dict(base['plan']['channel'], message_mode=mode)
    for flags in (['--spatial-content'], ['--spatial-prefix-from', 'unused.pt'], ['--repaired-prefix']):
        with pytest.raises(ValueError):
            make(extra+flags)
    monkeypatch.setattr(paired, 'load', lambda x: x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *args, **kwargs: x)
    new['state']['encoders.0.x'].zero_()
    assert paired.channel_pair(base, new, {}, 'cpu')['spatial'] is new
    new['state']['semantic.x'].zero_()
    with pytest.raises(ValueError):
        paired.channel_pair(base, new, {}, 'cpu')
