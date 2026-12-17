from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.progressive_attribute_channel import (
    LayerConfig, LayeredAttributeCodec, THREE_RATES, configure_stage, frozen_digest,
)
from gaussian_jscc.progressive_attribute_evaluation import decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from test_wire_prefix_repair import pair, forward


@pytest.fixture
def separated(pair):
    old, _, geom, f, q = pair
    torch.manual_seed(42)
    cfg = replace(old.layer_config, separate_repairs=True)
    model = LayeredAttributeCodec(old.semantic, cfg)
    missing, unexpected = model.load_state_dict(old.state_dict(), strict=False)
    assert not unexpected and set(missing) == {'decoders.1.repair_projection', 'decoders.2.repair_projection'}
    model.set_scene_geometry(geom)
    return old, model.eval(), geom, f, q


def test_original_initialization_and_transmission(separated):
    old, model, _, f, q = separated
    assert 'separate_repairs' not in old.layer_config.to_dict()
    assert LayerConfig(**model.layer_config.to_dict()) == model.layer_config
    assert model.identity() != old.identity()
    for layout in (q.clamp_max(1), q.clamp_max(2), q):
        for clean in (False, True):
            a, b = forward(old, f, layout, clean), forward(model, f, layout, clean)
            for key in ('scales', 'transmitted', 'received', 'restored'):
                assert torch.equal(a[2][key], b[2][key])
            for i in (0, 1):
                if clean or layout.max() == 1:
                    assert torch.equal(a[i], b[i])
                else:
                    torch.testing.assert_close(a[i], b[i], atol=2e-6, rtol=1e-5)


def test_decoder_can_ignore_corrections_and_disable_individual_tiers(separated):
    old, model, _, f, q = separated
    for disabled in ((2,), (3,), (2, 3)):
        old.wire_repair.disabled_tiers = model.wire_repair.disabled_tiers = disabled
        torch.testing.assert_close(forward(model, f, q)[1], forward(old, f, q)[1])
    model.wire_repair.disabled_tiers = ()
    before = forward(model, f, q)
    with torch.no_grad():
        for decoder in model.decoders[1:]:
            decoder.repair_projection.zero_()
    actual = forward(model, f, q)
    assert not torch.equal(actual[1], before[1])
    assert torch.equal(actual[1], forward(old, f, q)[1])
    for key in ('scales', 'transmitted', 'received', 'restored'):
        assert torch.equal(before[2][key], actual[2][key])


@pytest.mark.parametrize('tier', (2, 3))
def test_main_gradient_calibration_and_frozen_lower_layers(separated, tier):
    _, model, _, f, q = separated
    opt = configure_stage(model, tier, 1e-4)
    model.train()
    before = frozen_digest(model)
    pred, latent, details = forward(model, f, q.clamp_max(tier))
    decoder = model.decoders[tier-1]
    details['wire_losses'][tier].backward(retain_graph=True)
    assert all(p.grad is None for p in (*model.encoders.parameters(), *model.decoders.parameters()))
    opt.zero_grad(set_to_none=True)
    (pred.square().mean()+latent.square().mean()).backward()
    for part in (decoder.input.weight.grad[:, 16:model.prefix_widths[tier]],
                 *decoder.repair_projection.grad.chunk(2, dim=1)):
        assert torch.isfinite(part).all() and part.abs().sum() > 0
    head = model.wire_repair.layers[tier-1]
    for part in (head.own, head.context):
        assert sum(p.grad.square().sum() for p in part.parameters() if p.grad is not None) > 0
    opt.step()
    assert frozen_digest(model) == before


def test_packet_replay_and_cost(separated, tmp_path):
    _, model, geom, f, q = separated
    with torch.no_grad():
        for decoder in model.decoders[1:]:
            decoder.repair_projection.normal_(std=.1)
    scene = SimpleNamespace(geometry=geom, groups=[f], group_ids=[torch.arange(q.numel()).view_as(q)],
                            name='fixture', raw=f.reshape(-1, 59))
    data = masked_batch(model, f, q)
    measured, _ = export_packet(model, scene, [data], [q], 10., 42, tmp_path/'packet')
    assert measured['payload_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
    expected, _ = decode_cached(model, scene, [data], [q], 10., 42)
    torch.testing.assert_close(receive_packet(model, tmp_path/'packet'), expected)


def test_fork_q1_across_hosts(separated, tmp_path):
    old, model, _, _, _ = separated
    path = tmp_path/'layer_01.pt'
    flags = ['--out', 'unused', '--dry-run', '--three-tier-scratch', '--attribute-context',
             '--wire-repair', '--stable-context-render', '--train-scenes', 'truck', 'playroom', 'bonsai',
             '--bootstrap-steps', '12000', '--bootstrap-finite-steps', '2400',
             '--render-steps', '750', '--render-finite-steps', '150', '--hidden', '16']
    parser = entry.parser()
    new = ['--separate-repairs-from', str(path), '--digital-device', 'cpu']
    with pytest.raises(ValueError):
        entry.prepare(parser.parse_args(flags+new+['--repaired-prefix']))
    parent = entry.prepare(parser.parse_args(flags))[-1]
    plan = entry.prepare(parser.parse_args(flags+new))[-1]
    for cfg, codec, root in ((parent, old, 'old'), (plan, model, 'new')):
        cfg['channel'] = codec.layer_config.to_dict()
        cfg['semantic_slot'].update(checkpoint=root+'/sem.pt', sha256='common')
        cfg.update(selected_scenes=[dict(name=s, source=root+'/'+s, ply=root+'/'+s+'.ply')
                                    for s in ('truck', 'playroom', 'bonsai')], scene_records={'truck': 'same'})
    assert plan['initialization']['remaining_steps'] == 38244
    with torch.no_grad():
        old.decoders[1].input.weight.add_(.2)
    progress = dict(phase_index=1, phase_step=1122, step=19122, cycles={}, evaluated=['q1'],
                    frozen='q1', wire_calibration={'1': {'weight': .26}})
    entry.save(path, old, None, progress, parent, {'x': 1.})
    saved = entry.fork_q1(model, path, plan)
    assert saved['progress'] == dict(progress, phase_index=2, phase_step=0, frozen=None, evaluated=[])
    assert all(torch.equal(model.state_dict()[k], v) for k, v in old.state_dict().items())
    for i, end in ((1, 48), (2, 96)):
        expected = old.decoders[i].input.weight[:, 16:end]
        for part in model.decoders[i].repair_projection.chunk(2, dim=1):
            assert torch.equal(part, expected)
    for change in (dict(scene_records={}), dict(semantic_slot=dict(plan['semantic_slot'], sha256='changed')),
                   dict(settings=dict(plan['settings'], seed=17))):
        with pytest.raises(ValueError):
            entry.fork_q1(model, path, dict(plan, **change))
