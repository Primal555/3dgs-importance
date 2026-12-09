from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_semantic_attribute_controls import Reference, cameras, model_data, synthetic_render
from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc.attribute_context_layout import context_visits, masked_batch, sample_layout
from gaussian_jscc.position_delivery import delivered_positions
from gaussian_jscc.progressive_attribute_channel import THREE_RATES, LayerConfig, LayeredAttributeCodec, configure_stage
from gaussian_jscc.progressive_attribute_evaluation import assess, decode_cached
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.semantic_attribute_codec import PRIVATE_ONLY
from gaussian_jscc.data import to_raw
from gaussian_jscc.semantic_attribute_codec import fit_loss_scales


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    torch.manual_seed(307)
    semantic, _, geometry, f, _ = model_data(PRIVATE_ONLY)
    model = LayeredAttributeCodec(semantic, LayerConfig(rates=THREE_RATES, hidden=16, neighbors=8,
                                                       wire_repair=True, attribute_context=True))
    model.set_scene_geometry(geometry)
    # Exercise learned messages rather than the exact identity initialization.
    with torch.no_grad():
        for layer in model.attribute_context:
            for branch in (layer.sender, layer.receiver):
                for head in branch.groups:
                    head.output.weight.normal_(std=.1)
    q = torch.tensor([[1, 3, 2, 0, 1, 1, 1, 2], [3, 0, 0, 0, 0, 0, 0, 0]])
    return model, geometry, f, q


def test_context_prefix_real_deletion_and_same_packet_ablation(setup, tmp_path):
    model, geom, f, q = setup
    model.eval()
    data = masked_batch(model, f, q)
    changed = f.clone()
    changed[q == 0] = 1000.
    torch.testing.assert_close(masked_batch(model, changed, q)[..., 59:][q > 0], data[..., 59:][q > 0])
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    y = data[..., 59:]
    signal, scales = model.encode(y, q, 10., xyz=xyz)
    for k in (1, 2):
        z, gain = model.encode(y, q.clamp_max(k), 10., xyz=xyz)
        torch.testing.assert_close(signal[..., :model.prefix_widths[k]], z)
        torch.testing.assert_close(scales[:, :k], gain, rtol=0, atol=0)
    ids = torch.arange(q.numel()).view_as(q)
    scene = SimpleNamespace(groups=[f], group_ids=[ids], geometry=geom, name='fixture', raw=f.reshape(-1,59))
    for clean in (True, False):
        path = tmp_path/str(clean)
        measured, _ = export_packet(model, scene, [data], [q], 10., 42, path, noiseless=clean)
        assert measured['payload_complex_symbols'] == int(torch.tensor(THREE_RATES)[q].sum())
        full = receive_packet(model, path)
        reference, _ = decode_cached(model, scene, [data], [q], 10., 42, noiseless=clean)
        torch.testing.assert_close(full, reference)
        for focus, modes in [(1, ['high_base']), (3, ['low_off', 'low_base'])]:
            alternatives = [receive_packet(model, path, context_mode=m, context_focus=focus) for m in modes]
            assert all((full-alternative).abs().max() > 1e-8 for alternative in alternatives)
            # Isolated point has no received neighbor to borrow from in either direction.
            for alternative in alternatives:
                torch.testing.assert_close(alternative[-1], full[-1])
            if len(alternatives) > 1:
                assert (alternatives[0]-alternatives[1]).abs().max() > 1e-8


def test_low_recipient_backpropagates_to_high_increment_and_keeps_wire_supervision(setup):
    model, _, f, q = setup
    configure_stage(model, 3, 1e-4)
    y = masked_batch(model, f, q)[..., 59:]
    _, yh, details = model.forward_cached(f, y, q, 10.)
    assert details['wire_loss'] > 0
    wire_grad = torch.autograd.grad(details['wire_loss'], tuple(model.wire_repair.layers[2].parameters()),
                                    retain_graph=True)
    assert any(g.abs().sum() > 0 for g in wire_grad)
    (yh[q == 1] - y[q == 1]).square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum() for p in model.encoders[2].parameters())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    _, _, clean = model.forward_cached(f, y, q, 10., noiseless=True)
    assert 'wire_loss' not in clean
    torch.testing.assert_close(clean['received'], clean['restored'], atol=0, rtol=0)


def test_zero_context_preserves_original_learned_wire_receiver(setup):
    model, geom, f, q = setup
    original = LayeredAttributeCodec(model.semantic, LayerConfig(rates=THREE_RATES, hidden=16,
                                                                neighbors=8, wire_repair=True))
    with torch.no_grad():
        for head in model.wire_repair.layers:
            head.own[-1].weight.normal_(std=.05)
            head.context.readout[-1].weight.normal_(std=.05)
        for layer in model.attribute_context:
            for branch in (layer.sender, layer.receiver):
                for head in branch.groups:
                    head.output.weight.zero_()
    original.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith('attribute_context.')})
    original.set_scene_geometry(geom)
    model.eval()
    original.eval()
    y = masked_batch(model, f, q)[..., 59:]
    for clean in (False, True):
        results = [net.forward_cached(f, y, q, 10., noiseless=clean, generator=torch.Generator().manual_seed(72))
                   for net in (original, model)]
        for i in (0, 1):
            torch.testing.assert_close(results[0][i], results[1][i], atol=0, rtol=0)
        for name in ('transmitted','received','restored'):
            torch.testing.assert_close(results[0][2][name], results[1][2][name], atol=0, rtol=0)
        if not clean:
            assert not torch.equal(results[1][2]['received'], results[1][2]['restored'])


def test_mixed_budget_layout_and_required_wire_branch(setup):
    _, geom, f, q = setup
    visits = context_visits(250, 50)
    assert [visits.count(state) for state in ((False, False), (True, False), (False, True), (True, True))] == [250,50,62,12]
    args = entry.parser().parse_args(['--out','unused','--dry-run','--three-tier-scratch','--attribute-context',
        '--train-scenes','truck','playroom','bonsai','--bootstrap-steps','12000','--bootstrap-finite-steps','2400',
        '--render-steps','750','--render-finite-steps','150'])
    with pytest.raises(ValueError, match='wire-repair'):
        entry.prepare(args)
    args.wire_repair = True
    _, _, plan = entry.prepare(args)
    assert plan['total_updates'] == 57366
    active = q > 0
    for tier in (1,2,3):
        levels = sample_layout(f, active, tier, geom.span, torch.Generator().manual_seed(42))
        assert (levels[~active] == 0).all() and (levels.max(1).values == tier).all()


def test_mixed_training_render_and_packet_reports(setup, tmp_path):
    model, geom, f, q = setup
    ids = torch.arange(q.numel()).reshape_as(q)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f], group_ids=[ids], raw=raw,
        degree=3, white_background=False, cameras=views, val_cameras=views, reference=Reference(raw),
        record={'blocks_per_batch': 2})
    args = entry.parser().parse_args(['--out','unused','--views-per-step','2','--trials','1',
                                     '--record-symbol-diagnostics','--local-response-weight','.1'])
    cache = entry.cache_scene(model, scene, local_response=True)
    configure_stage(model, 3, 1e-4)
    for phase, clean in [('bootstrap', False), ('render', True)]:
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            loss, row = entry.train_update(model, scene, cache, dict(phase=phase, stage=3), 1,
                views, fit_loss_scales([raw]), args, 0, global_step=5, noiseless=clean, mixed=True)
        assert loss.isfinite() and sum(row['tier_counts']) == len(raw)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        rows = assess(model, scene, cache['batches'], args, tmp_path, scope='validation', layers=['mixed'], mixed_cap=3)
    for row in rows:
        assert row['tier_counts'][0] > 0 and row['packet_max_error'] < 2e-5
        reports = row['attribute_context_readouts']
        assert 'low_base' in reports['q3_from_lower'] and 'high_base' in reports['q1_from_higher']
        assert reports['q3_from_lower']['recipients'] <= row['tier_counts'][3]
