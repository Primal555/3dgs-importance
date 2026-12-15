import json
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from test_semantic_attribute_controls import Reference, cameras, model_data, synthetic_render
from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import context_alternation, progressive_attribute_joint as joint
from gaussian_jscc.attribute_context_layout import context_visits, masked_batch, sample_layout
from gaussian_jscc.attribute_context_diagnostics import boundary_samples
from gaussian_jscc.attribute_boundary_replay import replay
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


def test_q2_planned_neighbor_tier_changes_only_the_mixed_enhancement(setup):
    old, geometry, f, q = setup
    model = LayeredAttributeCodec(old.semantic, LayerConfig(**old.layer_config.to_dict(), q2_sender_final_tiers=True))
    model.load_state_dict({**model.state_dict(), **old.state_dict()})
    model.set_scene_geometry(geometry)
    q = q.clamp_max(2)
    xyz = delivered_positions(f[..., :3], q, model.cfg)
    y = masked_batch(model, f, q)[..., 59:]
    original, scales = old.encode(y, q, 10., xyz=xyz)
    initialized, init_scales = model.encode(y, q, 10., xyz=xyz)
    torch.testing.assert_close(initialized, original, atol=0, rtol=0)
    torch.testing.assert_close(init_scales, scales, atol=0, rtol=0)
    configure_stage(model, 2, 1e-4)
    initialized, _ = model.encode(y, q, 10., xyz=xyz)
    initialized[..., 16:].sum().backward()
    heads = model.attribute_context[1].sender.groups
    assert any(h.tier_embedding.grad is not None and h.tier_embedding.grad.abs().sum() > 0 for h in heads)
    with torch.no_grad():
        for h in heads:
            h.tier_embedding[1].fill_(1.)
    changed, gains = model.encode(y, q, 10., xyz=xyz)
    torch.testing.assert_close(changed[..., :16], original[..., :16], atol=0, rtol=0)
    torch.testing.assert_close(gains[:, 0], scales[:, 0], atol=0, rtol=0)
    assert not torch.equal(changed[..., 16:][q == 2], original[..., 16:][q == 2])
    uniform = (q > 0).long()*2
    for a, b in zip(model.encode(y, uniform, 10., xyz=xyz), old.encode(y, uniform, 10., xyz=xyz)):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_boundary_labels_use_delivered_global_neighbors_and_ignore_dropped_points(setup):
    model, _, _, _ = setup
    audit_model = SimpleNamespace(cfg=model.cfg, layer_config=SimpleNamespace(neighbors=2))
    groups = [torch.zeros(1, 3, 59) for _ in range(2)]
    groups[0][0, :, 0] = torch.tensor([.1, .12, .80])
    groups[1][0, :, 0] = torch.tensor([.801, .97, .1001])
    scene = SimpleNamespace(groups=groups, geometry=SimpleNamespace(span=torch.ones(3)))
    q = [torch.tensor([[1, 1, 1]]), torch.tensor([[2, 2, 0]])]
    target = torch.zeros(5, 59)
    target[3, 11:14] = 1.
    samples = boundary_samples(audit_model, scene, q, target)
    _, lower = samples[1]
    assert lower['block_boundary'].tolist() == [2]
    assert lower['dc_discontinuity'].tolist() == [2]
    assert samples[2][1]['block_boundary'].tolist() == [3]


def test_context_alternation_budgets_and_endpoints(tmp_path):
    plan = dict(finite_noiseless_every=5, alternating_schedule=joint.alternating_schedule(1000, 200, 3),
                objective='render', attribute_supervision={}, clean_photo_supervision={})
    saved = dict(progress=dict(wire_calibration={str(k): dict(weight=.1*k) for k in (1, 2, 3)}))
    parent = dict(render_stability={}, wire_repair={}, attribute_context={})
    legacy = deepcopy(plan)
    context_alternation.configure_plan(legacy, parent, saved, 1000, 200, 3, mixed_finish=True)
    context_alternation.configure_plan(plan, parent, saved, 1000, 200, 3)
    assert (legacy['primary_test_step'], legacy['total_updates']) == (6966, 7866)
    assert (plan['primary_test_step'], plan['total_updates']) == (6966, 6966)
    assert plan['alternating_schedule'] == legacy['alternating_schedule'][:-1]
    assert 3*sum(layout == 'mixed' for p in plan['alternating_schedule']
                 for layout, _, _ in context_alternation.phase_visits(p['lane'], 1000, 200, 5)) == 1566
    for previous, finish in [(legacy, True), (plan, False)]:
        (tmp_path/'plan.json').write_text(json.dumps(previous), encoding='utf8')
        assert context_alternation.use_mixed_finish(False, True, tmp_path) == finish
        assert not context_alternation.use_mixed_finish(False, False, tmp_path)
    visits = context_alternation.phase_visits('q2', 1000, 200, 5)
    assert Counter(visits) == {(2, False, 2):125, (2, True, 2):25,
                               ('mixed', False, 2):31, ('mixed', True, 2):6}
    visits = context_alternation.phase_visits('joint', 1000, 200, 5)
    for layout in (1, 2, 3, 'mixed'):
        assert Counter(clean for slot, clean, _ in visits if slot == layout) == {False:125, True:25}


def test_context_alternation_masked_teacher_photo_and_frozen_prefix(setup):
    model, geom, features, q = setup
    raw = to_raw(features.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(geometry=geom, groups=[features], group_ids=[torch.arange(q.numel()).view_as(q)],
        cameras=views, reference=Reference(raw), raw=raw, degree=3, white_background=False)
    teacher = deepcopy(model.semantic).eval().requires_grad_(False)
    settings = SimpleNamespace(seed=42, snr=10.)
    supervision = dict(attribute_weight=.02, semantic_anchor_weight=.02, scales=fit_loss_scales([raw]))
    weights = {'1':.26, '2':.0009, '3':.001}
    context_alternation.select_parameters(model, 'joint', 'mixed')
    full = joint.cache_frozen_inputs(model, scene, teacher)
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        def step(layout, clean=False):
            return joint.update(model, scene, layout, 1, views, settings, supervision=supervision,
                path='finite_noiseless' if clean else 'awgn', teacher=teacher, frozen_inputs=full,
                render_weights=dict(latent_weight=1., ssim_weight=1/3), response_weight=.1,
                response_seed=17, clean_photo=next(model.semantic.semantic_decoder.parameters()).requires_grad,
                mixed_cap=3 if layout == 'mixed' else None,
                wire_weights=weights)[1]
        for clean in (False, True):
            with patch.object(joint, 'scene_layout', return_value=[q]):
                row = step('mixed', clean)
            assert row['retained_gaussians'] == int((q > 0).sum())
            assert row['clean_photo_mse'] == pytest.approx(step(1, clean)['clean_photo_mse'], abs=1e-9)
            if clean:
                assert 'wire_weighted_loss' not in row and 'semantic_anchor_loss' in row
            else:
                assert row['wire_weighted_loss'] == pytest.approx(
                    sum(weights[str(k)]*row[f'wire_q{k}_mse_loss'] for k in (1, 2, 3))/3)
        context_alternation.select_parameters(model, 'q2', 'mixed')
        model.zero_grad(set_to_none=True)
        first = joint.state_digest(model.attribute_context[0].state_dict())
        prior = joint.state_digest(model.semantic.state_dict())
        opt = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
        step(2)
        opt.step()
        assert joint.state_digest(model.attribute_context[0].state_dict()) == first
        assert joint.state_digest(model.semantic.state_dict()) == prior
        context_alternation.select_parameters(model, 'mixed', 'mixed')
        assert all(('attribute_context.' in k and '.receiver.' in k) == p.requires_grad
                   for k, p in model.named_parameters())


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
        audit = row['boundary_context']
        for tier, info in audit['tiers'].items():
            cohorts = info['cohorts']
            assert cohorts['all']['points'] == row['tier_counts'][int(tier)]
            assert cohorts['block_interior']['points'] + cohorts['block_boundary']['points'] == cohorts['all']['points']
            assert 'high_order_rgb' in cohorts['all']['mse_reduction']
        assert audit['rendered']['block_boundary']['patched_points'] > 0
    # Enrich an archived trial without changing its original quality or channel accounting.
    result = tmp_path/'mixed'/'awgn'/'0'/'result.json'
    archived = json.loads(result.read_text())
    expected = archived.pop('boundary_context')
    result.write_text(json.dumps(archived))
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        assess(model, scene, cache['batches'], args, tmp_path, scope='validation', layers=['mixed'], mixed_cap=3)
    replayed = json.loads(result.read_text())
    assert replayed.pop('boundary_context') == expected
    assert replayed == archived
    checkpoint = tmp_path/'layer_03.pt'
    plan = dict(channel=model.layer_config.to_dict(), settings=vars(args),
                semantic_slot=dict(arm=model.semantic.arm, config=model.cfg.to_dict()),
                schedule=[dict(stage=tier, steps=10) for tier in (1, 2, 3)],
                selected_scenes=[dict(name='fixture', role='train')])
    torch.save(dict(plan=plan, progress=dict(step=30), state=model.state_dict()), checkpoint)
    with patch('gaussian_jscc.attribute_boundary_replay.endpoint_scene', return_value=scene), \
            patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        replay(checkpoint, tmp_path/'replay', 'validation', 'cpu')
    replay_folder, = (tmp_path/'replay').iterdir()
    mixed = json.loads((replay_folder/'validation/fixture/mixed/awgn/0/result.json').read_text())
    assert mixed['boundary_context'] == expected
    uniform = json.loads((replay_folder/'validation/fixture/1/finite_noiseless/0/result.json').read_text())
    assert set(uniform['boundary_context']['tiers']) == {'1'}
