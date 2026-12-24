from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as entry, subspace_training as training
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import masked_batch
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import LayeredAttributeCodec, configure_stage
from gaussian_jscc.progressive_attribute_packet import export_packet, receive_packet
from gaussian_jscc.sensitive_subspace import transform
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_wire_prefix_repair import pair, forward
from test_spatial_content import content, activate


@pytest.fixture
def trial(content):
    base, geom, f, q = content
    cfg = replace(base.layer_config, spatial_variant='split', directional_protection=True,
                  sensitive_subspace=True)
    m = LayeredAttributeCodec(base.semantic, cfg)
    m.eval().set_scene_geometry(geom)
    activate(m)
    return m, geom, f, q


def test_energy_shared_conditions_and_prefix(trial, tmp_path):
    model, geom, f, q = trial
    _, _, w = forward(model, f, q, True)
    z, sent = w['canonical'], w['transmitted']
    torch.testing.assert_close(w['canonical_received'], z, atol=3e-6, rtol=2e-6)
    torch.testing.assert_close(sent.square().sum(-1), z.square().sum(-1))
    assert not sent[q == 0].any()
    _, _, low = forward(model, f, q.clamp_max(1), True)
    torch.testing.assert_close(sent[..., :16], low['transmitted'])
    basis = model.protection[0].basis(z[..., :16], w['direction_graph'], q > 0, 10.)
    gram = basis @ basis.transpose(-1, -2)
    torch.testing.assert_close(gram, torch.eye(4).expand_as(gram), atol=2e-6, rtol=2e-6)
    assert (basis[0, 0]-basis[0, 1]).abs().max() > 0
    src = torch.zeros(16)
    src[0], src[5] = 1., 2.
    assert float(transform(src, torch.eye(16)[:4])[0].square()) == pytest.approx(1.25)
    scene = SimpleNamespace(geometry=geom, groups=[f], degree=3, name='test',
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=f.flatten(0, 1))
    data = [masked_batch(model, f, q)]
    raw, _ = entry.decode_cached(model, scene, data, [q], 10., 50)
    export_packet(model, scene, data, [q], 10., 50, tmp_path/'packet')
    with patch.object(model, 'encode', side_effect=AssertionError):
        torch.testing.assert_close(receive_packet(model, tmp_path/'packet'), raw)


def test_dynamic_recalibration():
    p = torch.nn.Parameter(torch.ones(2))
    for scale in (10., .01, 1000.):
        p.grad = torch.tensor([3., 4.])
        row = training.inject([p], [torch.tensor([scale, 0.])], .2)
        assert row['ratio'] == pytest.approx(.2)
        assert row['weight'] == pytest.approx(1/scale)
        torch.testing.assert_close(p.grad, torch.tensor([4., 4.]))
    row = training.inject([p], [torch.zeros(2)], .2)
    assert row['skipped'] and row['ratio'] == 0.


def test_paired_replay_is_diagnostic_only(trial, monkeypatch, tmp_path):
    from gaussian_jscc import subspace_validation as audit
    from gaussian_jscc.progressive_attribute_evaluation import render_metrics
    m, geom, f, q = trial
    original = m.identity()
    scene = SimpleNamespace(geometry=geom, name='fixture', groups=[f], degree=3, white_background=False,
                            group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=f.flatten(0, 1),
                            cameras=cameras('fixture', split='train'), val_cameras=cameras('fixture'),
                            reference=Reference(to_raw(f.flatten(0, 1), geom, m)))
    args = SimpleNamespace(seed=42, trials=1, snr=10.)
    layout = [torch.ones_like(q)]
    data = [masked_batch(m, f, layout[0])]
    monkeypatch.setattr(audit, 'GROUPS', 1)
    monkeypatch.setattr(audit, 'pixel_probes', lambda p, cams, scene, n, rng: torch.randn(n, *p.shape, generator=rng))
    with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
        raw, _ = entry.decode_cached(m, scene, data, layout, 10., 1042)
        measured = render_metrics(raw, m, scene, scene.val_cameras, None)
        result = audit.audit(m, scene, data, args, tmp_path, [dict(measured, seed=1042, layer=1, path='awgn')])
    assert result['replay_verified'] and len(result['trials'][0]['scores']) == 4
    assert m.identity() == original and m.protection is not None


def test_schedule_and_pair(monkeypatch):
    opts = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
            '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
            '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 '
            '--spatial-content --spatial-variant split --local-response-weight .1').split()
    def make(extra):
        plan = entry.prepare(entry.parser().parse_args(opts+extra.split()))[-1]
        plan.update(selected_scenes=[], scene_records={})
        return dict(plan=plan)
    flags = '--sensitive-subspace --directional-protection --through-tier 1 --q1-render-groups 6 --spatial-eval-groups 32'
    base, new = make(''), make(flags)
    monkeypatch.setattr(paired, 'load', lambda saved: saved)
    monkeypatch.setattr(paired, 'restore_context', lambda *args, through: through)
    assert paired.channel_pair(base, new, {}, 'cpu') == dict(baseline=1, spatial=1)
    plan = new['plan']
    assert plan['total_updates'] == 19122
    settings = plan['directional_protection']
    assert [settings['updates'][k]['total'] for k in ('bootstrap', 'render')] == [7500, 468]
    head_flags = flags+' --direction-head-only'
    head = make(head_flags)
    paused = make(head_flags+' --pause-after-q1-bootstrap')
    assert entry.resume_plan(paused['plan'], head['plan']) == head['plan']
    with pytest.raises(ValueError, match='resume'):
        entry.resume_plan(plan, head['plan'])
    with pytest.raises(ValueError, match='sensitive-subspace'):
        make('--direction-head-only')
    policy = head['plan']['directional_protection']
    assert policy['head_only'] and policy['encoder_ratio'] == 0. and policy['encoder_loss'] is None
    assert policy['head_ratio'] == 1. and policy['updates'] == settings['updates']
    assert dict(head['plan'], directional_protection=settings) == plan
    assert paired.channel_pair(base, head, {}, 'cpu') == dict(baseline=1, spatial=1)
    with pytest.raises(ValueError):
        make(flags+' --dynamic-direction-from whatever')


@pytest.mark.parametrize('phase', ['bootstrap', 'render'])
@pytest.mark.parametrize('mixed', [True, False])
def test_real_step_gradient_shares(trial, phase, mixed, monkeypatch, tmp_path):
    model, geom, f, q = trial
    groups = [f, f[:1]]
    raw = to_raw(torch.cat(groups).flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:4]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=groups,
        group_ids=[torch.arange(a.shape[0]*a.shape[1]).reshape(a.shape[:2]) for a in groups],
        raw=raw, cameras=views, reference=Reference(raw), degree=3, white_background=False,
        val_cameras=[], test_cameras=[], record=dict(blocks_per_batch=2, fingerprint='x',
                                                    camera_fingerprints=dict(train='xyz')))
    args = entry.parser().parse_args(['--out', 'unused', '--local-response-weight', '.1',
                                       '--spatial-content', '--views-per-step', '4',
                                       '--directional-protection', '--sensitive-subspace'])
    model.wire_weight = .1
    opt = configure_stage(model, 1, 1.e-4)
    cache = entry.cache_scene(model, scene, local_response=True)
    scales = entry.fit_loss_scales([raw])
    def probes(points, cams, scene, n, rng):
        return torch.randn(n, *points.shape, generator=rng)
    monkeypatch.setattr(training, 'pixel_probes', probes)
    for _ in range(2):
        cache['attribute_probes'] = training.AttributeProbes.build(
            model, scene, cache, tmp_path/'teacher.pt', 'semantic', 33)
    def run(groups, control, *, head_only=False):
        torch.manual_seed(456)
        opt.zero_grad(set_to_none=True)
        args.q1_render_groups = groups
        args.direction_head_only = head_only
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            loss, stats = entry.train_update(model, scene, cache, dict(phase=phase, stage=1),
                6, views, scales, args, 0, global_step=321, mixed=mixed,
                direction_calibration=None if control else {})
        def flat(modules):
            return torch.cat([p.grad.flatten() for m in modules for p in m.parameters() if p.grad is not None])
        return (stats, flat([model.encoders[0], model.attribute_context[0].sender]), flat([model.protection]),
                flat([model.decoders, model.wire_repair]), torch.get_rng_state())
    base, trained = run(1, True), run(1, False)
    for idx, key, ratio in [(1, 'encoder', .2), (2, 'head', 1.)]:
        actual = (trained[idx]-base[idx]).norm()/base[idx].norm()
        assert actual.item() == pytest.approx(ratio, rel=1e-4)
        assert trained[0]['directional'][key]['ratio'] == pytest.approx(ratio, rel=1e-4)
    assert torch.equal(trained[3], base[3])
    assert torch.equal(trained[4], base[4])
    isolated = run(1, False, head_only=True)
    assert base[1].norm() > 0 and torch.equal(isolated[1], base[1])
    torch.testing.assert_close(isolated[2], trained[2])
    assert torch.equal(isolated[3], base[3]) and torch.equal(isolated[4], base[4])
    diag = isolated[0]['directional']
    assert diag['encoder']['ratio'] == 0. and diag['encoder']['main_norm'] > 0.
    assert diag['head']['ratio'] == pytest.approx(1., rel=1e-4)
    before, after = diag['predicted_energy_before'], diag['predicted_energy_after']
    assert 0 < before <= after <= 1
    assert after-before == pytest.approx(diag['predicted_energy_transfer'])
    if phase == 'render':
        merged = run(2, False)
        for a, b in zip(trained[1:], merged[1:]):
            torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-4)
