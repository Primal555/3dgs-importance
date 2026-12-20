from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import progressive_attribute_experiment as train
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import configure_stage, state_digest
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import content, activate
from test_wire_prefix_repair import pair


def plan(*extra):
    argv = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
            '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
            '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150 '
            '--spatial-content --local-response-weight 0.1').split()
    p = train.prepare(train.parser().parse_args(argv + list(extra)))[-1]
    p.update(selected_scenes=[], scene_records={})
    return p


def test_q1_fork_and_endpoints(content, tmp_path, monkeypatch):
    model, *_ = content
    path = tmp_path/'layer_01.pt'
    parent, trial = plan(), plan('--wire-recalibrate-from', str(path))
    assert trial['initialization']['remaining_steps'] == 38244
    assert trial['wire_recalibration']['after_bootstrap_step'] == 600
    for key in parent.keys() - {'initialization'}:
        assert trial[key] == parent[key]
    progress = dict(phase_index=1, phase_step=1122, step=19122, cycles={}, wire_calibration={'1': {'weight': .2}})
    train.save(path, model, None, progress, parent, {})
    original = state_digest(model.state_dict())
    activate(model)
    fork = train.fork_q1(model, path, trial)
    assert state_digest(model.state_dict()) == original
    assert fork['progress']['phase_index'] == 2 and fork['progress']['phase_step'] == 0
    assert fork['progress']['wire_calibration'] == progress['wire_calibration']
    with pytest.raises(ValueError):
        train.fork_q1(model, path, dict(trial, objective='changed'))
    with pytest.raises(ValueError):
        plan('--wire-recalibrate-from', str(path), '--noise-render-feedback')
    monkeypatch.setattr(paired, 'load', lambda x: x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *a, **kw: x)
    base = dict(plan=parent, state={'encoders.0.x': torch.ones(1)})
    records = {t: {'after_bootstrap_step': 600} for t in ['2', '3']}
    new = dict(plan=trial, progress=dict(wire_calibration=records), state=base['state'])
    assert paired.channel_pair(base, new, {}, 'cpu')['spatial'] is new
    with pytest.raises(ValueError):
        paired.channel_pair(base, dict(new, state={'encoders.0.x': torch.zeros(1)}), {}, 'cpu')
    with pytest.raises(ValueError):
        paired.channel_pair(new, new, {}, 'cpu')
    records['3'].clear()
    with pytest.raises(ValueError):
        paired.channel_pair(base, new, {}, 'cpu')


@pytest.mark.parametrize('tier', (2, 3))
def test_refresh_excludes_previous_weight_and_preserves_training(content, tier):
    model, geom, f, q = content
    activate(model)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f],
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=raw, degree=3,
        white_background=False, cameras=views, reference=Reference(raw),
        record={'blocks_per_batch': 2})
    args = train.parser().parse_args(['--out', 'unused', '--views-per-step', '2', '--spatial-content',
                                      '--wire-recalibrate-from', 'q1', '--local-response-weight', '.1'])
    cache = train.cache_scene(model, scene, local_response=True)
    scales = train.fit_loss_scales([raw])
    opt = configure_stage(model, tier, 1.e-4)
    state = torch.get_rng_state()
    before = state_digest(model.state_dict())
    model.wire_weight = 0.
    inputs = (model, [scene], {scene.name: cache}, tier, scales, args)
    expected = train.calibrate_wire_weight(*inputs)
    model.wire_weight = 1.
    progress = dict(phase_step=600, wire_calibration={str(tier): dict(weight=1.)})
    train.refresh_wire_weight(*inputs, progress)
    rec = progress['wire_calibration'][str(tier)]
    assert rec['initial']['weight'] == 1. and rec['after_bootstrap_step'] == 600
    assert model.wire_weight == pytest.approx(expected['weight']) and rec['records'] == expected['records']
    assert torch.equal(torch.get_rng_state(), state)
    assert state_digest(model.state_dict()) == before
    assert not opt.state and all(p.grad is None for p in model.parameters())
    with pytest.raises(ValueError):
        train.refresh_wire_weight(*inputs, progress)

    def run(measure, phase, finite=False):
        args.wire_recalibrate_from = 'q1' if measure else None
        torch.set_rng_state(state)
        opt.zero_grad(set_to_none=True)
        with patch('gaussian_jscc.rendering.render', side_effect=synthetic_render):
            loss, metrics = train.train_update(model, scene, cache, dict(phase=phase, stage=tier),
                1, views, scales, args, 0, global_step=601, noiseless=finite)
        return loss, metrics, torch.get_rng_state(), [p.grad for p in model.parameters() if p.grad is not None]

    for phase in ('bootstrap', 'render'):
        original, _, rng, gradients = run(False, phase)
        loss, row, now, actual = run(True, phase)
        assert torch.equal(original, loss) and torch.equal(rng, now)
        torch.testing.assert_close(actual, gradients, rtol=0, atol=0)
        assert row['wire_weight'] == expected['weight'] and row['wire_to_main_grad_ratio'] > 0.
        if phase == 'render':
            assert row['wire_to_render_grad_ratio'] > 0. and abs(row['wire_render_cosine']) <= 1.00001
        _, clean, _, _ = run(True, phase, True)
        assert clean['wire_weight'] == 0. and 'wire_mse_loss' not in clean


def test_render_probe_uses_retained_point_weights():
    layer = torch.nn.Linear(2, 1, bias=False)
    model = SimpleNamespace(wire_repair=SimpleNamespace(layers=[None, layer]), wire_weight=.5)
    probe = train.RenderWireProbe(model, 2)
    p = layer.weight.flatten()
    image = -3*p[0]
    objective = image
    for n, wire in [(3, 2*p[0]), (1, -2*p[0])]:
        aux = 2*p[1] + .5*wire
        probe.observe(torch.empty(n), aux, dict(wire_mse=wire))
        objective = objective + n/4*aux
    objective.backward()
    row = probe.metrics(4)
    assert row['wire_to_main_grad_ratio'] == pytest.approx(.25)
    assert row['wire_to_render_grad_ratio'] == pytest.approx(1/6)
    assert row['wire_render_cosine'] == pytest.approx(-1.)
