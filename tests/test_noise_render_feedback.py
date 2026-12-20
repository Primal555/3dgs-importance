from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from gaussian_jscc import noise_render_feedback as fb
from gaussian_jscc import progressive_attribute_experiment as entry
from gaussian_jscc import spatial_prefix_evaluation as paired
from gaussian_jscc.attribute_context_layout import context_visits
from gaussian_jscc.data import to_raw
from gaussian_jscc.progressive_attribute_channel import configure_stage, frozen_digest
from test_semantic_attribute_controls import Reference, cameras, synthetic_render
from test_spatial_content import activate, content
from test_wire_prefix_repair import pair


def test_weights_edge_area_zero_and_detach():
    target = torch.zeros(3, 33, 56)
    noisy = target.clone()
    noisy[:, 32:, 32:] = 1.
    w, row = fb.spatial_weights(noisy.requires_grad_(), noisy, target, target)
    assert w.shape == (1, 33, 56) and not w.requires_grad
    assert row['affected_fraction'] == pytest.approx(24/(33*56))
    assert w.mean() == pytest.approx(1.)
    assert (w.max()/w.min()) == pytest.approx(3.)
    assert torch.equal(w, fb.spatial_weights(noisy, noisy, target, target)[0])
    for ref in (target, noisy):
        w, row = fb.spatial_weights(target, target, ref, target)
        assert torch.equal(w, torch.ones_like(w)) and not row['positive_delta']


def test_weighted_render_gradient_and_stopped_reference():
    # 左右两块带噪 MSE 相同，只有左侧相对有限符号直解变差。
    target = torch.zeros(3, 32, 64)
    raw = torch.full((2, 2), .5, requires_grad=True)
    task = SimpleNamespace(cameras=[None], degree=3, white_background=False,
                           reference=SimpleNamespace(get=lambda *args: target),
                           objective=lambda *args: (None, dict(image_aux_weighted=torch.tensor(0.),
                                                               image_ssim_loss=torch.tensor(0.))))
    feedback = fb.NoiseRenderTask(task)
    feedback.finite_rows.append(torch.tensor([[0.], [.5]]))

    def render(x, *args):
        return x.view(1, 1, 2).expand(3, 32, 2).repeat_interleave(32, 2)

    with patch('gaussian_jscc.rendering.render', side_effect=render):
        assert feedback.backward_scene(raw) == pytest.approx(.25)
    torch.testing.assert_close(raw.grad, torch.tensor([[1/3, 1/3], [1/6, 1/6]]))
    assert not feedback.finite_rows


def test_feedback_positions_and_pairing(monkeypatch):
    visits = context_visits(250, 50)
    ids = fb.selected_visits(visits)
    assert len(ids) == 78 and all(not visits[i-1][0] for i in ids)
    assert sum(visits[i-1][1] for i in ids) == 15
    args = ('--out unused --dry-run --three-tier-scratch --attribute-context --wire-repair '
            '--stable-context-render --train-scenes truck playroom bonsai --bootstrap-steps 12000 '
            '--bootstrap-finite-steps 2400 --render-steps 750 --render-finite-steps 150').split()

    def make(opts):
        p = entry.prepare(entry.parser().parse_args(args + opts.split()))[-1]
        p.update(selected_scenes=[], scene_records={})
        return dict(plan=p, state={'semantic.x': torch.ones(1)})

    feedback = make('--spatial-content --noise-render-feedback')
    content_base = make('--spatial-content')
    new, old = feedback['plan'], content_base['plan']
    assert new['total_updates'] == 57366
    assert new['noise_render_feedback']['uniform_updates'] == 189
    assert new['noise_render_feedback']['mixed_updates'] == 45
    assert old == {k: v for k, v in new.items() if k != 'noise_render_feedback'}
    monkeypatch.setattr(paired, 'load', lambda x: x)
    monkeypatch.setattr(paired, 'restore_context', lambda x, *a, **kw: x)
    for base in (make(''), content_base):
        assert paired.channel_pair(base, feedback, {}, 'cpu')['spatial'] is feedback
    with pytest.raises(ValueError):
        paired.channel_pair(feedback, feedback, {}, 'cpu')
    with pytest.raises(ValueError):
        make('--noise-render-feedback')


@pytest.mark.parametrize('tier,mixed', [(1, False), (1, True), (2, True), (3, False), (3, True)])
def test_real_codec_replay_and_rng(content, tier, mixed):
    model, geom, f, q = content
    activate(model)
    raw = to_raw(f.flatten(0, 1), geom, model)
    views = cameras('fixture', split='train')[:2]
    scene = SimpleNamespace(name='fixture', geometry=geom, groups=[f],
        group_ids=[torch.arange(q.numel()).reshape_as(q)], raw=raw, degree=3,
        white_background=False, cameras=views, reference=Reference(raw),
        record={'blocks_per_batch': 2})
    args = entry.parser().parse_args(['--out', 'unused', '--views-per-step', '2', '--spatial-content',
                                      '--noise-render-feedback', '--local-response-weight', '.1'])
    scales = entry.fit_loss_scales([raw])
    cache = entry.cache_scene(model, scene, local_response=True)
    opt = configure_stage(model, tier, 1e-4)
    model.wire_weight = .001
    frozen = frozen_digest(model)
    state = torch.get_rng_state()
    orig = model.receive
    samples = []

    def record(observation, *a, **kw):
        output = orig(observation, *a, **kw)
        samples.append((observation.detach().clone(), output[0].detach().clone()))
        return output

    def update(feedback):
        torch.set_rng_state(state)
        opt.zero_grad(set_to_none=True)
        samples.clear()
        with patch.object(model, 'receive', side_effect=record), patch(
                'gaussian_jscc.rendering.render', side_effect=synthetic_render):
            return entry.train_update(model, scene, cache, dict(phase='render', stage=tier), 1, views,
                                      scales, args, 0, global_step=11, mixed=mixed, feedback=feedback)

    update(False)
    reference, rng = samples[0], torch.get_rng_state()
    loss, row = update(True)
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(samples) == 5
    assert not torch.equal(samples[0][0], samples[1][0])
    for i in (0, 1):
        torch.testing.assert_close(samples[0][i], reference[i])
        for branch in (0, 1):
            torch.testing.assert_close(samples[branch][i], samples[branch+3][i])
    info = row['noise_render_feedback']
    assert loss.isfinite() and row['wire_mse_loss'] > 0
    assert row['render_loss'] == pytest.approx(info['weighted_mse']+args.ssim_weight*info['ssim_loss'])
    assert info['delta_mse'] == pytest.approx(info['awgn_mse']-info['finite_mse'], abs=1.e-7)
    for group in (model.encoders, model.decoders, model.wire_repair.layers):
        assert sum(p.grad.abs().sum() for p in group[tier-1].parameters() if p.grad is not None) > 0
    opt.step()
    assert frozen_digest(model) == frozen
