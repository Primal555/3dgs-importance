import pytest
import torch

from gaussian_jscc.direction_gram import (
    calibration, factor_plan, quadratic, response_scores, trace_stats, training_matrix, validation,
    verify_factors)
from gaussian_jscc.independent_direction import SharedDirection
from gaussian_jscc.independent_direction_replay import previous_model, report_models


def example():
    spec = dict(pilot_views=['a'], views=['b'], pilot_draws=list(range(8)),
                attribute_draws=[81], fit_probes_per_draw=8, selection_seed=42, geometry_draw=17)
    hashes = {'layer_01.pt': 'base', 'truck/directions.pt': 'direction', 'truck/plan.json': 'plan'}
    return hashes, spec


def test_joint_probes_recover_pilot_gram_without_validation_views():
    hashes, spec = example()
    plan = factor_plan('truck', hashes, spec)
    assert plan['cameras'] == ['a'] and plan['draws'] == list(range(8))
    with pytest.raises(ValueError):
        factor_plan('truck', hashes, dict(spec, pilot_views=spec['views']))
    j = torch.randn(5, 64, 16)
    gram = sum(part.transpose(1, 2).bmm(part) for part in j.split(8, dim=1))/64
    assert verify_factors(j, gram) < 1.e-5
    with pytest.raises(ValueError):
        verify_factors(j.flip(0), gram)


def test_gram_matches_image_linearization_and_gradients():
    torch.manual_seed(7)
    j = torch.randn(5, 23, 16, dtype=torch.float64)
    error = torch.randn(5, 16, dtype=torch.float64, requires_grad=True)
    a = quadratic(error, j.transpose(-1, -2) @ j)
    b = (j @ error.unsqueeze(-1)).square().sum((1, 2))
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(torch.autograd.grad(a.sum(), error)[0], torch.autograd.grad(b.sum(), error)[0])


def test_gram_preserves_point_mass_and_rejects_other_cameras(tmp_path):
    hashes, spec = example()
    gram = torch.zeros(4, 16, 16)
    gram[0, 0, 0], gram[1, 0, 0], gram[2, 5, 5] = 4., 1., 3.
    stats = trace_stats(gram, torch.eye(16)[:, :4].expand(4, -1, -1))
    assert stats['teacher_coverage'] == .625 and stats['top_point'] == .5
    path = tmp_path/'gram.pt'
    torch.save(dict(gram=gram, plan=calibration('truck', hashes, spec)), path)
    normalized = training_matrix(path, 'truck', hashes, spec, 4, 2)
    torch.testing.assert_close(normalized, gram/4)
    with pytest.raises(ValueError):
        training_matrix(path, 'truck', hashes, dict(spec, pilot_views=['other']), 4, 2)
    with pytest.raises(ValueError):
        calibration('truck', hashes, dict(spec, attribute_draws=[3]))
    with pytest.raises(ValueError):
        calibration('truck', hashes, dict(spec, views=['a']))


def test_training_rejects_validation_matrix_even_if_renamed(tmp_path):
    hashes, spec = example()
    spec['validation_probes_per_draw'] = 4
    plan = validation('truck', hashes, spec)
    assert plan['cameras'] == ['b'] and plan['draws'] == [81]
    path = tmp_path/'gram.pt'
    torch.save(dict(gram=torch.eye(16)[None], plan=plan), path)
    with pytest.raises(ValueError):
        training_matrix(path, 'truck', hashes, spec, 1, 1)


def test_point_normalization_equalizes_trace_and_preserves_cross_terms(tmp_path):
    hashes, spec = example()
    path = tmp_path/'gram.pt'
    gram = torch.zeros(4, 16, 16)
    gram[0, :2, :2] = torch.tensor([[4., -1.], [-1., 1.]])
    gram[1] = gram[0]*1.e-40
    gram[2] = torch.eye(16)*1.e5
    torch.save(dict(gram=gram, plan=calibration('truck', hashes, spec)), path)
    g = training_matrix(path, 'truck', hashes, spec, 4, 2, per_point=True)
    torch.testing.assert_close(g.diagonal(dim1=-2, dim2=-1).sum(-1), torch.tensor([2/3, 2/3, 2/3, 0.]))
    torch.testing.assert_close(g[0], gram[0]*(2/15))
    torch.testing.assert_close(g[1], g[0], atol=2.e-6, rtol=2.e-6)
    torch.testing.assert_close(g[2], torch.eye(16)/24)
    assert not g[3].any()
    torch.testing.assert_close(quadratic(torch.ones(4, 16), g)[:2], torch.full((2,), .4))
    # 训练归一化不会改写留给验证和原监督的矩阵。
    torch.testing.assert_close(torch.load(path, weights_only=True)['gram'], gram, rtol=0., atol=0.)
    with pytest.raises(ValueError):
        training_matrix(path, 'truck', hashes, dict(spec, pilot_views=['other']), 4, 2, per_point=True)


@pytest.mark.parametrize('bad', [0., -1., float('nan')])
def test_point_normalization_rejects_missing_or_invalid_sensitivity(tmp_path, bad):
    hashes, spec = example()
    path = tmp_path/'gram.pt'
    torch.save(dict(gram=torch.eye(16)[None]*bad, plan=calibration('truck', hashes, spec)), path)
    with pytest.raises(ValueError):
        training_matrix(path, 'truck', hashes, spec, 1, 1, per_point=True)


def test_score_weights_points_according_to_their_visibility():
    gram = torch.zeros(2, 16, 16)
    gram[0, 0, 0] = 9.
    gram[1, 1, 1] = 1.
    u = torch.eye(16)[:, :1]
    original = torch.ones(4, 2, 16)
    reduced = original.clone()
    reduced[:, 0] = 0.
    scores = response_scores(gram, dict(first=u), torch.zeros(2, 16),
                             dict(natural=original, reduced=reduced))
    assert scores['coverage']['first'] == pytest.approx(.9)
    assert scores['noise_ratio']['reduced'] == pytest.approx(.1)


def test_paired_model_rejects_a_changed_training_seed_or_basis(tmp_path):
    prior = dict(plan=dict(seed=42, loss='projector'), step=2, model=SharedDirection(torch.eye(16)).state_dict())
    path = tmp_path/'old.pt'
    torch.save(prior, path)
    now = dict(prior, plan=dict(seed=42, loss='quadratic', grams={}))
    assert not previous_model(path, now).training
    with pytest.raises(ValueError):
        previous_model(path, dict(now, plan=dict(now['plan'], seed=7)))
    with pytest.raises(ValueError):
        previous_model(path, dict(now, model=dict(now['model'], basis=-torch.eye(16))))


def test_point_comparison_requires_matching_training_matrices(tmp_path):
    old = dict(plan=dict(seed=42, loss='scene', grams={'truck': 'a'}), step=2,
               model=SharedDirection(torch.eye(16)).state_dict())
    path = tmp_path/'old.pt'
    torch.save(old, path)
    current = dict(old, plan=dict(old['plan'], loss='point', per_point_gram=True))
    assert not previous_model(path, current).training
    with pytest.raises(ValueError):
        previous_model(path, dict(current, plan=dict(current['plan'], grams={'truck': 'b'})))
    with pytest.raises(ValueError):
        previous_model(path, old)


def test_report_steps_require_the_same_run_and_correct_step(tmp_path):
    final = dict(plan=dict(seed=42, steps=4), step=4, model=SharedDirection(torch.eye(16)).state_dict())
    path = tmp_path/'step_000002.pt'
    torch.save(dict(final, step=2), path)
    models, hashes = report_models(tmp_path, final, [2])
    assert hashes.keys() == models.keys() == {'step_000002'}
    assert not models['step_000002'].training
    for steps in ([2, 2], [4], [0]):
        with pytest.raises(ValueError):
            report_models(tmp_path, final, steps)
    for other in (dict(final, step=1), dict(final, step=2, plan=dict(final['plan'], seed=99))):
        torch.save(other, path)
        with pytest.raises(ValueError):
            report_models(tmp_path, final, [2])
