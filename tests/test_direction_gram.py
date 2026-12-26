import pytest
import torch

from gaussian_jscc.direction_gram import calibration, quadratic, trace_stats, training_matrix, validation


def example():
    spec = dict(pilot_views=['a'], views=['b'], pilot_draws=list(range(8)),
                attribute_draws=[81], fit_probes_per_draw=8, selection_seed=42, geometry_draw=17)
    hashes = {'layer_01.pt': 'base', 'truck/directions.pt': 'direction', 'truck/plan.json': 'plan'}
    return hashes, spec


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
