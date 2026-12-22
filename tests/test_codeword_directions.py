import numpy as np
import torch

from gaussian_jscc.codeword_directions import candidates, pair_geometry, score_image, wave_geometry
from gaussian_jscc.codeword_direction_report import describe, measurements, slope
from gaussian_jscc.codeword_separation import binary_error


def test_select_each_field_within_scene_and_pair_only_same_point():
    effects = np.array([[9., 7., 8., 7., 1., 0., 0., 0.],
                        [8., 1., 7., 0., 0., 1., 1., 0.],
                        [0., 5., 8., 4., 1., 1., 1., 0.]])
    np.testing.assert_array_equal(candidates(effects),
                                  [[0, 0, 1], [2, 0, 1], [2, 0, 2], [2, 1, 2]])
    assert candidates(np.zeros_like(effects)).shape == (0, 3)


def test_same_and_opposite_directions_have_distinct_risk():
    x = torch.tensor([[2., 0.]]).expand(3, -1)
    y = torch.tensor([[2., 0.], [0., 2.], [-2., 0.]])
    value = pair_geometry(x, y)
    torch.testing.assert_close(value[:, 2], torch.tensor([1., 0., -1.]))
    torch.testing.assert_close(value[:, 3], torch.tensor([0., 8., 16.]))
    assert binary_error(value[0, 3]) == .5
    assert binary_error(value[1, 3]) > binary_error(value[2, 3])


def test_full_wave_includes_other_points_and_all_gain_repetitions():
    z = torch.zeros(2, 2, 2)
    a, b = z.clone(), z.clone()
    a[:, 0, 0], b[:, 0, 0] = 1., 1.
    a[:, 1, 0], b[:, 1, 0] = 1., -1.
    g = torch.zeros(2, 1, 2)
    index = torch.tensor([[0, 0, 1], [1, 0, 1]])
    gain = g.clone()
    gain[:, 0, 0] = 2.
    result = wave_geometry([(z, None), (a, None), (b, None)], [g, g, gain],
                           index, torch.tensor([0, 1]), chunk=1)
    torch.testing.assert_close(result[:, 0, 3], torch.tensor([16., 16.]))
    torch.testing.assert_close(result[:, 1, 2], torch.tensor([1., -1.]))
    torch.testing.assert_close(result[:, 0, 2], torch.zeros(2))


def test_sparse_projection_and_full_image_error_include_outside_pixels():
    base = torch.tensor([1., .4, .5, .2, .5])
    x = torch.tensor([1., .0, .5, .6, .5])
    y = torch.tensor([1., .8, .5, .6, .5])
    pix = torch.tensor([1, 3])
    for side, ref in enumerate((x, y)):
        for observed in (x, y, (x+y)/2, torch.tensor([0., .1, .2, .6, .8])):
            score, mse = score_image(observed-base, pix, (x-base)[pix], (y-x)[pix], side)
            torch.testing.assert_close(score, ((observed-x)*(y-x)).sum()/(y-x).square().sum())
            torch.testing.assert_close(mse, (observed-ref).square().mean())


def test_independent_draws_exclude_same_noise_and_track_actual_mse():
    # 共同扰动下始终有左 < 右，互换两次噪声后只有一种组合会反转。
    p = np.array([[[0., 1.]], [[0., .4]], [[.6, 1.]]])
    # 两个候选分别离原点较远，但彼此接近。
    d = dict(ids=np.array([[4, 1, 3]]), blocks=np.array([50]), image=np.ones((1, 4)),
             wave=np.array([[[1.1, 1.1, 1., 0.]]*2]), oracle=np.array([.5]), projection=p,
             source_mse=np.array([[[1., 3.]], [[2., 4.]], [[4., 6.]]]))
    row = measurements(d, 1)
    assert row['clean'][0] and row['miss'][0] == .5 and row['flips'][0] == .5
    assert row['increase'][0] == 2.
    np.testing.assert_allclose(row['orthogonal'], binary_error(torch.tensor([2.42])).numpy(), rtol=2e-6)
    report = describe(row)
    assert report['clear_vs_original'] == report['newly_ambiguous'] == 1


def test_direction_slope_controls_strata_and_repeated_points():
    strata = np.repeat(np.eye(2), 8, axis=0)
    point = np.repeat(np.arange(8), 2)
    x = np.arange(16)/16
    y = .2*strata[:, 1]+.3*x
    est = slope(x, y, strata, point)
    np.testing.assert_allclose([est['per_0p1'], *est['approx95']], [.03]*3)
    assert slope(x, y, strata, np.zeros(len(x))) is None
