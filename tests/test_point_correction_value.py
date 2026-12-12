import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import reconstruct
from gaussian_jscc.observation_reliability import ObservationTrust
from gaussian_jscc.point_correction_value import (PointValue, motion_features, optimal_fraction,
                                                   outcomes, same_motion_fraction, value_loss)
from gaussian_jscc.point_value_audit import largest_error_group
from gaussian_jscc.receiver_world_risk import WorldCorrection, leaf_paths
from gaussian_jscc.reliable_geometry_render import point_bands
from gaussian_jscc.sibling_position_channel import band_rows, tree_sizes


def test_gain_and_harm_are_separate_point_labels_and_optimal_decision():
    # Move one unit toward four different targets, followed by an unchanged point.
    before = torch.tensor([[-2., 0., 0.], [-.4, 0., 0.], [.2, 0., 0.],
                           [-.5, 3., 0.], [1., 2., 3.]])
    move = torch.zeros_like(before)
    move[:4, 0] = 1.
    q, y = outcomes(before, move)
    torch.testing.assert_close(y, torch.tensor([[3., 0.], [0., .2], [0., 1.4], [0., 0.], [0., 0.]]))
    t = optimal_fraction(y / q[:, None].clamp_min(1.e-20))
    torch.testing.assert_close(t[:4], torch.tensor([1., .4, 0., .5]))
    predicted = (t*(y[:, 0]-y[:, 1])+t*(1.-t)*q)
    actual = before.square().sum(1)-(before+t[:, None]*move).square().sum(1)
    torch.testing.assert_close(actual, predicted)
    for u in torch.linspace(0, 1, 51):
        assert torch.all((before+u*move).square().sum(1)+1.e-6 >= (before+t[:, None]*move).square().sum(1))


def test_value_loss_fits_conditional_means_and_ignores_zero_motion():
    ratios = torch.tensor([1.5, .25], requires_grad=True)
    q = torch.tensor([2., 2., 0.])
    labels = torch.tensor([[6., 0.], [0., 1.], [0., 0.]])
    loss = value_loss(ratios.expand(3, -1), q, labels, torch.ones(3))
    loss.backward()
    torch.testing.assert_close(ratios.grad, torch.zeros(2))
    assert loss.isfinite()


def test_uniform_control_matches_movement_and_never_reads_targets():
    d = torch.tensor([[1., 0., 0.], [0., 3., 0.], [0., 0., 0.]])
    t = torch.tensor([0., 1., .5])
    u = same_motion_fraction(d, t)
    torch.testing.assert_close((u*d).square().sum(), (t[:, None]*d).square().sum())
    assert 0 < u < 1
    assert same_motion_fraction(d*0., t).item() == 0.


def test_largest_mistake_can_be_shared_by_a_whole_branch():
    ids, w = leaf_paths(np.array([8]))
    world = WorldCorrection(ids, w.float(), torch.ones(7, 3), torch.zeros(8, 3), torch.tensor(1.))
    shift = torch.zeros(7, 3)
    shift[ids[0, 1], 0] = 2.
    move = world.errors(shift)
    _, labels = outcomes(world.reference, move)
    t, ratios = torch.ones(8), torch.ones(8, 2)
    result = largest_error_group(world, shift, move, t, ratios, labels)
    assert result['points'] == 4 and result['level'] == 1 and result['all_worse']
    assert result['harm_share'] == 1. and result['actual_net'] == -1.
    assert largest_error_group(world, shift, move, t, ratios, labels*0.) is None


@pytest.mark.parametrize('lengths', [[1], [3, 7, 5], [256, 184, 127, 63, 1]])
def test_receiver_motion_and_decisions_match_inverse_on_irregular_paths(lengths):
    torch.manual_seed(734)
    counts = np.array(lengths)
    sizes = band_rows(counts)[:8]
    rows, weights = leaf_paths(counts)
    ranker, model = ObservationTrust().eval(), PointValue().eval()
    span = torch.tensor([2., 11., 85.])
    stats = torch.rand(sum(sizes)*3, 28)
    candidates = torch.rand(len(stats), 4)
    units = torch.rand(sum(sizes), 3)*.15
    proposal = ranker(stats, candidates)[0]
    features, move = motion_features(stats, candidates, proposal, rows, weights.float(), 2*units*span, chunk=5)
    assert torch.isfinite(features).all() and features.shape == (sum(counts), PointValue.width)
    blocks = [s*3 for s in sizes]
    obs = [(j, None, scale, x, c) for j, (scale, x, c) in enumerate(
        zip(units.split(sizes), stats.split(blocks), candidates.split(blocks)))]
    local, ranked, decisions = point_bands(obs, counts, span, ranker, model)
    roots = np.zeros(((len(tree_sizes(counts)[0])+31)//32, 3))
    a, b = [reconstruct(roots, bands, counts) for bands in (local, ranked)]
    np.testing.assert_allclose(move.detach().numpy(), (b-a)*span.numpy(), atol=3.e-6)
    np.testing.assert_allclose(decisions['value'], model(features)[0].detach().numpy(), atol=3.e-6)
    assert np.all(decisions['uniform'] == decisions['uniform'][0])
    energies = [np.square((b-a)*span.numpy()*t[:, None]).sum() for t in decisions.values()]
    assert energies[0] == pytest.approx(energies[1], rel=2.e-5)


def test_inactive_paths_never_read_dummy_splits():
    rows = torch.tensor([[0]*8, [1]*8])
    weights = torch.zeros(2, 8)
    weights[:, 0] = .5
    stats = torch.rand(6, 28)
    candidates = torch.rand(6, 4)
    proposal = candidates[:, 0] + .01
    scale = torch.ones(2, 3)
    a = motion_features(stats, candidates, proposal, rows, weights, scale)
    rows[:, 1:] = 1-rows[:, 1:]
    b = motion_features(stats, candidates, proposal, rows, weights, scale)
    torch.testing.assert_close(a, b)
    features, d = motion_features(stats, candidates, candidates[:, 0], rows, weights, scale)
    assert torch.count_nonzero(features) == torch.count_nonzero(d) == 0
