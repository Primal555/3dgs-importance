import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import reconstruct
from gaussian_jscc.detail_reliability import DetailContext
from gaussian_jscc.observation_reliability import ObservationTrust, choices, round_support
from gaussian_jscc.point_correction_value import PointValue
from gaussian_jscc.receiver_world_risk import WorldCorrection, leaf_paths
from gaussian_jscc.reliable_geometry_render import point_bands
from gaussian_jscc.shared_displacement import (SplitTrust, decide, footprint, reconstructed_error,
                                                 residual_fractions)
from gaussian_jscc.shared_split_experiment import combine, split_costs, subtrees
from gaussian_jscc.sibling_position_channel import band_rows, tree_sizes
from gaussian_jscc.tree_reliability import TreePrior


def test_three_round_support_uses_only_received_evidence_and_checks_each_omission():
    obs = torch.tensor([[.2, 1., .7, -.3, .6, .9, 1., .5]])
    codes = torch.tensor([[1., 0., 1., 0., 1., 0., -1., 0.],
                          [-1., 0., 1., 0., -1., 0., 1., 0.]])
    values = torch.tensor([0., 1.])
    power = .5
    prior = torch.tensor([[3., 0.], [0., 3.]])
    full = prior + (obs @ codes.T)*(2./power)
    result = round_support(obs, codes, values, power, full[:1], full[1:]).reshape(3, 6)
    for i, sl in enumerate((slice(0, 4), slice(4, 6), slice(6, 8))):
        ll = -((obs[:, sl]-codes[:, sl]).square().sum(1))/power
        mask = torch.ones(8, dtype=torch.bool)
        mask[sl] = False
        reduced = prior + (obs[:, mask] @ codes[:, mask].T)*(2./power)
        for j, estimates in enumerate((full, reduced)):
            local, tree = estimates.argmax(1)
            torch.testing.assert_close(result[i,j].sinh(), ll[tree]-ll[local])


def test_extra_signals_leave_original_candidates_intact():
    torch.manual_seed(19)
    inputs = (torch.randn(12, 8), torch.randn(51, 8), torch.linspace(0., 1., 51),
              torch.randn(51), .2, DetailContext(), TreePrior(), torch.randn(12, 67),
              torch.rand(12), 4)
    x, c = choices(*inputs)
    expanded, same = choices(*inputs, shared=True)
    assert expanded.shape == (12, 82)
    torch.testing.assert_close(expanded[:, :28], x)
    torch.testing.assert_close(same, c)
    torch.testing.assert_close(expanded[:, 46:], inputs[7][:, 31:])


@pytest.mark.parametrize('counts', [[8, 1], [7, 4, 2], [256, 183, 1, 255]])
def test_marginal_cost_is_the_actual_error_on_every_affected_leaf(counts):
    rows, weights = leaf_paths(np.array(counts))
    n = int(rows.max())+1
    support = footprint(rows, weights, n)
    torch.manual_seed(13)
    delta = torch.randn(n, 3, dtype=torch.double)
    error = torch.randn(len(rows), 3, dtype=torch.double)
    a, b = split_costs(delta, error, rows, weights)
    for node in (0, n//2, n-1):
        affected = ((rows == node) & (weights != 0)).any(1)
        torch.testing.assert_close(support[node, 0].exp2(), affected.sum().double())
        for axis in range(3):
            i = 3*node+axis
            gate = torch.zeros(3*n, dtype=torch.double)
            gate[i] = .61
            result = reconstructed_error(error, delta, rows, weights, gate)
            torch.testing.assert_close(result[~affected], error[~affected])
            actual = (result.square()-error.square()).sum()
            torch.testing.assert_close(actual, .61*(.61*a[i]+b[i]))


def test_minibatches_keep_entire_subtrees_and_their_gradients():
    torch.manual_seed(938)
    rows, weights = leaf_paths(np.array([249, 81, 195, 256, 19]))
    n = int(rows.max())+1
    error, scale = torch.randn(len(rows), 3).double(), torch.rand(n, 3).double()
    world = WorldCorrection(rows, weights, scale, error, torch.tensor(1.))
    x = torch.randn(n, 3, dtype=torch.double, requires_grad=True)
    trees = [(x[ids], sub.scale, sub.reference, sub.rows, sub.weights) for ids, sub in subtrees(world)]
    features, delta, e, r, w = combine(trees)
    assert len(features) == len(x) and len(e) == len(error)
    observed = reconstructed_error(e, delta, r, w, features.sigmoid())
    expected = world.errors(x.sigmoid())
    torch.testing.assert_close(observed, expected)
    torch.testing.assert_close(torch.autograd.grad(observed.square().sum(), x)[0],
                               torch.autograd.grad(expected.square().sum(), x)[0])


@pytest.mark.parametrize('counts', [[1], [7, 6, 13, 255, 9]])
def test_render_and_audit_decisions_agree_without_any_labels(counts):
    torch.manual_seed(451)
    counts = np.array(counts)
    widths = band_rows(counts)[:8]
    n = sum(widths)
    rows, weights = leaf_paths(counts)
    weights = weights.float()
    support = footprint(rows, weights, n)
    ranker, point, net = ObservationTrust().eval(), PointValue().eval(), SplitTrust().eval()
    torch.nn.init.normal_(net.net[-1].weight)
    x, c = torch.rand(3*n, 82), torch.rand(3*n, 4)
    unit = torch.rand(n, 3)
    span = torch.tensor([2., 5., 30.])
    _, screened, gate = decide(x, c, support, 2*unit*span, ranker, net)
    assert torch.all((gate >= 0.) & (gate <= 1.))
    t, move = residual_fractions(point, x, c, screened, rows, weights, 2*unit*span)
    inputs = [(j, None, u, f, m) for j, (u, f, m) in enumerate(zip(
        unit.split(widths), x.split([3*w for w in widths]), c.split([3*w for w in widths])))]
    local, ranked, fractions = point_bands(inputs, counts, span, ranker, point, net)
    roots = np.zeros(((len(tree_sizes(counts)[0])+31)//32, 3))
    full = (reconstruct(roots, ranked, counts)-reconstruct(roots, local, counts))*span.numpy()
    assert fractions['split'] is None
    np.testing.assert_allclose(full, move.numpy(), atol=3.e-6)
    np.testing.assert_allclose(fractions['split_point'], t.numpy(), atol=3.e-6)
