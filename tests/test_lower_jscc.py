import copy

import numpy as np
import pytest
import torch

from gaussian_jscc.center_detail import (detail_network, receive_details, reconstruct,
                                         transmit_details, unpack_details)
from gaussian_jscc.lower_checks import errors
from gaussian_jscc.lower_experiment import band_weights, select_bands
from gaussian_jscc.lower_jscc import DisplacementCurve, decode, network, supplement
from gaussian_jscc.lower_precision import ScalePrecision
from gaussian_jscc.lower_render import interventions
from gaussian_jscc.range_curve import CurveRangeJSCC
from gaussian_jscc.range_experiment import write
from gaussian_jscc.sibling_position_channel import analyze, tree_sizes


@pytest.fixture
def cloud():
    torch.manual_seed(51)
    counts = np.array([256, 137, 67, 1])
    xyz = np.random.default_rng(51).integers(65536, size=(counts.sum(), 3))/65535.
    return counts, analyze(xyz, counts)[:8]


def test_projection_weights_follow_uneven_tree(cloud):
    counts, bands = cloud
    diag = torch.rand(int(counts.sum()), 3)
    groups, _ = tree_sizes(counts)
    centers = np.zeros(((len(groups)+31)//32, 3))
    weights = band_weights(diag, counts)
    for level, w in enumerate(weights):
        assert w.shape == bands[level].shape
        for i in (0, len(w)-1):
            delta = [np.zeros_like(v) for v in bands]
            delta[level][i] = 1.
            xyz = reconstruct(centers, delta, counts)
            np.testing.assert_allclose(w[i].numpy(), (xyz**2*diag.numpy()).sum(0), rtol=2.e-6)


@pytest.mark.parametrize('k', (2, 3, 8))
def test_nonuniform_coordinates_are_continuous_and_trainable(k):
    torch.manual_seed(25)
    curve = DisplacementCurve(k, 64)
    curve.initialize(torch.cat((torch.full((4096,), .5), torch.rand(4096))))
    knots = curve.knots()
    assert knots[0] == 0 and knots[-1] == 1 and torch.all(knots.diff() > 0)
    values = torch.cat((knots.detach(), torch.rand(100)))
    table = curve.dictionary()
    clean = curve.encode(values, table)
    torch.testing.assert_close(clean.square().sum(1), torch.full_like(values, k))
    torch.testing.assert_close(curve.decode(clean, table, 0.)[:, 0], values, atol=2.e-6, rtol=0.)
    noisy = clean + .2*torch.randn_like(clean)
    estimate = curve.estimate(noisy, table, .1)
    torch.testing.assert_close(curve.decode(noisy, table, .1)[:, 0], estimate)
    (estimate-values).square().mean().backward()
    for param in (curve.width_logits, curve.log_prior, curve.map[-1].weight):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0


def test_equal_cost_and_oracle_isolation(cloud):
    counts, values = cloud
    net, old, ranges = network(), detail_network(), CurveRangeJSCC()
    ref = transmit_details(old, ranges, values, counts, 10., 55)
    wire = transmit_details(net, ranges, values, counts, 10., 55)
    assert wire.shape == ref.shape
    for (_, _, old_r, _), (_, _, new_r, _) in zip(unpack_details(ref, counts), unpack_details(wire, counts)):
        assert torch.equal(old_r, new_r)
    output = decode(net, ranges, wire, counts, .1)
    control = receive_details(net, ranges, wire, counts, .1)
    diagnostics = interventions(values, counts, ranges, wire, output, .1)
    for j, v in enumerate(values):
        np.testing.assert_allclose(output[j], control[j], atol=1.e-6, rtol=0.)
        np.testing.assert_allclose(diagnostics['ideal_ranges'][j]*diagnostics['ideal_displacements'][j],
                                   v*output[j], atol=1.e-7, rtol=1.e-6)


@pytest.mark.parametrize('db', [None, 5., 10.])
def test_all_eight_levels_and_prefixes_use_distinct_tables(cloud, db):
    counts, values = cloud
    tx, ranges, scale = network(), CurveRangeJSCC(), ScalePrecision()
    rx, rr, receiver = copy.deepcopy((tx, ranges, scale))
    power = 0. if db is None else 10.**(-db/10.)
    wire = transmit_details(tx, ranges, values, counts, db, 81)
    lengths = [len(s) for _, s, _, _ in unpack_details(wire, counts)]
    previous = None
    for k in (1, 2, 3):
        extra = supplement(scale, values, counts, k, db, 95)
        assert extra.shape == (3*k*sum(lengths), 2)
        if previous is not None:
            assert torch.equal(extra.view(-1, k, 2)[:, :-1], previous)
        previous = extra.view(-1, k, 2)
        decoded = decode(rx, rr, wire, counts, power, precision=receiver, extra=extra, k=k)
        assert len(decoded) == 8
        assert all(np.isfinite(v).all() for v in decoded)
        if db is None:
            assert extra.square().sum().item() == pytest.approx(len(extra), rel=2.e-6)
            for result, initial in zip(decoded, values):
                np.testing.assert_allclose(result, initial, atol=1.e-5, rtol=0.)
    for wrong in (extra[:-1], torch.cat((extra, extra[:1])), extra*torch.nan):
        with pytest.raises(ValueError):
            decode(rx, rr, wire, counts, power, precision=receiver, extra=wrong, k=3)


def test_holdout_reports_displacement_at_its_true_level(cloud):
    counts, values = cloud
    prediction = [value.copy() for value in values]
    prediction[3][0, 1] += .25
    result = errors(prediction, values, counts, np.array([2., 4., 6.]))
    assert result['peak_axis_per_level'] == pytest.approx([0.,0.,0.,1.,0.,0.,0.,0.])
    assert result['off_grid'] == 16


def test_refit_only_replaces_improved_levels(tmp_path):
    for name, ratios in [('learned', [[1., 1.], [1., 1.]]), ('balanced', [[.4, 2.], [.5, 3.]])]:
        path = tmp_path/name
        path.mkdir()
        torch.save(network().state_dict(), path/'final.pt')
        write(path/'complete.json', [dict(level=i, ratios=r) for i, r in enumerate(ratios)])
    select_bands(tmp_path)
    selected = torch.load(tmp_path/'balanced/selected.pt', weights_only=True)
    first = torch.load(tmp_path/'learned/final.pt', weights_only=True)
    second = torch.load(tmp_path/'balanced/final.pt', weights_only=True)
    for name, value in selected.items():
        expected = second if name.startswith('0.') else first
        assert torch.equal(value, expected[name])
