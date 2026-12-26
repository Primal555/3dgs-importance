from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc import spatial_protection
from gaussian_jscc.block_direction import RATIO, Segment
from gaussian_jscc.mean_power import MeanPowerDirection
from gaussian_jscc.mean_power_diagnosis import (
    EXTRA, PAIRED, REFS, compare, projected_energy, scores, trial_indices)
from gaussian_jscc.mean_power_replay import power_signals


def test_scan_preserves_replay_and_normalization():
    torch.manual_seed(234)
    net = MeanPowerDirection(torch.eye(16))
    seg = Segment.from_packet(torch.arange(54) % 3+1, [1, 21, 32], 1)
    z = torch.randn(54, 16)
    args = net, z, torch.randn(4, 54, 16)*.2, .04, seg, 2, 1.73
    _, old, _, _, _ = power_signals(*args)
    clean, noisy, audit, _, _ = power_signals(*args, extra_ratios=dict(EXTRA, same=RATIO))
    for k in old:
        torch.testing.assert_close(old[k], noisy[k], rtol=0, atol=0)
    torch.testing.assert_close(noisy['same'], noisy['fixed_ratio'])
    for k in EXTRA:
        torch.testing.assert_close(clean[k][0], z, atol=2.e-6, rtol=2.e-6)
    assert audit['peak_group_energy_error'] < 2.e-6
    assert not torch.equal(noisy['a100'], noisy['natural'])
    for invalid in ({'independent': 2.}, {'bad': float('nan')}, {'bad': .8}):
        with pytest.raises(ValueError):
            power_signals(*args, extra_ratios=invalid)


def test_paired_trial_shuffle_with_partial_groups_and_enhancements():
    ids = Segment.from_packet(torch.arange(54) % 3+1, [1, 21, 32], 1).groups(16)
    assert ids.bincount().tolist() == [1, 16, 5, 16, 16]
    obs = torch.randn(4, 54, 96)
    group = trial_indices(ids, 4, 'group', 928)
    point = trial_indices(ids, 4, 'point', 928)
    for i in ids.unique():
        assert group[:, ids == i].unique(dim=1).size(1) == 1
    assert point[:, ids == 1].unique(dim=1).size(1) > 1
    for idx in group, point:
        samples = obs[idx, torch.arange(54)]
        torch.testing.assert_close(samples.square().sum(0), obs.square().sum(0))
        assert torch.equal(samples[idx.argsort(0), torch.arange(54)], obs)


def test_group_cross_terms_and_shared_bias():
    x = torch.tensor([[[2., -2.]], [[2., -2.]], [[3., 3.]]])
    ids = torch.tensor([0, 0, 1])
    assert projected_energy(x, ids, 4).flatten().tolist() == [34., 50., 16., 32.]
    x[1].neg_()
    assert projected_energy(x, ids, 2).flatten().tolist() == [34., 18., 16., 0.]


def test_additional_reference_keeps_source_photo(monkeypatch):
    monkeypatch.setattr(spatial_protection, 'render', lambda x, *args: x)
    scene = SimpleNamespace(degree=1, record={'white_background': False})
    x = torch.ones(4, 3, 5, 5)
    views = [(None, 0*x[0], 3*x[0])]
    a = spatial_protection.render_errors(x, scene, views)
    b = spatial_protection.render_errors(x, scene, [(*views[0], 1.5*x[0])])
    assert torch.equal(a, b[..., :2])
    s = scores({k: b.tolist() for k in PAIRED})
    assert s[PAIRED[0]][REFS[2]]['mse'] == .25
    c = scores({k: (b*.1).tolist() for k in PAIRED})
    pairs = [dict(group=dict(scores=s), point=dict(scores=c))]
    assert compare(s, pairs)[PAIRED[0]]['photo']['point_minus_group'] == pytest.approx(10.)
