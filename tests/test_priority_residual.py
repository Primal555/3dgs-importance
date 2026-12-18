from types import SimpleNamespace

import pytest
import torch

from gaussian_jscc.context_budget import SceneBudget
from gaussian_jscc.context_exchange import group_ids, verify
from gaussian_jscc.priority_residual import (PriorityResidual, candidates, features, fit, layout,
                                             pair_logits, priority_map, targets)
from gaussian_jscc.priority_residual_experiment import collect, training_specs
from gaussian_jscc import priority_residual_experiment as experiment


def fixture():
    valid = torch.arange(4*256).reshape(4, 256) < 774
    score = torch.zeros_like(valid, dtype=torch.float)
    score[0, :8] = torch.tensor([0., 2., 3., 3., 8., 9., 10., 11.])
    score[1, :4] = torch.tensor([2., 3., 8., 9.])
    score[3, :3] = torch.tensor([3., 7., 10.])
    ranking = SceneBudget(score, valid)
    return ranking.layout((14, 8, 4)), priority_map(ranking)


def test_zero_preserves_stable_order_and_dropped_rows():
    base, score = fixture()
    net = PriorityResidual(7, .18)
    delta = net(torch.randn(*base.shape, 7))
    assert delta.count_nonzero() == 0
    assert torch.equal(layout(base, score, delta), base)
    delta[base == 0] = 1.e5
    assert torch.equal(layout(base, score, delta), base)
    delta[0, 1, 0] = 100.
    q = layout(base, score, delta)
    verify(base, q)
    assert q[0, 1] == 2


def test_candidates_change_one_adjacent_pair_and_do_not_repeat():
    base, score = fixture()
    seen = set()
    for q, pairs in candidates(base, score, 42):
        verify(base, q)
        assert len(group_ids(base, q)) == 2*int((base > 0).sum())
        assert torch.equal((q != base).sum(1), torch.bincount(pairs[:, 0], minlength=4)*2)
        assert len(pairs[:, 0].unique()) == len(pairs)
        for i, lo, hi, k in pairs.tolist():
            assert (i, lo, hi) not in seen
            assert base[i, lo] == k+1 and base[i, hi] == k+2
            assert q[i, lo] == k+2 and q[i, hi] == k+1
            seen.add((i, lo, hi))
    assert {i for i, _, _ in seen} == {0, 1, 3}


def test_conflicts_and_invisibility_are_downweighted():
    y = torch.tensor([[1., 1., 1.], [-1., -1., -1.], [3., 1., -1.], [0., 0., 0.]])
    head = torch.tensor([0, 1, 0, 1])
    target, weight = targets(y, head)
    assert target.tolist() == [1., 0., 1., 0.]
    assert weight[0] > weight[2] > weight[3] == 0
    torch.testing.assert_close(weight[head == 0].sum(), weight[head == 1].sum())
    with pytest.raises(ValueError):
        targets(y[:, :1], head)


def test_train_residual_reverses_only_the_beneficial_comparison():
    x = torch.tensor([[[1.], [-1.]], [[-1.], [1.]]]).repeat(24, 1, 1)
    gap = torch.full((len(x),), -.04)
    head = torch.tensor([0, 0, 1, 1]).repeat(12)
    y = x[:, 0].expand(-1, 3).clone()
    y[head == 1] *= -1
    net = fit(x, gap, head, y, .15, 12, 'cpu')
    logits, _ = pair_logits(net, x, gap, head)
    assert (logits.sign() == y[:, 0]).all()
    assert (net(x).abs() <= net.radius).all()


def test_fixed_training_cameras_and_feature_shapes():
    rec = dict(train_view_names=list(range(50)), validation_view_names=[51], test_view_names=[53])
    scene = SimpleNamespace(record=rec, name='truck')
    names, draws = training_specs(scene, 17)
    assert len(set(names)) == 32 and len(set(draws)) == 3
    rec['validation_view_names'].append(names[1])
    with pytest.raises(ValueError):
        training_specs(scene, 17)
    q, score = fixture()
    inputs = SimpleNamespace(points=torch.randn(4, 256, 187), ids=torch.randint(256, (4, 256, 3)),
                             edges=torch.rand(4, 256, 3))
    x = features(inputs, q, score, slice(0, 4))
    assert x.shape == (4, 256, 201) and x.isfinite().all()


def test_paired_label_index_and_cache(monkeypatch, tmp_path):
    base, score = fixture()
    rec = dict(train_view_names=list(range(32)), validation_view_names=[], test_view_names=[])
    scene = SimpleNamespace(name='truck', record=rec, views=lambda selected: (selected, None))
    config = SimpleNamespace(attribute_batch=16)
    monkeypatch.setattr(experiment, 'original_order', lambda scene, q: q)
    monkeypatch.setattr(experiment, 'AllocationUses', lambda *a: SimpleNamespace(fields={}))
    monkeypatch.setattr(experiment, 'deliver', lambda *a, **k: (0, None))
    def direction(before, after, ids, n, *args, **kwargs):
        return -torch.bincount(ids[ids >= 0], minlength=n).double()
    monkeypatch.setattr(experiment, 'directional', direction)
    args = scene, None, None, config, None, base, score, {}, tmp_path, 17, 192, .15
    pair, gap, head, gain = collect(*args)
    assert gain.shape == (len(pair), 3) and (gap <= 0).all()
    assert torch.equal(gain[:, 0], 2*(base[pair[:, 0]] > 0).sum(1))
    monkeypatch.setattr(experiment, 'deliver', None)
    assert torch.equal(collect(*args)[-1], gain)
