"""正档排序、q0 重入和实际混档开销的小场景验证。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import context_joint_experiment as runner
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_joint import (Reentry, Upgrade, assign, candidate_features, candidates,
                                         counts, fit_reentry, predict, upgrade_loss)
from gaussian_jscc.context_keep import ContextKeep, original_order, prepare, select
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import BLOCK
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def test_all_four_actions_keep_identical_budget_and_pairing():
    q = torch.tensor([[0, 0, 1, 1, 2, 3]]*4 + [[0, 1, 2, 2, 1, 0], [0, 0, 0, 0, 0, 0]])
    valid = torch.ones_like(q, dtype=torch.bool)
    valid[-1, 1:] = False
    scores = torch.tensor([[.1, .2, .5, .3, .8, .6]]*6)
    gain = torch.stack([scores, scores*2], -1)
    pairs = candidates(q, valid, scores, gain)
    assert pairs.rows.tolist() == [0, 1, 2, 3]
    assert pairs.slots.tolist() == [[1, 3, 4, 5]]*4
    matched, joint = runner.decide(q, valid, pairs, torch.arange(4))
    assert torch.equal(matched > 0, joint > 0)
    assert torch.equal(matched[0], q[0]) and torch.equal(matched[1], joint[1])
    assert matched[:, 1].tolist() == [0, 1, 1, 1, 1, 0]
    assert joint[:, 1].tolist() == [0, 1, 2, 3, 1, 0]
    assert joint[2].tolist() == [0, 2, 1, 0, 1, 3]
    assert joint[3].tolist() == [0, 3, 1, 0, 2, 1]
    assert torch.equal(joint[4:], q[4:])
    assert torch.equal(counts(q, valid), counts(joint, valid))
    with pytest.raises(ValueError):
        pairs.apply(joint, torch.arange(4))
    empty = candidates(q[-1:], valid[-1:], scores[-1:], gain[-1:])
    assert len(empty.rows) == 0
    assert torch.equal(empty.apply(q[-1:], torch.empty(0, dtype=torch.long)), q[-1:])


def test_quota_tail_and_no_gradient_on_padding():
    score = torch.tensor([[1., 2., 3., 4., 5.], [3., 1., 2., 4., 5.]])
    keep = torch.tensor([[True]*4+[False], [False]*5])
    budget = torch.tensor([[1, 2, 1, 1], [1, 0, 0, 0]])
    pred = torch.stack([-score, score], -1).requires_grad_(True)
    q = assign(keep, budget, pred)
    assert q.tolist() == [[2, 1, 1, 3, 0], [0]*5]
    upgrade_loss(pred, -pred.detach(), keep).backward()
    assert not pred.grad[~keep].any() and pred.grad[keep].abs().sum() > 0


def test_same_background_upgrade_direction(monkeypatch):
    def renderer(raw, camera, degree, white_background, existence):
        return (raw[:, 0]*existence).sum().expand(3, 4, 4)
    monkeypatch.setattr(runner, 'render', renderer)
    ref = SimpleNamespace(degree=0, white_background=False, get=lambda *a: torch.ones(3, 4, 4))
    raws = [torch.full((1, 1), v) for v in (.2, .4, .1)]
    valid = torch.tensor([[True, False]])
    gain = runner.marginal_gain(raws, valid, [None], ref, CleanPhotoDistortion('mse', 0., 1.),
                                torch.Generator())
    torch.testing.assert_close(gain, torch.tensor([[[.4, -.2], [0., 0.]]]))


def test_reentry_minimizes_cost_and_frozen_keep():
    scene, endpoints = build()
    scene.order = np.random.default_rng(5).permutation(len(scene.raw))
    attr = endpoints['native'].requires_grad_(False)
    data = prepare(scene, attr, torch.tensor([210, 210, 9]), 2)
    keep_net = ContextKeep().eval().requires_grad_(False)
    scores, keep = runner.choose(keep_net, data, 2)
    up = Upgrade()
    gains = predict(up, data, scores, keep, 3)
    torch.testing.assert_close(gains, predict(up, data, scores, keep, 1))
    q = assign(keep, torch.tensor([[46, 70, 70, 70]]*2+[[2, 3, 3, 3]]), gains)
    pairs = candidates(q, data.valid, scores, gains)
    features = candidate_features(data, scores, gains, q, pairs, keep_net, 2)
    assert features.shape == (3, 124) and not features.requires_grad
    gate = Reentry()
    assert fit_reentry(gate, features, torch.randn(2, 3, 3), torch.Generator()) == 3
    with torch.no_grad():
        gate.net[-1].weight.zero_()
        gate.net[-1].bias.copy_(torch.tensor([.2, -.3, -.1]))
    assert gate.decide(features).tolist() == [2]*3
    with torch.no_grad():
        gate.net[-1].bias.fill_(.1)
    assert gate.decide(features).tolist() == [0]*3
    assert not any(p.grad is not None for p in keep_net.parameters())
    plan = torch.tensor([1, 2, 3])
    matched, joint = runner.decide(q, data.valid, pairs, plan)
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    fields = []
    decoded = []
    for layout in (q, matched, joint):
        fields.append(AllocationUses(scene, original_order(scene, layout), 3).fields)
        rx, clean = runner.deliver(model, attr, scene, layout, 7356, 1, clean=True)
        assert rx.shape == clean.shape == (429, 59) and torch.isfinite(rx).all()
        decoded.append((rx, clean))
    assert fields[0] == fields[1] == fields[2]
    torch.testing.assert_close(decoded[1][1], decoded[2][1])
    assert not torch.equal(decoded[1][0], decoded[2][0])
