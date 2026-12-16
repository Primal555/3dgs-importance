"""换档前后强制逐块直方图、原始点序、真实账本一致。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_exchange import (HEADS, PairRank, choose, group_ids, labels, proposals,
                                             train_heads, verify)
from gaussian_jscc.context_exchange_experiment import proposal_set
from gaussian_jscc import context_exchange_experiment as experiment
from gaussian_jscc.context_curve_experiment import make_policy
from gaussian_jscc.context_joint_experiment import deliver
from gaussian_jscc.context_keep import ContextKeep
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.pair_frame import source_order
from gaussian_jscc.sibling_geometry import BLOCK
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


def test_packed_pair_ids_and_signed_deltas():
    a = torch.zeros(2, BLOCK, dtype=torch.long)
    a[:, :8] = torch.tensor([1, 1, 3, 0, 1, 2, 3, 1])
    b = a.clone()
    b[0, 1], b[0, 6] = 3, 1
    combined = group_ids(a, b)
    n = int((a > 0).sum())
    assert not torch.equal(combined[:n], combined[n:])
    for q, ids in zip((a, b), combined.split(n)):
        order = source_order(q.flatten().numpy())[0]
        assert set(order[(ids == 0).numpy()]) == {1, 6}
        assert set(order[(ids == 1).numpy()]) == {0, 2, 4, 5, 7}
        assert (ids[7:] == -1).all()
    gain = labels(torch.tensor([[2., -3., 0., 0.], [-5., 1., .1, .2]]))
    torch.testing.assert_close(gain, torch.tensor([[[-2., 1.], [0., 0.]], [[5., 4.], [-.1, -.3]]]))
    b[0, 0], b[0, 3] = 0, 1
    with pytest.raises(ValueError):
        verify(a, b)


def test_decision_depends_on_supervision():
    torch.set_num_threads(1)
    torch.manual_seed(19)
    x = torch.randn(512, 2, 23)
    score = x[:, 0, 0]-x[:, 1, 0]
    states = train_heads(x, torch.stack((score, -score), 1), 16, epochs=60)
    for name, target in zip(HEADS, (score, -score)):
        net = PairRank(23)
        net.load_state_dict(states[name])
        assert ((net(x)*target) > 0).float().mean() > .8
        torch.testing.assert_close(net(x), -net(x.flip(1)))


@torch.no_grad()
def test_swap_full_pipeline():
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.order = np.arange(len(scene.raw))
    attr = endpoints['native']
    net = ContextKeep().eval().requires_grad_(False)
    cfg = SimpleNamespace(attribute_batch=2)
    plan = dict(batch=2, gaps=[.84, .76])
    policy, ref, _ = make_policy(scene, attr, net, cfg, plan)
    cap = ref*8//10
    current, options = proposal_set(scene, policy, plan, 80, cap, 14)
    assert sum(int(v.active.sum()) for v in options) > 0
    model = OnlineGeometry().eval().requires_grad_(False)
    model.vector = VectorDisplacement(model).eval()
    x, clean = deliver(model, attr, scene, current, 25671, 2, clean=True)
    for alt in options:
        assert alt.features.shape == (scene.blocks, 2, 23)
        assert torch.isfinite(alt.features).all()
        z, other = deliver(model, attr, scene, alt.new, 25671, 2, clean=True)
        torch.testing.assert_close(other, clean)
        ids = group_ids(current, alt.new)
        assert len(ids) == len(x)+len(z)
        assert int((ids >= 0).sum()) == 2*int((current[alt.active] > 0).sum())
    state = PairRank(23)
    picked = choose(current, options, state.state_dict())
    verify(current, picked)
    for p in state.parameters():
        p.zero_()
    assert torch.equal(choose(current, options, state.state_dict()), current)
    score = torch.ones_like(current, dtype=torch.float32)
    uniform = proposals(policy.data, 2*policy.data.valid.long(), score, 44)
    assert not any(opt.active.any() for opt in uniform)


@torch.no_grad()
def test_partial_labels_resume_with_paired_draws(monkeypatch, tmp_path):
    torch.set_num_threads(1)
    scene, endpoints = build()
    scene.name = 'truck'
    scene.order = np.arange(len(scene.raw))
    scene.record = dict(train_view_names=['a', 'b'], validation_view_names=['c'], test_view_names=[])
    scene.views = lambda selected: ({v: v for v in selected}, None)
    attr = endpoints['native']
    net = ContextKeep().eval().requires_grad_(False)
    cfg = SimpleNamespace(attribute_batch=2)
    plan = dict(batch=2, gaps=[.84, .76])
    policy, ref, _ = make_policy(scene, attr, net, cfg, plan)
    args = SimpleNamespace(out=tmp_path, views=2, draws=2, seed=832)
    def mock_delivery(model, attr, scene, layout, draw, batch, *, clean):
        assert not clean
        return torch.full((int((layout > 0).sum()),), draw), None
    def mock_derivative(base, new, ids, size, cameras, ref, objective, *, clean):
        assert torch.equal(base, new) and len(ids) == 2*len(base)
        return torch.arange(size, dtype=torch.float64)
    monkeypatch.setattr(experiment, 'deliver', mock_delivery)
    monkeypatch.setattr(experiment, 'directional', mock_derivative)
    params = args, scene, 80, policy, ref, plan, None, attr, cfg, None
    x, y = experiment.example(*params)
    assert x.shape == (len(y), 2, 23) and y.shape[1] == 2
    assert len(y) > 0 and (y[:, 1] < y[:, 0]).all()
    assert torch.equal(experiment.example(*params)[1], y)
