"""q0 重入、块内等成本交换、发送端特征和训练目标。"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc import context_keep_experiment as pilot
from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_keep import (ContextKeep, challenge, original_order, partition,
                                        prepare, rank_loss, scores, select, survey_loss)
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import BLOCK
from gaussian_jscc.progressive_allocation_objective import CleanPhotoDistortion
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def inputs():
    scene, endpoints = build()
    scene.order = np.random.default_rng(18).permutation(len(scene.raw))
    return scene, endpoints['native'].requires_grad_(False)


def test_stable_quota_and_coverage():
    valid = torch.tensor([[True]*5, [True]*2+[False]*3, [True]*3+[False]*2])
    value = torch.ones_like(valid, dtype=torch.float32)
    value[~valid] = 100.
    mask = select(value, valid, torch.tensor([0, 2, 1]))
    assert not mask[0].any() and torch.equal(mask[1], valid[1]) and mask[2].tolist() == [1, 0, 0, 0, 0]
    groups = partition(valid, 3, torch.Generator().manual_seed(8))
    assert torch.equal(sum((groups == i).int() for i in range(3)), valid.int())
    assert (groups[0].bincount().sort().values == torch.tensor([1, 2, 2])).all()


def test_context_features_and_reentry():
    scene, attr = inputs()
    quota = torch.tensor([220, 195, 8])
    data = prepare(scene, attr, quota, 2)
    assert not data.edges[~data.valid].any()
    net = ContextKeep()
    values = scores(net, data, 1)
    torch.testing.assert_close(values, scores(net, data, 3))
    mask = select(values, data.valid, data.quota)
    assert torch.equal(mask.sum(1), quota)
    assert not (mask & ~data.valid).any()
    rows = torch.tensor([0, 2])
    alt, a, b = challenge(values, mask, data.valid, rows, torch.Generator().manual_seed(12))
    assert torch.equal(alt.sum(1), quota) and (alt ^ mask).sum() == 4
    assert mask[rows, a].all() and not mask[rows, b].any()
    assert alt[rows, b].all() and not alt[rows, a].any()
    q, r = (original_order(scene, m) for m in (mask, alt))
    assert torch.equal(q[scene.order].bool(), mask[data.valid])
    assert AllocationUses(scene, q, 1).fields == AllocationUses(scene, r, 1).fields
    with pytest.raises(ValueError):
        challenge(values, mask, data.valid, torch.tensor([1, 1]), torch.Generator())
    obs = data.batch(slice(None), 'cpu')
    first, final = net(obs)
    loss = survey_loss((first, final), torch.randn_like(first), obs.valid)
    loss.backward()
    assert net.own.weight.grad.norm() > 0 and net.context[0].weight.grad.norm() > 0
    assert all(p.grad is None for p in attr.parameters())
    obs.edges.zero_()
    new_first, new_final = net(obs)
    torch.testing.assert_close(first, new_first)
    assert not torch.allclose(final, new_final)


def test_advantage_direction_and_zero_signal():
    score = torch.zeros(3, requires_grad=True)
    rank_loss(score, torch.tensor([.1, -.05, 0.])).backward()
    assert score.grad[0] < 0 < score.grad[1] and score.grad[2] == 0
    assert rank_loss(score, torch.zeros_like(score)) == 0


def test_real_jscc_exchange_with_empty_and_partial_blocks():
    scene, attr = inputs()
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    keep = torch.zeros(3, BLOCK, dtype=torch.bool)
    keep[1, :122] = True
    keep[2, :6] = True
    spec = SimpleNamespace(draw=159)
    rx, direct = pilot.deliver(model, attr, scene, keep, spec, 1)
    assert rx.shape == direct.shape == (128, 59)
    assert torch.isfinite(rx).all()
    torch.testing.assert_close(direct[:, :3].cpu(), scene.geom.denormalize(
        torch.tensor(scene.grid[keep.flatten()[:len(scene.raw)]]/65535., dtype=torch.float32)))


def test_closed_gradient_and_local_measurement(monkeypatch, tmp_path):
    # A linear renderer makes the two block substitutions analytically checkable.
    def render(raw, cam, degree, white_background, existence=None):
        signal = raw[:, 0] if existence is None else raw[:, 0]*existence
        return signal.sum().expand(3, 4, 4)
    monkeypatch.setattr(pilot, 'render', render)
    monkeypatch.setattr(pilot, 'photo', lambda *a: torch.ones(3, 4, 4))
    camera = SimpleNamespace(photo_path='train.jpg')
    reference = SimpleNamespace(get=lambda *a: torch.ones(3, 4, 4), degree=0, white_background=False)
    obj = CleanPhotoDistortion('mse', 0., 1.)
    raw = torch.tensor([[.2], [.3], [.5]])
    benefit = pilot.survey((raw, raw), torch.ones(1, 3, dtype=torch.bool), [camera], reference,
                           obj, torch.Generator(), tmp_path)
    torch.testing.assert_close(benefit[0, :3], 4*raw[:, 0].square(), rtol=1e-5, atol=1e-7)
    original = torch.tensor([[.2], [.3], [.1]])
    alt = torch.tensor([[.1], [.2], [.4]])
    diff = pilot.local_deltas((original, original), (alt, alt), torch.tensor([2, 0, 1]),
                              torch.tensor([0, 2]), [camera], reference, obj)
    torch.testing.assert_close(diff, torch.tensor([2*(.6**2-.4**2), 2*(.1**2-.4**2)]))
    assert torch.equal(original[:, 0], torch.tensor([.2, .3, .1]))
