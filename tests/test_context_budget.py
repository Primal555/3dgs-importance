"""逐前缀实发账本、全局投影、保留点重选和混合档位传输。"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_jscc.context_allocation_cost import AllocationUses
from gaussian_jscc.context_budget import GlobalPolicy, SceneBudget, lengths, neighborhood
from gaussian_jscc.context_budget_experiment import checked_layout, controls, movement, report
from gaussian_jscc.context_joint_experiment import deliver
from gaussian_jscc.context_keep import ContextKeep, blocks, original_order, prepare
from gaussian_jscc.context_keep_experiment import choose
from gaussian_jscc.online_geometry import OnlineGeometry
from gaussian_jscc.online_geometry_scene import BLOCK
from gaussian_jscc.vector_displacement import VectorDisplacement
from test_cooperative_link import build


@pytest.fixture(autouse=True)
def threads():
    torch.set_num_threads(1)


def sample(n):
    scene = SimpleNamespace(raw=torch.empty((n, 0)), order=np.random.default_rng(17).permutation(n))
    valid = blocks(torch.ones(n, dtype=torch.bool))
    x = torch.randn(valid.shape, generator=torch.Generator().manual_seed(5))
    x[~valid] = 1e6
    return scene, SceneBudget(x, valid), valid


def verify(scene, order, size):
    q = order.layout(size)
    assert lengths(q) == size
    exact = AllocationUses(scene, original_order(scene, q), 3).fields
    assert sum(exact.values()) == order.cost(size)


@pytest.mark.parametrize('n', [1, 513, 9001])
def test_exact_cost_matches_ledger_for_odd_tails_and_pages(n):
    scene, order, valid = sample(n)
    rng = np.random.default_rng(12)
    for k in [1, 2, 7, 8, 9, 17, 255, 256, 257, n]:
        k = min(n, k)
        for size in [(k, 0, 0), (k, k, k), (k, k//2, k//4)]:
            verify(scene, order, size)
    for _ in range(12):
        verify(scene, order, tuple(sorted(rng.integers(n+1, size=3), reverse=True)))
    assert not order.layout((n, n, n))[~valid].any()


def test_prefix_projection_matches_exhaustive_search_including_cost_decreases():
    scene, order, valid = sample(51)
    gaps = (.32, .51)
    events = np.argsort(-np.concatenate([order.value, order.value-.32, order.value-.32-.51]),
                        kind='stable') // len(scene.raw)
    sizes = np.cumsum(np.eye(3, dtype=np.int64)[events], axis=0)
    actual = [sum(AllocationUses(scene, original_order(scene, order.layout(size)), 3).fields.values())
              for size in sizes]
    assert (np.diff(actual) < 0).any()
    for cap in actual[::3]:
        last = np.flatnonzero(np.asarray(actual) <= cap)[-1]
        assert order.project(gaps, cap) == tuple(sizes[last])
    with pytest.raises(ValueError):
        order.project(gaps, min(actual)-1)
    with pytest.raises(ValueError):
        order.project((-.1, .1), max(actual))
    assert order.project((0., 0.), max(actual)) == (len(scene.raw),)*3


def test_block_transfers_and_cost_repair():
    scene, order, valid = sample(2*BLOCK+17)
    q = order.layout((420, 200, 101))
    cap = order.cost((420, 200, 100))
    adjusted = order.control(lengths(q), cap)
    assert lengths(adjusted) == (420, 200, 100)
    assert torch.equal(q > 0, adjusted > 0)
    assert checked_layout(scene, adjusted, cap)[1] == cap
    with pytest.raises(ValueError):
        checked_layout(scene, q, cap)
    report_ = movement(adjusted, q)
    assert report_['prefix_changes'][2]['loss'] == 1
    check = SceneBudget(torch.ones_like(valid, dtype=torch.float32), valid)
    assert np.array_equal(check.ids, np.arange(len(scene.raw)))
    assert len(neighborhood((0., 0.), .5)) == 3


def test_policy_frees_quotas_and_checks_real_packets():
    scene, endpoints = build()
    scene.order = np.random.default_rng(8).permutation(len(scene.raw))
    attr = endpoints['native'].requires_grad_(False)
    net = ContextKeep().requires_grad_(False)
    data = prepare(scene, attr, torch.tensor([100, 191, 5]), 2)
    model = OnlineGeometry().eval()
    model.vector = VectorDisplacement(model).eval()
    a = GlobalPolicy(net, data, 3)
    b = GlobalPolicy(net, replace(data, quota=data.valid.sum(1)), 3)
    for cap in (10000, 17000):
        q = a.allocate((.6, .4), cap)
        assert torch.equal(q, b.allocate((.6, .4), cap))
        orig, uses = checked_layout(scene, q, cap)
        assert uses <= cap and cap-uses < 500
        rx, clean = deliver(model, attr, scene, q, 53, 2, clean=True)
        assert len(rx) == (orig > 0).sum() and torch.isfinite(clean).all()


def test_control_and_paired_report():
    scene, endpoints = build()
    scene.order = np.arange(len(scene.raw))
    net = ContextKeep().eval()
    data = prepare(scene, endpoints['native'], torch.tensor([100, 190, 5]), 2)
    _, keep = choose(net, data, 2)
    q = keep.long()
    q[keep] = 1 + torch.arange(int(keep.sum())) % 3
    _, _, layouts = controls(net, data, q, 100000, 2)
    assert torch.equal(layouts['positive'] > 0, keep)
    assert all(lengths(v) == lengths(q) for v in layouts.values())
    def row(value):
        return dict(tier_sha256='x', fields=dict(attributes=12), measured_uses=12, tiers=[1, 2, 3, 4],
                    received=dict(source_psnr=value, photo_psnr=value+1), clean=dict(photo_psnr=1.),
                    allocation_distortion=.5)
    got = report(dict(local=[row(2), row(3)], adaptive=[row(4), row(3)]), 14)
    assert got['deltas']['adaptive_minus_local']['source_psnr'] == dict(mean=1., draws=[2, 0])
    assert got['layouts']['adaptive']['unspent'] == 2
