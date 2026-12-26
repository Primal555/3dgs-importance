import numpy as np
import pytest
import torch

from gaussian_jscc.block_direction import BlockStretch, Segment, pool_frames
from gaussian_jscc.block_direction_replay import mixed_prefix, replay
from gaussian_jscc.directional_power import project
from gaussian_jscc.pair_frame import source_order


def test_mixed_prefixes_keep_their_own_boundaries_and_budget():
    # 第二块全删，第三块只有基础段，第一块的最后增量只有一个点。
    plan = np.zeros(3*256+7, np.int64)
    plan[:6] = [3, 0, 1, 2, 1, 0]
    plan[512:516] = 1
    plan[-7:] = [0, 2, 0, 3, 3, 0, 1]
    order, original, counts = source_order(plan)
    assert original.tolist() == [0, 2, 3]
    q = torch.from_numpy(plan[order])
    rng = torch.Generator().manual_seed(411)
    uses = 0
    for stage, width, expected in [(1, 16, [4, 4, 4]), (2, 32, [2, 0, 3]), (3, 48, [1, 0, 2])]:
        seg = Segment.from_packet(q, counts, stage)
        assert seg.counts.tolist() == expected
        assert torch.equal(seg.rows, torch.where(q >= stage)[0])
        assert torch.equal(seg.groups(16), torch.unique_consecutive(seg.ids, return_inverse=True)[1])
        x = torch.randn(len(seg.rows), width, generator=rng)
        uses += x.numel()//2
        u = torch.linalg.qr(torch.randn(len(x), width, 4, generator=rng)).Q
        layer = BlockStretch(seg, u)
        sent, c = layer.send(x)
        clean, inferred = layer.receive(sent, 0.)
        torch.testing.assert_close(clean, x, rtol=2.e-6, atol=2.e-6)
        torch.testing.assert_close(c, inferred)
        for i in range(len(counts)):
            mask = seg.ids == i
            torch.testing.assert_close(x[mask].square().sum(), sent[mask].square().sum())
        changed = x.clone()
        changed[seg.ids == 0] *= 7
        torch.testing.assert_close(layer.send(changed)[0][seg.ids != 0], sent[seg.ids != 0])
    assert uses == sum((0, 8, 24, 48)[t] for t in plan)


def test_group_and_estimator_use_only_their_own_observations():
    rng = torch.Generator().manual_seed(339)
    seg = Segment.from_packet(torch.ones(280, dtype=torch.long), [256, 21, 3], 1)
    groups = seg.groups(16)
    assert groups.bincount().tolist() == [16]*17+[5, 3]
    basis = torch.linalg.qr(torch.randn(280, 16, 4, generator=rng)).Q
    valid = torch.arange(280) < 277
    pooled = pool_frames(basis, valid, groups, chunk=17)
    torch.testing.assert_close(pooled[0], pooled[15])
    torch.testing.assert_close(pooled[276], pooled[272])
    torch.testing.assert_close(pooled[-1], torch.eye(16, 4))
    x = torch.randn(280, 16, generator=rng)
    torch.testing.assert_close(project(x, pooled), project(x, pool_frames(-basis.flip(-1), valid, groups)))
    noise = torch.randn(4, *x.shape, generator=rng)*.22
    finite, actual, ideal, audit = replay(x, noise, .22**2, pooled, basis, seg)
    torch.testing.assert_close(finite[0], x, rtol=2.e-6, atol=2.e-6)
    layer = BlockStretch(seg, pooled)
    sent, factor = layer.send(x)
    batch, _ = layer.receive(sent+noise, .22**2)
    torch.testing.assert_close(batch, actual)
    for i, eps in enumerate(noise):
        torch.testing.assert_close(ideal[i], x+(eps-.25*project(eps, pooled))*factor[seg.ids, None].float())
    assert audit['relative_scale_rmse'] > 0
    assert audit['peak_group_energy_error'] < 2.e-6


def test_empty_segment_and_degenerate_observation():
    q = torch.ones(3, dtype=torch.long)
    empty = Segment.from_packet(q, [1, 2], 3)
    layer = BlockStretch(empty, torch.empty(0, 48, 4))
    x = torch.empty(0, 48)
    assert layer.receive(layer.send(x)[0], .05)[0].shape == x.shape
    single = BlockStretch(Segment.from_packet(q, [1, 2], 1), torch.eye(16, 4).expand(3, -1, -1))
    z, scale = single.receive(torch.zeros(3, 16), .05)
    assert not z.any() and scale.eq(1).all()
    with pytest.raises(ValueError):
        Segment.from_packet(q, [4], 1)
    with pytest.raises(ValueError):
        Segment.from_packet(torch.tensor([0, 1]), [2], 1)


def test_mixed_replay_keeps_enhancement_observations_and_padding():
    lengths = torch.tensor([16, 96, 48, 16, 96])
    mask = torch.arange(96)[None] < lengths[:, None]
    original = torch.randn(5, 96)*mask
    before = original.clone()
    base = torch.randn(5, 16)
    observed = mixed_prefix(original, base)
    assert torch.equal(observed[:, :16], base)
    assert torch.equal(observed[:, 16:], before[:, 16:])
    assert not observed[~mask].any()
    assert torch.equal(original, before)
    with pytest.raises(ValueError):
        mixed_prefix(original, base[:4])
